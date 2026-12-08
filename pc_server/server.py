"""Single-camera LAN inference server for the Wide5 app."""
import argparse
import datetime as dt
import hashlib
import io
import json
import secrets
import socket
import ssl
import struct
import sys
import tempfile
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import onnxruntime as ort
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID
from PIL import Image
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT / "android/app/src/main"
sys.path[:0] = [str(MAIN / "python"), str(ROOT / "C/scripts")]
from mobile_pipeline import Pipeline


def load_model(path, input_name, input_shape):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")

    # ORT may silently retry with CPU during construction. Require evidence from a real run.
    with tempfile.TemporaryDirectory() as directory:
        options.enable_profiling = True
        options.profile_file_prefix = str(Path(directory) / "warmup")
        session = ort.InferenceSession(str(path), options, providers=[
            ("CUDAExecutionProvider", {"device_id": 0, "use_tf32": 0})])
        session.disable_fallback()
        try:
            if session.get_providers()[0] != "CUDAExecutionProvider":
                raise RuntimeError(f"{path.name}: CUDA 초기화 실패 · 드라이버와 CUDA/cuDNN을 확인하세요")
            output = session.run(None, {input_name: np.zeros(input_shape, dtype=np.float32)})
            if not all(np.isfinite(value).all() for value in output):
                raise RuntimeError(f"{path.name}: 기준 입력 출력 오류")
        finally:
            trace = session.end_profiling()
        events = json.loads(Path(trace).read_text(encoding="utf-8"))
        kernels = [event["args"].get("provider") for event in events
                   if event.get("cat") == "Node" and event.get("name", "").endswith("_kernel_time")]
        if not kernels or any(provider != "CUDAExecutionProvider" for provider in kernels):
            raise RuntimeError(f"{path.name}: GPU 전용 실행 검증 실패")
        print(f"CUDA 실행 확인: {path.name} ({len(kernels)} kernel events)", flush=True)
    return session


class Models:
    def __init__(self):
        folder = MAIN / "assets/models"
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError("CUDAExecutionProvider 없음 · GPU 할당 및 onnxruntime-gpu 설치를 확인하세요")
        self.pose = load_model(folder / "yolo26s-pose.onnx", "images", (1, 3, 640, 640))
        self.classifiers = [load_model(folder / f"lstc_vocc_occ_s{i}_fixed.onnx",
                                      "x", (1, 3, 64, 17, 1)) for i in range(3)]
        self.rule = (ROOT / "C/deploy/rule_args.json").read_text(encoding="utf-8")

    def probability(self, raw):
        x = np.frombuffer(raw, dtype="<f4").reshape(1, 3, 64, 17, 1)
        logits = [session.run(None, {"x": x})[0].ravel() for session in self.classifiers]
        return float(np.mean([expit(float(z[1]) - float(z[0])) for z in logits]))

    def frame(self, pipeline, header, png):
        w, h, dw, dh = (int(header[k]) for k in ("w", "h", "dw", "dh"))
        if not (0 < w <= 16384 and 0 < h <= 16384 and 0 < dw <= 640 and 0 < dh <= 640):
            raise ValueError("Invalid frame geometry")
        preprocess_start = perf_counter_ns()
        with Image.open(io.BytesIO(png), formats=["PNG"]) as image:
            if image.size != (640, 640):
                raise ValueError("Expected 640x640")
            pixels = np.asarray(image.convert("RGB"))
        decoded = perf_counter_ns()
        tensor = np.ascontiguousarray((pixels / np.float32(255)).transpose(2, 0, 1)[None])
        start = perf_counter_ns()
        rows = self.pose.run(None, {"images": tensor})[0].reshape(300, 57)
        rows = rows[(rows[:, 4] > .1) & (rows[:, 5] == 0) & np.isfinite(rows).all(axis=1)]
        for cols, offset, extent, target in [
                ([0, 2, *range(6, 57, 3)], (640-dw)//2, dw, w),
                ([1, 3, *range(7, 57, 3)], (640-dh)//2, dh, h)]:
            rows[:, cols] = np.clip((rows[:, cols] - offset) * target / extent, 0, target)
        rows = rows[(rows[:, 2] > rows[:, 0]) & (rows[:, 3] > rows[:, 1])][:3]
        pose_ns = perf_counter_ns() - start
        result = json.loads(pipeline.step(rows.astype("<f4").tobytes(), w, h, header["ns"] / 1e9))
        return dict(result, id=header["id"], pose_ns=pose_ns,
                    decode_ns=decoded-preprocess_start, tensor_ns=start-decoded)


def make_tls(folder):
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "Wide5 PC")])
    now = dt.datetime.now(dt.timezone.utc)
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name)
            .public_key(key.public_key()).serial_number(x509.random_serial_number())
            .not_valid_before(now - dt.timedelta(minutes=5)).not_valid_after(now + dt.timedelta(days=7))
            .sign(key, hashes.SHA256()))
    pem = Path(folder) / "server.pem"
    pem.write_bytes(cert.public_bytes(serialization.Encoding.PEM) +
                    key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                      serialization.NoEncryption()))
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.load_cert_chain(pem)
    pem.unlink()
    return ctx, cert.fingerprint(hashes.SHA256()).hex()


def exact(stream, size):
    data = stream.read(size)
    if len(data) != size:
        raise EOFError()
    return data


def message(stream, data):
    encoded = json.dumps(data, allow_nan=False).encode()
    stream.write(struct.pack(">I", len(encoded)) + encoded)
    stream.flush()


def serve_session(stream, models, token):
    pipeline = None
    last_id = 0
    while True:
        size, = struct.unpack(">I", exact(stream, 4))
        if not 2 <= size <= 2048:
            raise ValueError("Invalid header")
        req = json.loads(exact(stream, size))
        if pipeline is None:
            if req["op"] != "open" or not secrets.compare_digest(req.get("token", ""), token):
                raise ValueError("연결 문자열을 다시 확인하세요")
            pipeline = Pipeline(models, models.rule)
            message(stream, {"ready": True, "device": "cuda"})
        elif req["op"] == "finish":
            message(stream, {"events": json.loads(pipeline.finish())})
            return
        elif req["op"] == "frame":
            if req["id"] != last_id + 1 or not 0 < req["size"] <= 2_000_000 or req["ns"] < 0:
                raise ValueError("Invalid frame")
            last_id = req["id"]
            payload = exact(stream, req["size"])
            begin = perf_counter_ns()
            result = models.frame(pipeline, req, payload)
            result["server_ns"] = perf_counter_ns() - begin
            message(stream, result)
        else:
            raise ValueError("Unknown operation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", help="PC Wi-Fi IPv4 address")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--device", choices=["cuda"], default="cuda")
    parser.add_argument("--check", action="store_true", help="Run model checks and exit without listening")
    args = parser.parse_args()
    models = Models()
    Pipeline(models, models.rule)  # Includes the deployed three-model reference score.
    print(f"모델 4개 준비 완료 ({args.device}) · 분류 기준값 통과", flush=True)
    if args.check:
        return
    hosts = [args.host] if args.host else sorted(
        {v for v in socket.gethostbyname_ex(socket.gethostname())[2] if not v.startswith("127.")})
    if not hosts:
        parser.error("Specify the PC Wi-Fi IPv4 address with --host")
    token = secrets.token_hex(16)
    with tempfile.TemporaryDirectory() as folder:
        tls, pin = make_tls(folder)
    with socket.create_server((args.host or "0.0.0.0", args.port)) as listener:
        for host in hosts:
            print(f"PC 연결 문자열: {host}:{args.port}/{pin}/{token}", flush=True)
        print("Wide5 연결 대기 중 (종료: Ctrl+C)", flush=True)
        while True:
            raw, _ = listener.accept()
            with raw:
                raw.settimeout(15)
                try:
                    with tls.wrap_socket(raw, server_side=True) as secure, secure.makefile("rwb") as stream:
                        try:
                            serve_session(stream, models, token)
                        except (EOFError, OSError):
                            pass
                        except Exception as error:
                            print(f"분석 중단: {type(error).__name__}: {error}", flush=True)
                            message(stream, {"error": "PC 분석 실패 · 서버 창을 확인하세요"})
                except (OSError, EOFError):
                    pass


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
