"""Size and CPU speed of the classifier ONNX files, and ONNX == PyTorch where the weights are local (for Member E).

  python scripts/bench_onnx.py DATA --out runs_a09/lightweight.md --model NAME KIND onnx.onnx [best.pt] [--model ...]

KIND = tcn / shiftgcn / lstc (for the parameter count). Speeds are this machine's CPU, batch 1 -- not the target board.
"""
import argparse, sys, time, platform
from pathlib import Path
import numpy as np
import onnxruntime as ort
import torch

sys.path.insert(0, str(Path(__file__).parent))
from models import build_model
from skel import to_input
from train_cls import load

p = argparse.ArgumentParser(); p.add_argument("data"); p.add_argument("--out", required=True)
p.add_argument("--model", nargs="+", action="append", required=True)
a = p.parse_args()
files = sorted((Path(a.data) / "poses").glob("*.npz"))
files = files[::max(len(files) // 64, 1)][:64]
md = [f"| model | parameters (M) | ONNX size (MB) | ms, 1 thread | ms, 4 threads | ONNX vs PyTorch |", "|" + "---|" * 6]
for name, kind, path, *weights in a.model:
    params = sum(x.numel() for x in build_model(kind, 2).parameters()) / 1e6
    ms = []
    for threads in (1, 4):
        o = ort.SessionOptions(); o.intra_op_num_threads = threads
        s = ort.InferenceSession(path, o, providers=["CPUExecutionProvider"])
        x = to_input(np.load(files[0])["keypoints"])[None]
        for _ in range(5): s.run(None, {"x": x})                      # warm-up
        t = []
        for _ in range(100):
            t0 = time.perf_counter(); s.run(None, {"x": x}); t.append(time.perf_counter() - t0)
        ms.append(1000 * np.median(t))
    check = "not checked (no local best.pt)"
    if weights:
        model = load(weights[0]); diff = 0.0
        for f in files:
            x = to_input(np.load(f)["keypoints"], model.T, model.center)[None]
            with torch.no_grad(): ref = model(torch.from_numpy(x)).numpy()
            diff = max(diff, float(np.abs(ref - s.run(None, {"x": x})[0]).max()))
        assert diff < 1e-3, f"{name}: ONNX differs from PyTorch by {diff}"
        check = f"max logit diff {diff:.1e} on {len(files)} clips"
    md.append(f"| {name} | {params:.2f} | {Path(path).stat().st_size / 1e6:.2f} | {ms[0]:.1f} | {ms[1]:.1f} | {check} |")
md += ["", f"CPU: {platform.machine()} ({platform.system()}), onnxruntime {ort.__version__}, median of 100 runs, input (1,3,64,17,1).",
       "Normalisation (skel.to_input) runs outside the ONNX file and is not timed."]
Path(a.out).write_text("\n".join(md) + "\n"); print("\n".join(md))
