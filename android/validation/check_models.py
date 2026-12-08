"""Run the mobile model pipeline on the team's real windows and/or recorded clip."""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "android/app/src/main/python"), str(ROOT / "C/scripts")]
from mobile_pipeline import Pipeline


class Runner:
    def __init__(self, folder, options):
        self.models = [ort.InferenceSession(str(folder / f"lstc_vocc_occ_s{i}_fixed.onnx"),
                       options, providers=["CPUExecutionProvider"]) for i in range(3)]

    def probability(self, raw):
        x = np.frombuffer(raw, dtype="<f4").reshape(1, 3, 64, 17, 1)
        values = []
        for model in self.models:
            a, b = model.run(None, {"x": x})[0][0].astype(float)
            assert np.isfinite([a, b]).all()
            values.append(1 / (1 + np.exp(a - b)))
        return float(np.mean(values))


def check_postures(runner):
    # Controlled tracker input isolates the classifier/rule/temporal path from camera detection.
    frames = (ROOT / "android/app/src/main/assets/frames.jsonl").read_text().splitlines()
    standing = np.array(json.loads(frames[1])["persons"][0]["keypoints"], np.float32)
    standing[:, :2] *= [640, 360]
    hip = standing[[11, 12], :2].mean(0)
    for expected, end in [("dangerous_fall", 11), ("light_fall", 8), ("check", 5)]:
        pipe = Pipeline(runner, (ROOT / "C/deploy/rule_args.json").read_text())
        events = []
        for i in range(end * 15):
            t = i / 15
            down = np.clip((t - 3) / .5, 0, 1)
            if expected == "light_fall":
                down *= 1 - np.clip((t - 5.0) / .5, 0, 1)
            a = np.pi * down / 2
            rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
            points = standing.copy()
            points[:, :2] = (points[:, :2] - hip) @ rot.T + hip + [0, 85 * down]
            row = np.r_[[100, 40, 530, 355, .95, 0], points.ravel()].astype("<f4")
            events.extend(json.loads(pipe.step(row.tobytes(), 640, 360, t))["events"])
        events.extend(json.loads(pipe.finish()))
        labels = [e["label"] for e in events]
        assert len(set(e["event_id"] for e in events)) == len(events)
        assert expected in labels, (expected, labels)
        print("Controlled posture:", expected, labels, flush=True)


def replay(clip, folder, runner, options):
    pose = ort.InferenceSession(str(folder / "yolo26s-pose.onnx"), options, providers=["CPUExecutionProvider"])
    pipe = Pipeline(runner, (ROOT / "C/deploy/rule_args.json").read_text())
    video = cv2.VideoCapture(str(clip))
    assert video.isOpened(), clip
    fps = video.get(cv2.CAP_PROP_FPS)
    identities, events = set(), []
    count = processed = 0
    while True:
        ok, frame = video.read()
        if not ok:
            break
        idx = count
        count += 1
        if idx % max(1, round(fps / 15)):
            continue
        h, w = frame.shape[:2]
        scale = 640 / max(w, h)
        dw, dh = round(w * scale), round(h * scale)
        left, top = (640 - dw) // 2, (640 - dh) // 2
        image = np.full((640, 640, 3), 114, np.uint8)
        image[top:top + dh, left:left + dw] = cv2.resize(frame, (dw, dh))
        x = image[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255
        rows = pose.run(None, {"images": x})[0][0]
        rows = rows[(rows[:, 4] > .1) & (rows[:, 5] == 0)][:3].copy()
        for ids, offset, size, scaled in [([0, 2, *range(6, 57, 3)], left, w, dw),
                                          ([1, 3, *range(7, 57, 3)], top, h, dh)]:
            rows[:, ids] = np.clip((rows[:, ids] - offset) * size / scaled, 0, size)
        result = json.loads(pipe.step(rows.tobytes(), w, h, idx / fps))
        identities.update(p["id"] for p in result["persons"])
        events.extend((round(idx / fps, 2), e["track_id"], e["label"]) for e in result["events"])
        processed += 1
    video.release()
    events.extend((round(pipe.last, 2), e["track_id"], e["label"]) for e in json.loads(pipe.finish()))
    print("Frames:", processed, "IDs:", sorted(identities), "events:", events, flush=True)
    assert processed and identities


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--windows", type=Path)
    parser.add_argument("--clip", type=Path)
    parser.add_argument("--postures", action="store_true")
    args = parser.parse_args()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    folder = ROOT / "android/app/src/main/assets/models"
    runner = Runner(folder, options)
    if args.postures:
        check_postures(runner)
    if args.windows:
        data = np.load(args.windows)
        hits = sum(runner.probability(w.astype("<f4").tobytes()) > .2 for w in data)
        print("Samples above 0.2:", hits, "/", len(data), flush=True)
    if args.clip:
        replay(args.clip, folder, runner, options)
