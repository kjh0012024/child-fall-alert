"""Video -> YOLO26-Pose + ByteTrack -> one .npz per tracked person, in the team format.

  python scripts/video_to_npz.py VIDEO --out data/my_test --label normal [--model yolo26s-pose.pt]

Writes OUT/poses/<video>_id<k>.npz (keypoints (T,17,3) pixel x,y,conf, fps, img_shape, time_s, track_id)
and appends rows to OUT/labels.csv (split=test). Frames where that person is not detected are zeros with
track_id=-1, the same convention as Member A's pack. People seen for less than --min-sec are dropped.
"""
import argparse, csv
from pathlib import Path
import numpy as np
from ultralytics import YOLO

p = argparse.ArgumentParser()
p.add_argument("video")
p.add_argument("--out", required=True)
p.add_argument("--label", default="normal", choices=["normal", "light_fall", "dangerous_fall"])
p.add_argument("--model", default="yolo26s-pose.pt")
p.add_argument("--min-sec", type=float, default=2.0)
a = p.parse_args()

tracks, n, fps, shape = {}, 0, None, None
for i, r in enumerate(YOLO(a.model).track(a.video, stream=True, persist=True, tracker="bytetrack.yaml", verbose=False)):
    n = i + 1
    shape = r.orig_shape                                         # (H, W)
    if r.boxes is None or r.boxes.id is None or r.keypoints is None: continue
    kp = np.concatenate([r.keypoints.xy.cpu().numpy(), r.keypoints.conf.cpu().numpy()[..., None]], -1)
    for tid, k in zip(r.boxes.id.int().tolist(), kp):
        tracks.setdefault(tid, {})[i] = k
import cv2                                                       # installed with ultralytics
cap = cv2.VideoCapture(a.video); fps = cap.get(cv2.CAP_PROP_FPS) or 30.0; cap.release()

out = Path(a.out); (out / "poses").mkdir(parents=True, exist_ok=True)
new = not (out / "labels.csv").exists()
with open(out / "labels.csv", "a", newline="") as f:
    w = csv.writer(f)
    if new: w.writerow(["clip_id", "label", "subject", "source", "split"])
    for tid, frames in sorted(tracks.items()):
        if len(frames) / fps < a.min_sec: continue
        keypoints = np.zeros((n, 17, 3), np.float32); track_id = np.full(n, -1, np.int16)
        for i, k in frames.items(): keypoints[i], track_id[i] = k, 1
        clip = f"{Path(a.video).stem}_id{tid}"
        np.savez_compressed(out / "poses" / f"{clip}.npz", keypoints=keypoints, fps=np.float32(fps),
                            img_shape=np.array(shape, np.int32), time_s=np.arange(n) / fps, track_id=track_id)
        w.writerow([clip, a.label, clip, "video_yolo26", "test"])
        print(f"{clip}: seen in {len(frames)}/{n} frames")
print(f"{n} frames @ {fps:.1f} fps, {len(tracks)} track IDs -> {out}")
