"""One-person videos -> YOLO26-Pose joints, one npz per video (keypoints (T,17,3), time_s, fps).

  python scripts/extract_videos.py VIDEO_DIR OUT_DIR [--device mps]

The person is the detection nearest the last chosen hips (first: the most confident one). Finished videos are skipped.
"""
import argparse, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def choose(kps, conf, last):
    """kps (N,17,3), conf (N,), last hip centre or None -> index of the person."""
    if last is None or len(kps) == 1: return int(np.argmax(conf))
    return int(np.linalg.norm(kps[:, 11:13, :2].mean(1) - last, axis=1).argmin())


def main():
    p = argparse.ArgumentParser(); p.add_argument("videos"); p.add_argument("out"); p.add_argument("--device", default="mps")
    a = p.parse_args()
    k = np.zeros((2, 17, 3)); k[1, :, :2] = 100
    assert choose(k, np.array([.9, .5]), None) == 0 and choose(k, np.array([.9, .5]), np.array([99, 99])) == 1
    import cv2
    from ultralytics import YOLO
    model = YOLO(str(ROOT / "yolo26s-pose.pt")); out = Path(a.out); (out / "poses").mkdir(parents=True, exist_ok=True)
    for video in sorted(Path(a.videos).rglob("*.mp4")):
        f = out / "poses" / f"{video.parent.name}_{video.stem}.npz"
        if f.exists(): continue
        cap = cv2.VideoCapture(str(video)); fps = cap.get(cv2.CAP_PROP_FPS); kp, last, batch, t0 = [], None, [], time.time()
        while True:
            ok, frame = cap.read()
            if ok: batch.append(frame)
            if batch and (len(batch) == 16 or not ok):
                for r in model.predict(batch, imgsz=640, conf=0.18, device=a.device, verbose=False):
                    row = np.zeros((17, 3), np.float32)
                    if r.boxes is not None and len(r.boxes):
                        ks = r.keypoints.data.cpu().numpy(); i = choose(ks, r.boxes.conf.cpu().numpy(), last)
                        row, last = ks[i], ks[i, 11:13, :2].mean(0)
                    kp.append(row)
                batch = []
            if not ok: break
        cap.release()
        kp = np.stack(kp); assert len(kp) and fps > 0, video
        tmp = f.with_suffix(".tmp.npz"); np.savez(tmp, keypoints=kp, time_s=np.arange(len(kp)) / fps, fps=fps); tmp.replace(f)
        print(f"{f.name}: {len(kp)} frames, person found {(kp[..., 2] > 0).any(1).mean():.0%}, {len(kp) / (time.time() - t0):.0f} fps", flush=True)
    print("extraction done")


if __name__ == "__main__":
    main()
