"""Rule-based baseline for the 'vs. rule baseline' comparison. Thresholds are grid-searched on train.

  python scripts/rule_baseline.py DATA --out runs/rule                                       # 3-class, whole clips
  python scripts/rule_baseline.py DATA --binary --win 3 --falls F.csv --ext OTHER --out runs/rule   # normal / fall windows

Binary rule on the same windows as the classifier:  fall = pelvis drops faster than t_drop AND/OR torso tilts past t_tilt

  fall      = torso tilts past t_tilt AND the body moves faster than t_speed at some point
  dangerous = a fall where the torso is still tilted past t_end at the end of the clip (no recovery)
Replace with Member D's rule module when it exists: any csv in the val_preds.csv format works in results.py.
"""
import argparse, glob, itertools, json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from skel import BINARY, CLASSES, load_split, load_windows, read_falls, window_frames
from train_cls import metrics, save_preds, show


def features(X):
    """X (N,3,T,17,1) hip-centred -> peak torso tilt (deg), peak joint speed, end-of-clip tilt (deg)."""
    sh = X[:, :2, :, 5:7, 0].mean(-1)                                    # shoulder centre, hip is the origin
    tilt = np.degrees(np.arctan2(np.abs(sh[:, 0]), -sh[:, 1]))           # 0 = upright, 90 = horizontal
    speed = np.abs(np.diff(X[:, :2, :, :, 0], axis=2)).mean((1, 3))      # torso lengths per frame
    return np.percentile(tilt, 95, 1), speed.max(1), tilt[:, -max(tilt.shape[1] // 5, 1):].mean(1)


def classify(feat, t_tilt, t_speed, t_end):
    peak, speed, end = feat
    fall = (peak > t_tilt) & (speed > t_speed)
    return np.eye(3, dtype=np.float32)[np.where(fall, np.where(end > t_end, 2, 1), 0)]


def window_features(kp, sec):
    """kp (T,17,3) raw pixels spanning sec seconds -> (95th-percentile torso tilt deg, peak pelvis drop in torso lengths/s)."""
    seen = (kp[:, [5, 6, 11, 12], 2] > 0).all(1)
    if seen.sum() < 2: return 0.0, 0.0
    sh, hip = kp[:, 5:7, :2].mean(1), kp[:, 11:13, :2].mean(1)
    v = sh - hip
    tilt = np.degrees(np.arctan2(np.abs(v[seen, 0]), -v[seen, 1]))
    torso = max(np.median(np.linalg.norm(v[seen], axis=1)), 1e-6)
    t = np.arange(len(kp))[seen] * sec / len(kp)
    y = np.interp(np.arange(len(kp)) * sec / len(kp), t, hip[seen, 1])    # image y grows downwards
    lag = max(round(len(kp) * 0.5 / sec), 1)                              # drop measured over 0.5 s
    return float(np.percentile(tilt, 95)), float(max((y[lag:] - y[:-lag]).max() / torso / (lag * sec / len(kp)), 0))


def classify_window(feat, t_tilt, t_drop, both):
    tilt, drop = feat[:, 0] > t_tilt, feat[:, 1] > t_drop
    return np.eye(2, dtype=np.float32)[(tilt & drop if both else tilt | drop).astype(int)]


def main_binary(a, out):
    falls = read_falls([f for g in a.falls for f in glob.glob(g)])
    def data(split, root):
        _, y, rows = load_windows(root, split, a.win, a.stride, 64, falls, classes=BINARY)
        feat, cache = [], {}
        for r in rows:
            d = cache.setdefault(r["src_clip"], np.load(Path(root) / "poses" / f"{r['src_clip']}.npz"))
            feat.append(window_features(d["keypoints"][window_frames(d, r["t0"], a.win, 64)], a.win))
        return np.array(feat).reshape(-1, 2), y, rows
    ftr, ytr, rtr = data("train", a.data)
    grid = itertools.product(range(20, 90, 5), np.quantile(ftr[:, 1], np.linspace(.05, .95, 37)), (True, False))
    th = max(grid, key=lambda t: metrics(ytr, classify_window(ftr, *t))[1].mean())
    th = dict(t_tilt=float(th[0]), t_drop=float(th[1]), both=bool(th[2]))
    json.dump({**vars(a), **th}, open(out / "args.json", "w"), indent=1); print("thresholds (fit on train):", th)
    sets = [("val", data("val", a.data)), ("test", data("test", a.data))]
    if a.ext:
        feat, y, rows = data(None, a.ext)
        keep = np.array([r["subject"] not in {r["subject"] for r in rtr} for r in rows], bool)
        sets.append(("ext", (feat[keep], y[keep], [r for r, k in zip(rows, keep) if k])))
    for split, (feat, y, rows) in sets:
        probs = classify_window(feat, **th)
        show(f"rule {split}", y, probs, BINARY); save_preds(out / f"{split}_preds.csv", rows, probs, BINARY)


def main():
    p = argparse.ArgumentParser(); p.add_argument("data"); p.add_argument("--out", default="runs/rule")
    p.add_argument("--binary", action="store_true"); p.add_argument("--win", type=float, default=3.0)
    p.add_argument("--stride", type=float, default=0.5); p.add_argument("--falls", nargs="*", default=[]); p.add_argument("--ext")
    a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.binary: return main_binary(a, out)
    Xtr, ytr, _ = load_split(a.data, "train")
    ftr = features(Xtr)
    grid = itertools.product(range(20, 90, 5), np.quantile(ftr[1], np.linspace(.05, .95, 19)), range(20, 90, 5))
    th = max(grid, key=lambda t: metrics(ytr, classify(ftr, *t))[1].mean())
    th = dict(t_tilt=float(th[0]), t_speed=float(th[1]), t_end=float(th[2]))
    json.dump(th, open(out / "args.json", "w"), indent=1); print("thresholds (fit on train):", th)
    for split in ("val", "test"):
        X, y, rows = load_split(a.data, split)
        if split == "val" and not len(X):
            print("!! WARNING: no 'val' rows -> evaluating on TRAIN (smoke test only)")
            X, y, rows = Xtr, ytr, load_split(a.data, "train")[2]
        if len(X):
            probs = classify(features(X), **th)
            show(f"rule {split}", y, probs, CLASSES); save_preds(out / f"{split}_preds.csv", rows, probs, CLASSES)


if __name__ == "__main__":
    main()
