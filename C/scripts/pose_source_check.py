"""Same videos, two pose models: does a classifier trained on MediaPipe keypoints read YOLO26 keypoints the same way?

  python scripts/pose_source_check.py --runs runs_a09 --out runs_a09/pose_source_check.md

The MediaPipe clip (A09 pack) is a ~5 s cut of the full video the YOLO26 file (A_02) covers; the offset is found by
matching hip positions. Both sources are then scored on identical 3 s windows with identical labels.
shortcut: 7 paired trials only (3 falls), listed in PAIRS; rerun on more pairs when YOLO26 poses of the whole set exist.
"""
import argparse, re, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from skel import read_falls, to_input, window_frames, window_label
from train_cls import load, predict

PAIRS = [(f"upfall_A09_child/poses/upfmp_{c}.npz", f"data/A_02/{d}{c}.npz") for c, d in (
    ("C1S1A1T1", "review_only/poses/upfrgb_"), ("C2S5A5T1", "review_only/poses/upfrgb_"), ("C2S5A5T3", "review_only/poses/upfrgb_"),
    ("C1S1A9T1", "poses/upfy26_"), ("C1S4A9T1", "poses/upfy26_"), ("C1S13A9T1", "poses/upfy26_"), ("C2S13A10T1", "poses/upfy26_"))]


def read(path):
    d = np.load(path, allow_pickle=False)
    t = d["time_s"] if "time_s" in d.files else np.arange(len(d["keypoints"])) / float(d["fps"])
    return d["keypoints"].astype(np.float32), np.asarray(t, float)


def align(a, ta, b, tb, step=0.02):
    """Offset s such that b at time ta+s matches a (median hip distance, pixels)."""
    hip = lambda k: k[:, 11:13, :2].mean(1)
    seen = lambda k: (k[:, 11:13, 2] > 0).all(1)
    A, ka = hip(a)[seen(a)], ta[seen(a)]
    B, kb = hip(b)[seen(b)], tb[seen(b)]
    shifts = np.arange(0, max(tb[-1] - ta[-1], 0) + step / 2, step)
    err = [np.median(np.linalg.norm(np.c_[np.interp(ka + s, kb, B[:, 0]), np.interp(ka + s, kb, B[:, 1])] - A, axis=1)) for s in shifts]
    return float(shifts[int(np.argmin(err))]), float(min(err))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs_a09"); p.add_argument("--out", required=True)
    p.add_argument("--models", nargs="+", default=["tcn_adult_child", "shift_adult_child"])
    p.add_argument("--onnx", nargs="*", default=[])
    a = p.parse_args()
    falls = read_falls(["data/fall_times_a09.csv"])
    clips, md = [], ["| trial | offset (s) | hip distance (px) | joints > 20 px apart | windows (fall) |", "|---|---|---|---|---|"]
    for mp, yolo in PAIRS:
        trial = re.search(r"(C\d+S\d+A\d+T\d+)", mp)[1]
        (ka, ta), (kb, tb) = read(mp), read(yolo)
        off, err = align(ka, ta, kb, tb)
        assert err < 25, f"{trial}: no matching stretch found (median hip distance {err:.0f}px)"
        j = np.clip(np.searchsorted(tb, ta + off), 0, len(tb) - 1)
        both = (ka[..., 2] > 0) & (kb[j, :, 2] > 0)
        far = np.mean(np.linalg.norm(ka[..., :2] - kb[j][..., :2], axis=2)[both] > 20)
        fall = falls.get(f"upfmp_{trial}")
        assert (fall is not None) == bool(re.search(r"A[1-5]T", trial)), f"{trial}: fall time missing"
        wins = []                                                     # same windows and label rule as training
        for t0 in np.arange(0, ta[-1] - 3 + 1e-6, 0.5):
            lab = window_label("fall" if fall else "normal", fall, t0, t0 + 3)
            if lab is not None: wins.append((t0, int(lab != "normal")))
        clips.append((trial, ka, ta, kb, tb, off, wins))
        md.append(f"| {trial} | {off:.2f} | {err:.1f} | {far:.1%} | {len(wins)} ({sum(l for _, l in wins)}) |")

    md += ["", "Mean fall probability, all seeds. A good model is near 1 on fall windows and near 0 on normal windows.", "",
           "| model | windows | MediaPipe p(fall) | YOLO26 p(fall) | MediaPipe correct | YOLO26 correct |", "|" + "---|" * 6]
    scorers = []                                                      # (name, [window keypoints -> p(fall), one per seed])
    for name in a.models:
        weights = sorted(Path(a.runs).glob(f"{name}_s[0-9]/best.pt"))
        assert weights, f"no weights for {name}"
        scorers.append((name, [lambda k, m=load(w): predict(m, k, 64 / 3.0)[1] for w in weights]))
    for path in a.onnx:                                               # exported with the default (per-frame) centring
        import onnxruntime as ort
        sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        def run(k, s=sess):
            z = s.run(None, {"x": to_input(k)[None]})[0][0]
            return float(np.exp(z[1]) / np.exp(z).sum())
        scorers.append((Path(path).stem, [run]))
    for name, seeds in scorers:
        res = {}
        for score in seeds:
            for trial, ka, ta, kb, tb, off, wins in clips:
                for t0, label in wins:
                    for src, k, t, s in (("mp", ka, ta, t0), ("yolo", kb, tb, t0 + off)):
                        idx = window_frames({"keypoints": k, "time_s": t}, s, 3.0, 64)
                        res.setdefault((label, src), []).append(score(k[idx]))
        for label, title in ((1, "fall"), (0, "normal")):
            m, y = np.array(res[label, "mp"]), np.array(res[label, "yolo"])
            md.append(f"| {name} | {title} (n={len(m) // len(seeds)} x {len(seeds)} seeds) | {m.mean():.3f} | {y.mean():.3f} | "
                      f"{np.mean((m > 0.5) == label):.3f} | {np.mean((y > 0.5) == label):.3f} |")
    Path(a.out).write_text("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__":
    main()
