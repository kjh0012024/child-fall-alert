"""Validate Member B's pose pack and smoke-test conversion to (N, C, T, V, M).
Usage: python3 -I scripts/check_sample.py data/sample_B [T]
"""
import csv, sys
from pathlib import Path
import numpy as np

root = Path(sys.argv[1]); T_OUT = int(sys.argv[2]) if len(sys.argv) > 2 else 64
sys.path.insert(0, str(Path(__file__).parent))  # so `skel` imports under `python -I` too
from skel import BINARY, CLASSES, to_input
LABELS = CLASSES + BINARY[1:]
rows = list(csv.DictReader(open(root / "labels.csv", encoding="utf-8-sig")))
errs = []

batch, labels, info = [], [], []
for r in rows:
    f = root / "poses" / f"{r['clip_id']}.npz"
    if not f.exists():
        errs.append(f"missing file {f.name}"); continue
    d = np.load(f, allow_pickle=False)
    kp, fps, shp = d["keypoints"], float(d["fps"]), d["img_shape"]
    H, W = shp
    p = f"{r['clip_id']}:"
    if kp.ndim != 3 or kp.shape[1:] != (17, 3): errs.append(f"{p} keypoints shape {kp.shape}")
    if not np.isfinite(kp).all(): errs.append(f"{p} NaN/inf")
    if not (0 <= kp[..., 2].min() and kp[..., 2].max() <= 1): errs.append(f"{p} conf out of [0,1]")
    vis = kp[..., 2] > 0
    if (kp[..., 0][vis] < 0).any() or (kp[..., 0][vis] > W).any() or (kp[..., 1][vis] < 0).any() or (kp[..., 1][vis] > H).any():
        errs.append(f"{p} visible kp outside image {W}x{H}")
    if r["label"] not in LABELS: errs.append(f"{p} bad label {r['label']}")
    is_child = r["source"].endswith("_child")
    if is_child != ("child_age" in d): errs.append(f"{p} child_age key mismatch with source")
    if is_child and r["split"] != "train": errs.append(f"{p} child copy outside train")
    # body ratio: leg (hip->ankle) / torso (shoulder->hip), frame 0
    k = kp[0, :, :2]
    torso = np.linalg.norm(k[5:7].mean(0) - k[11:13].mean(0))
    leg = np.linalg.norm(k[11:13].mean(0) - k[15:17].mean(0))
    head = np.linalg.norm(k[0] - k[5:7].mean(0))
    info.append((r["clip_id"], r["label"], r.get("age", "adult"), kp.shape[0], fps, f"{W}x{H}", leg / torso, head / torso, sorted(d.files)))
    batch.append(to_input(kp, T_OUT)); labels.append(LABELS.index(r["label"]))

# subject leakage across splits
subj = {}
for r in rows: subj.setdefault(r["subject"], set()).add(r["split"])
for s, sp in subj.items():
    if len(sp) > 1: errs.append(f"subject {s} in multiple splits {sp}")

print(f"{'clip':18}{'label':16}{'age':6}{'T':>5}{'fps':>6}{'res':>11}{'leg/torso':>10}{'head/torso':>11}  keys")
for i in info: print(f"{i[0]:18}{i[1]:16}{i[2]:6}{i[3]:5d}{i[4]:6.1f}{i[5]:>11}{i[6]:10.2f}{i[7]:11.2f}  {','.join(i[8])}")
X = np.stack(batch); y = np.array(labels)
print(f"\nX (N,C,T,V,M) = {X.shape}, finite={np.isfinite(X).all()}, class counts={dict(zip(LABELS, np.bincount(y, minlength=len(LABELS)).tolist()))}")
print("splits per subject:", {s: sorted(v) for s, v in subj.items()})
print("\nERRORS:" if errs else "\nALL CHECKS PASSED")
for e in errs: print(" -", e)
sys.exit(1 if errs else 0)
