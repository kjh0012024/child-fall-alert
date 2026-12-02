"""Fall start/end per clip from Member A's per-frame UP-Fall tags (pack 09), for B's pack with child copies.

  python scripts/fall_times.py 09_UPFall_MediaPipe_COCO17_classifier upfall_A09_child data/fall_times_a09.csv

Times are seconds from the first frame of each clip (frame index / fps). Tags 1-5 are the UP-Fall fall actions.
"""
import csv, sys
from pathlib import Path
import numpy as np

raw, pack, out = map(Path, sys.argv[1:4])
read = lambda p: list(csv.DictReader(open(p, encoding="utf-8-sig")))
rows, missing = [], []
for r in read(pack / "labels.csv"):
    if r["label"] == "normal": continue
    parent = r["clip_id"].rsplit("_child", 1)[0]
    frames = read(raw / "frames" / f"{parent}.csv")
    i = [k for k, f in enumerate(frames)
         if f["use_for_phase_label"] == "1" and f["nearest_original_tag"] and 1 <= float(f["nearest_original_tag"]) <= 5]
    if not i:
        missing.append(r["clip_id"]); continue
    d = np.load(pack / "poses" / f"{r['clip_id']}.npz", allow_pickle=False)
    sec = len(d["keypoints"]) / float(d["fps"])
    # shortcut: child copies assume B's time scaling is uniform over a fall clip; confirm with Member B
    t0, t1 = i[0] / len(frames) * sec, (i[-1] + 1) / len(frames) * sec
    assert 0 <= t0 < t1 <= sec + 1e-6, r["clip_id"]
    rows.append([r["clip_id"], f"{t0:.3f}", f"{t1:.3f}"])
out.parent.mkdir(parents=True, exist_ok=True)
with open(out, "w", newline="") as f:
    w = csv.writer(f); w.writerow(["clip_id", "fall_from_s", "fall_to_s"]); w.writerows(rows)
print(f"{len(rows)} fall clips -> {out} | no fall tag: {len(missing)} {missing[:5]}")
