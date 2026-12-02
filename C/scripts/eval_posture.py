"""How often does judge.posture() see a lying child as lying? Synthetic child clips with timed action labels.

  python scripts/eval_posture.py ofsyn_child_yolo26s data/omnifall_child_tables/intervals_6590.csv runs_final/posture_child.md

Frames inside "lying"/"fallen" intervals should be 1 (lying); inside "walk"/"standing"/"sitting" they should be 0.
Interval = share of its frames; "mostly seen" = at least 80 % of an interval's frames judged lying (intervals >= 1 s).
"""
import csv, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from judge import posture

LYING, UPRIGHT = ("fallen", "lying"), ("walk", "standing", "sitting")


def main(data, intervals, out):
    data = Path(data); cache, rows = {}, {a: [] for a in LYING + UPRIGHT}
    have = {r["clip_id"] for r in csv.DictReader(open(data / "labels.csv", encoding="utf-8-sig"))}
    for r in csv.DictReader(open(intervals, encoding="utf-8-sig")):
        c = "ofsyn_" + Path(r["archive_member"]).stem; a = r["source_action"]
        if a not in rows or c not in have: continue
        if c not in cache:
            d = np.load(data / "poses" / f"{c}.npz")
            t = d["time_s"] if "time_s" in d.files else np.arange(len(d["keypoints"])) / float(d["fps"])
            cache[c] = (posture(d["keypoints"]), t)
        s, t = cache[c]; m = (t >= float(r["start_s"])) & (t < float(r["end_s"]))
        if m.any(): rows[a].append(((s[m] == 1).mean(), (s[m] == 0).mean(), (s[m] == -1).mean(), m.sum(), float(r["end_s"]) - float(r["start_s"])))
    md = ["# Posture check on synthetic child clips (YOLO26s)", "", "| action | intervals | frames judged lying | upright | cannot judge | intervals >= 1 s mostly seen as lying |", "|" + "---|" * 6]
    for a, v in rows.items():
        v = np.array(v); w = v[:, 3] / v[:, 3].sum(); long = v[v[:, 4] >= 1]
        md.append(f"| {a} | {len(v)} | " + " | ".join(f"{(v[:, i] * w).sum():.1%}" for i in range(3)) + f" | {(long[:, 0] >= 0.8).mean():.1%} of {len(long)} |")
    Path(out).write_text("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__":
    main(*sys.argv[1:4])
