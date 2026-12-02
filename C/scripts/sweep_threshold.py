"""Threshold sweep of the chosen setting (3-run average of vocc_occ, optionally OR-ed with the rule), validation only.

  python scripts/sweep_threshold.py lstc_vocc_occ runs_final/threshold_sweep.md
"""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from eval_all import conditions, windows, score
from rule_baseline import classify_window
from skel import read_falls


def steps(points):
    """points [(thr, missed, alarm)] -> for every miss count reached, the point with the lowest alarm rate."""
    best = {}
    for t, m, f in points:
        if m not in best or f < best[m][1]: best[m] = (t, f)
    return [(m, *best[m]) for m in sorted(best)]


def main(group, out):
    assert steps([(0.1, 0, .5), (0.2, 0, .4), (0.3, 2, .3)]) == [(0, 0.2, .4), (2, 0.3, .3)]
    falls = read_falls([ROOT / "data/fall_times_a09.csv", *sorted((ROOT / "data/A_02/evidence").glob("*phase_QC.csv")),
                        ROOT / "ofsyn_child_yolo26s/fall_times.csv"])
    th = json.load(open(ROOT / "runs_yolo26/rule/args.json"))
    sets = {"val": conditions(["val"])["val"](), "val_child_legs_hidden": windows(ROOT / "ofsyn_child_occ_lower_val", "val", falls),
            "val_child_strip_hidden": windows(ROOT / "ofsyn_child_occ_pillar_val", "val", falls)}
    data = []
    for n, (X, y, clip, feat) in sets.items():
        d = np.load(ROOT / "runs_final/final_lstc_cache" / f"{n}.npz")
        ps = [d[k] for k in d.files if k.split("/")[-2].rsplit("_s", 1)[0] == group]; assert len(ps) == 3
        data.append((y, clip, np.mean(ps, 0), classify_window(feat, th["t_tilt"], th["t_drop"], th["both"])[:, 1] > 0.5))
    run = lambda t, rule: [score(y, np.where(r, 1.0, p) if rule else p, c, t) for y, c, p, r in data]
    total = lambda res: (int(sum(x[1] - x[0] for x in res)), float(np.mean([x[2] / x[3] for x in res])))
    md = ["# Threshold sweep, " + group + " 3-run average, validation (266 falls)"]
    for rule in (True, False):
        md += ["", f"## {'+ rule' if rule else 'classifier only'}", "", "| threshold | missed: clean / legs / strip | total | false alarm: clean / legs / strip | mean |", "|" + "---|" * 5]
        for t in (0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
            r = run(t, rule); m, f = total(r)
            md.append(f"| {t} | " + " / ".join(str(int(x[1] - x[0])) for x in r) + f" | {m} | " + " / ".join(f"{x[2] / x[3]:.0%}" for x in r) + f" | {f:.1%} |")
        pts = [(round(float(t), 3), *total(run(t, rule))) for t in np.arange(0.05, 0.951, 0.005)]
        md += ["", "Highest-value point for each miss count (lowest false alarm):", "", "| missed | threshold | mean false alarm |", "|---|---|---|"]
        md += [f"| {m} | {t:.3f} | {f:.1%} |" for m, t, f in steps(pts) if m <= 30]
    (ROOT / out).write_text("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__":
    main(*sys.argv[1:3])
