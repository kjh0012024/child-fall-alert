"""Why the alarm threshold is what it is: clip scores of falls and normals on the three VALIDATION sets, and the
threshold each allowed share of missed falls gives (rule OR-ed, as deployed).

  python scripts/score_distribution.py runs_final/score_distribution.md

Score of a clip = highest 3-run average probability among its windows (falls: fall-labelled windows only).
Needs the probabilities cached by final_pick.py. Never uses test data.
"""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from eval_all import conditions, windows
from rule_baseline import classify_window
from skel import read_falls

EDGES = [0, .1, .2, .3, .5, .7, .9, 1.01]
ALLOWED = (0.005, 0.01, 0.02, 0.05)


def threshold_for(fall_scores, by_rule, allowed):
    """Highest threshold (alarm: score > threshold or rule) that misses at most `allowed` falls."""
    low = np.sort(fall_scores[~by_rule])
    return float(low[allowed]) - 1e-6 if len(low) > allowed else 0.99


def main(out):
    s, r = np.array([.9, .1, .3, .05]), np.array([False, False, False, True])
    assert abs(threshold_for(s, r, 0) - 0.1) < 1e-5 and abs(threshold_for(s, r, 1) - 0.3) < 1e-5
    th = json.load(open(ROOT / "deploy/rule_args.json"))
    falls = read_falls([ROOT / "data/fall_times_a09.csv", *sorted((ROOT / "data/A_02/evidence").glob("*phase_QC.csv")),
                        ROOT / "ofsyn_child_yolo26s/fall_times.csv"])
    sets = {"val": conditions(["val"])["val"](), "val_child_legs_hidden": windows(ROOT / "ofsyn_child_occ_lower_val", "val", falls),
            "val_child_strip_hidden": windows(ROOT / "ofsyn_child_occ_pillar_val", "val", falls)}
    F, Fr, N, Nr = [], [], [], []
    for name, (X, y, clip, feat) in sets.items():
        p = np.mean([v for k, v in np.load(ROOT / f"runs_final/final_lstc_cache/{name}.npz").items() if "lstc_vocc_occ_s" in k], 0)
        rule = classify_window(feat, th["t_tilt"], th["t_drop"], th["both"])[:, 1] > 0.5; c = np.array(clip)
        for u in sorted(set(c)):
            m = c == u
            if y[m].any(): F.append(p[m & y].max()); Fr.append(bool(rule[m & y].any()))
            else: N.append(p[m].max()); Nr.append(bool(rule[m].any()))
    F, Fr, N, Nr = map(np.array, (F, Fr, N, Nr))
    md = [f"# Clip scores on validation: {len(F)} falls, {len(N)} normal clips (3 sets)", "",
          "Score of a clip = highest 3-run average among its windows (falls: fall-labelled windows). Validation only.", "",
          "| score | falls | normals |", "|---|---|---|"]
    for a, b in zip(EDGES[:-1], EDGES[1:]):
        f, n = (F >= a) & (F < b), (N >= a) & (N < b)
        md.append(f"| {a:.1f}-{min(b, 1):.1f} | {f.sum()} ({f.mean():.1%}) | {n.sum()} ({n.mean():.1%}) |")
    md += ["", f"Fall score: median {np.median(F):.3f}, 10th percentile {np.percentile(F, 10):.3f}, 5th {np.percentile(F, 5):.3f}, lowest {F.min():.3f}. "
           f"Normal score: median {np.median(N):.3f}, 90th percentile {np.percentile(N, 90):.3f}.", "",
           "| allowed misses | threshold | falls missed | normal clips alarmed |", "|---|---|---|---|"]
    for a in ALLOWED:
        t = threshold_for(F, Fr, int(a * len(F)))
        md.append(f"| <= {a:.1%} ({int(a * len(F))}) | {t:.3f} | {int(((F <= t) & ~Fr).sum())} | {np.mean((N > t) | Nr):.1%} |")
    miss, alarm = int(((F <= 0.2) & ~Fr).sum()), float(np.mean((N > 0.2) | Nr))
    md += ["", f"Deployed 0.2: missed {miss}/{len(F)} ({miss / len(F):.2%}), normal clips alarmed {alarm:.1%} (pooled over the three sets)."]
    (ROOT / out).write_text("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__":
    main(sys.argv[1])
