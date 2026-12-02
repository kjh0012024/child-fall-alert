"""The miss-first yardstick: normal false-alarm rate at an allowed number of missed validation falls (266 in all).

  LSTC_MDA_DIR=... python scripts/miss_budget.py runs_final/miss_budget.md "NAME=r0/best.pt,r1/best.pt,r2/best.pt" ...

Probabilities already cached by final_pick.py (same windows, same paths) are reused. One model OR-ed with the rule baseline, mean over the runs; for each budget the highest threshold that stays within
it (grid), and the mean false-alarm rate of the three validation sets there.
"""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import eval_all
from eval_all import score, windows, join
from rule_baseline import classify_window
from skel import read_falls

BUDGETS = (2, 4, 7, 18)
GRID = np.r_[0.02:0.2:0.005, 0.2:0.96:0.01]


def at_budget(points, budget):
    """points [(threshold, missed, false-alarm rate)] -> the lowest-alarm point with missed <= budget, or None."""
    ok = [p for p in points if p[1] <= budget + 1e-9]
    return min(ok, key=lambda p: p[2]) if ok else None


def main(out, specs):
    assert at_budget([(0.1, 1, 0.6), (0.5, 3, 0.3), (0.8, 9, 0.1)], 4) == (0.5, 3, 0.3) and at_budget([(0.5, 5, 0.1)], 4) is None
    import torch
    from train_cls import load, run_eval
    falls = read_falls([ROOT / "data/fall_times_a09.csv", *sorted((ROOT / "data/A_02/evidence").glob("*phase_QC.csv")),
                        ROOT / "ofsyn_child_yolo26s/fall_times.csv"])
    child = {r.split(",")[0] for r in open(ROOT / "train_mix_child/labels.csv", encoding="utf-8-sig") if ",child," in r}
    make = [lambda: join([windows(ROOT / "upfall_A09_yolo26", "val", falls), windows(ROOT / "train_mix_child", "val", falls, keep=child)]),
            lambda: windows(ROOT / "ofsyn_child_occ_lower_val", "val", falls), lambda: windows(ROOT / "ofsyn_child_occ_pillar_val", "val", falls)]
    th = json.load(open(ROOT / "runs_yolo26/rule/args.json"))
    built = {}
    cache = [dict(np.load(f)) if f.exists() else {} for f in
             (ROOT / "runs_final/final_lstc_cache" / f"{n}.npz" for n in ("val", "val_child_legs_hidden", "val_child_strip_hidden"))]
    md = ["# False alarms at equal missed falls (validation, mean of 3 sets, one model + rule)", "",
          "| model | " + " | ".join(f"missed <= {b}" for b in BUDGETS) + " |", "|" + "---|" * (len(BUDGETS) + 1)]
    for spec in specs:
        name, files = spec.split("=", 1)
        files = files.split(",")
        if all(f in c for c in cache for f in files):          # labels, clips and rule features do not depend on centring
            if "frame" not in built: built["frame"] = [m() for m in make]
            center = "frame"; probs = [[c[f] for f in files] for c in cache]
            assert all(len(p) == len(s[1]) for ps, s in zip(probs, built[center]) for p in ps)
        else:
            nets = [load(ROOT / f) for f in files]
            center = nets[0].center; assert all(n.center == center for n in nets)
            if center not in built:
                eval_all.CENTER = center; built[center] = [m() for m in make]; eval_all.CENTER = "frame"
            probs = [[np.asarray(run_eval(n, torch.from_numpy(X), torch.from_numpy(y.astype(np.int64)), "cpu")[1])[:, 1] for n in nets]
                     for X, y, _, _ in built[center]]
        points = []
        for t in GRID:
            missed, alarm = [], []
            for (X, y, clip, feat), ps in zip(built[center], probs):
                rule = classify_window(feat, th["t_tilt"], th["t_drop"], th["both"])[:, 1] > 0.5
                r = np.array([score(y, np.where(rule, 1.0, p), clip, t) for p in ps], float).mean(0)
                missed.append(r[1] - r[0]); alarm.append(r[2] / r[3])
            points.append((float(t), float(sum(missed)), float(np.mean(alarm))))
        cells = [at_budget(points, b) for b in BUDGETS]
        md.append(f"| {name} | " + " | ".join(f"{c[2]:.1%} (thr {c[0]:.3f})" if c else "-" for c in cells) + " |")
        (ROOT / out).write_text("\n".join(md) + "\n"); print(md[-1], flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
