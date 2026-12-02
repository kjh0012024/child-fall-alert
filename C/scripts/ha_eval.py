"""Pre-registered comparison of criteria.md 추가 후보 4.

  LSTC_MDA_DIR=... python scripts/ha_eval.py runs_final/highangle/NAME.md "NAME=s0/best.pt,s1/best.pt,s2/best.pt" ...

A = the three existing validation sets, B = Member B's high-angle validation copies. For each: normal false-alarm rate at
an allowed number of missed falls (one model + rule, mean of the runs), and the deployed way (3-run mean + rule, 0.2).
"""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from eval_all import score, windows, join
from miss_budget import GRID, at_budget
from rule_baseline import classify_window
from skel import read_falls


def main(out, specs):
    import torch
    from train_cls import load, run_eval
    falls = read_falls([ROOT / "data/fall_times_a09.csv", *sorted((ROOT / "data/A_02/evidence").glob("*phase_QC.csv")),
                        ROOT / "ofsyn_child_yolo26s/fall_times.csv"])
    child = {r.split(",")[0] for r in open(ROOT / "train_mix_child/labels.csv", encoding="utf-8-sig") if ",child," in r}
    sets = {"A": [join([windows(ROOT / "upfall_A09_yolo26", "val", falls), windows(ROOT / "train_mix_child", "val", falls, keep=child)]),
                  windows(ROOT / "ofsyn_child_occ_lower_val", "val", falls), windows(ROOT / "ofsyn_child_occ_pillar_val", "val", falls)]}
    ha = ROOT / "highangle_val"; ha_falls = read_falls([ha / "fall_times.csv"])
    sets["B"] = [windows(ha, "val", ha_falls, keep={p.stem for p in (ha / "poses").glob(f"*_ha{g}.npz")}) for g in (30, 45, 60)]
    budgets = {"A": (4, 2), "B": (5,)}
    th = json.load(open(ROOT / "runs_yolo26/rule/args.json"))
    md = ["# High-angle comparison (validation only)", ""]
    for name, make in sets.items():
        for n, (X, y, clip, _) in enumerate(make):
            print(name, n, len(y), "windows", len(set(clip)), "clips", flush=True)
    for spec in specs:
        label, files = spec.split("=", 1); nets = [load(ROOT / f) for f in files.split(",")]
        assert all(net.center == "frame" for net in nets)
        md += [f"## {label}", ""]
        for name, parts in sets.items():
            rules = [classify_window(f, th["t_tilt"], th["t_drop"], th["both"])[:, 1] > 0.5 for *_, f in parts]
            probs = [[np.asarray(run_eval(net, torch.from_numpy(X), torch.from_numpy(y.astype(np.int64)), "cpu")[1])[:, 1] for net in nets]
                     for X, y, _, _ in parts]
            points = []
            for t in GRID:
                missed, alarm = [], []
                for (X, y, clip, _), ps, rule in zip(parts, probs, rules):
                    r = np.array([score(y, np.where(rule, 1.0, p), clip, t) for p in ps], float).mean(0)
                    missed.append(r[1] - r[0]); alarm.append(r[2] / r[3])
                points.append((float(t), float(sum(missed)), float(np.mean(alarm))))
            ens = [score(y, np.where(rule, 1.0, np.mean(ps, 0)), clip, 0.2) for (X, y, clip, _), ps, rule in zip(parts, probs, rules)]
            total = sum(r[1] for r in ens)
            md.append(f"**{name}** ({total} fall clips)")
            for b in budgets[name]:
                c = at_budget(points, b)
                md.append(f"- missed <= {b}: false alarms {c[2]:.1%} (thr {c[0]:.3f})" if c else f"- missed <= {b}: not reachable")
            md.append(f"- 3-run mean + rule @0.2: missed {total - sum(r[0] for r in ens)}/{total}, false alarms "
                      f"{np.mean([r[2] / r[3] for r in ens]):.1%} (per set: " + ", ".join(f"{r[1] - r[0]} missed {r[2] / r[3]:.1%}" for r in ens) + ")")
            md.append("")
            (ROOT / out).parent.mkdir(parents=True, exist_ok=True); (ROOT / out).write_text("\n".join(md) + "\n"); print("\n".join(md[-6:]), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
