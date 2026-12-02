"""Priority changed (user, 2026-11-30): a missed fall matters, a false alarm much less. Validation sets only.

  python scripts/recall_options.py runs_final/final_lstc_cache runs_final/recall_options.md

For every model group: one model (mean over its runs) or the run ensemble, several alarm thresholds, optionally
OR-ed with the rule baseline. For each false-alarm budget (mean over the three val sets) the option that misses
the fewest falls is listed.
"""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from eval_all import score, windows, join
from rule_baseline import classify_window
from skel import read_falls

NAMES = {"lstc_yolo": "current", "lstc_adult_occ": "adult+aug", "lstc_mix": "child", "lstc_mix_occ": "child+aug", "lstc_vocc": "child+videoocc",
         "lstc_vocc_occ": "child+videoocc+aug", "lstc_hard_occ": "hard"}
THR = (0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8)
BUDGETS = (0.10, 0.20, 0.30, 0.40, 0.50)


def best_within(table, budget):
    """table {option: (missed fraction, false-alarm fraction)} -> option with the fewest misses inside the budget."""
    ok = [o for o, (m, f) in table.items() if f <= budget]
    return min(ok, key=lambda o: table[o]) if ok else None


def main(cache, out):
    assert best_within({"a": (.2, .05), "b": (.1, .15), "c": (.05, .5)}, .2) == "b" and best_within({"a": (0, .5)}, .1) is None
    falls = read_falls([ROOT / "data/fall_times_a09.csv", *sorted((ROOT / "data/A_02/evidence").glob("*phase_QC.csv")),
                        ROOT / "ofsyn_child_yolo26s/fall_times.csv"])
    child = {r.split(",")[0] for r in open(ROOT / "train_mix_child/labels.csv", encoding="utf-8-sig") if ",child," in r}
    sets = {"val": join([windows(ROOT / "upfall_A09_yolo26", "val", falls), windows(ROOT / "train_mix_child", "val", falls, keep=child)]),
            "val_child_legs_hidden": windows(ROOT / "ofsyn_child_occ_lower_val", "val", falls),
            "val_child_strip_hidden": windows(ROOT / "ofsyn_child_occ_pillar_val", "val", falls)}
    th = json.load(open(ROOT / "runs_yolo26/rule/args.json"))
    P, R = {}, {}
    for name, (X, y, clip, feat) in sets.items():
        d = np.load(ROOT / cache / f"{name}.npz")
        R[name] = classify_window(feat, th["t_tilt"], th["t_drop"], th["both"])[:, 1] > 0.5
        for k in sorted(d.files):
            assert len(d[k]) == len(y), (name, k)
            P.setdefault(k.split("/")[-2].rsplit("_s", 1)[0], {}).setdefault(name, []).append(d[k])
    rows = {}
    for g, per in P.items():
        for ens in (False, True):
            if ens and len(per["val"]) < 3: continue
            for rule in (False, True):
                for t in THR:
                    cells = []
                    for name, (X, y, clip, _) in sets.items():
                        ps = [np.mean(per[name], 0)] if ens else per[name]
                        r = [score(y, np.where(R[name], 1.0, q) if rule else q, clip, t) for q in ps]
                        cells.append(np.array(r, float).mean(0)[:4])
                    rows[NAMES[g], "ensemble" if ens else "one", t, "+rule" if rule else ""] = cells
    miss = lambda c: float(np.mean([1 - a / b for a, b, _, _ in c])); fa = lambda c: float(np.mean([x / n for _, _, x, n in c]))
    table = {o: (miss(c), fa(c)) for o, c in rows.items()}
    cell = lambda c: f"{c[1] - c[0]:.1f}/{c[1]:.0f} missed, {c[2] / c[3]:.0%} alarm"
    head = ["| budget | model | runs | threshold | rule | clean | legs hidden | strip hidden | mean missed | mean alarm |", "|" + "---|" * 10]
    line = lambda b, o: f"| {b} | {o[0]} | {o[1]} | {o[2]} | {o[3] or '-'} | " + " | ".join(map(cell, rows[o])) + f" | {table[o][0]:.1%} | {table[o][1]:.1%} |"
    md = ["# Fewest missed falls within a false-alarm budget (validation only)", ""] + head
    md += [line(f"<= {b:.0%}", best_within(table, b)) for b in BUDGETS if best_within(table, b)]
    md += ["", "## Reference points", ""] + head
    md += [line("-", o) for o in (("current", "one", 0.5, ""), ("child+videoocc+aug", "one", 0.8, ""))]
    md += ["", "## child+videoocc+aug, ensemble, no rule", ""] + head + [line("-", ("child+videoocc+aug", "ensemble", t, "")) for t in THR]
    for title, runs, rl in (("one model", "one", ""), ("one model + rule", "one", "+rule"), ("ensemble + rule", "ensemble", "+rule")):
        md += ["", f"## child+videoocc+aug, {title}", ""] + head + [line("-", ("child+videoocc+aug", runs, t, rl)) for t in (0.1, 0.2, 0.3, 0.5)]
    (ROOT / out).write_text("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__":
    main(*sys.argv[1:3])
