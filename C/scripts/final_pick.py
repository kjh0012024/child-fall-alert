"""Chooses among candidate classifiers on validation data, then checks the adoption conditions of runs_final/criteria.md.

  python scripts/final_pick.py runs_final/final_lstc.md --current "NAME=run/best.pt" --models "NAME=r0/best.pt,r1/best.pt" ...

Condition and run: highest macro-F1 (mean over runs, then the best run), alarm threshold 0.5 or 0.8 chosen the same
way. Two selection scores are reported: clean val (original rule) and the mean of three val sets (added candidates).
Probabilities are cached next to the report, so a stopped run continues.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import eval_all
from eval_all import THRESHOLDS, conditions, score, windows

VAL = ("val", "val child legs hidden", "val child strip hidden")
CHILD = ("child synthetic test", "child synthetic test, lower box", "child synthetic test, pillar box")
REAL = "real children 36-71 months (unseen)"


def pick(f1, keys):
    """f1[group][thr] = array (runs, sets). -> group, threshold, run index with the best mean over `keys` columns."""
    g, t = max(((g, t) for g in f1 for t in THRESHOLDS), key=lambda k: f1[k[0]][k[1]][:, keys].mean())
    return g, t, int(f1[g][t][:, keys].mean(1).argmax())


def checks(r, cur, rule_real):
    """r, cur: {condition: score tuple} of the chosen run and the current model."""
    a, e = r["adult test"], r["external"]
    return [("adult test: falls >= 30, normals alarmed <= 5", a[0] >= 30 and a[2] <= 5, f"{a[0]:.0f}/{a[1]:.0f}, {a[2]:.0f}/{a[3]:.0f}"),
            ("external: falls 6/6, normals alarmed <= 1", e[0] >= 6 and e[2] <= 1, f"{e[0]:.0f}/{e[1]:.0f}, {e[2]:.0f}/{e[3]:.0f}"),
            ("real children 36-71 mo: alarm rate <= rule", r[REAL][2] / r[REAL][3] <= rule_real,
             f"{r[REAL][2] / r[REAL][3]:.1%} vs rule {rule_real:.1%}"),
            *[(f"{c}: more falls than current", r[c][0] > cur[c][0], f"{r[c][0]:.0f} vs {cur[c][0]:.0f} of {r[c][1]:.0f}") for c in CHILD]]


def self_check():
    f1 = {"a": {0.5: np.array([[.9, .1, .1], [.8, .2, .2]]), 0.8: np.zeros((2, 3))},
          "b": {0.5: np.array([[.7, .7, .7]]), 0.8: np.zeros((1, 3))}}
    assert pick(f1, [0]) == ("a", 0.5, 0) and pick(f1, [0, 1, 2]) == ("b", 0.5, 0)
    good = {c: (35, 36, 0, 100) for c in CHILD + (REAL, "adult test")} | {"external": (6, 6, 0, 7)}
    assert all(ok for _, ok, _ in checks(good, {c: (30, 36, 0, 1) for c in CHILD}, 0.05))
    assert not checks(good | {"external": (5, 6, 0, 7)}, {c: (30, 36, 0, 1) for c in CHILD}, 0.05)[1][1]


def main():
    p = argparse.ArgumentParser(); p.add_argument("out"); p.add_argument("--current", required=True)
    p.add_argument("--models", nargs="+", required=True); p.add_argument("--device", default="mps")
    p.add_argument("--rule", default="runs_yolo26/rule/args.json"); p.add_argument("--val-only", action="store_true")
    a = p.parse_args(); self_check()
    import torch
    from rule_baseline import classify_window
    from skel import read_falls
    from train_cls import load, run_eval
    groups = dict((s.split("=", 1)[0], s.split("=", 1)[1].split(",")) for s in [a.current, *a.models])
    current = a.current.split("=", 1)[0]
    nets = {f: load(ROOT / f) for fs in groups.values() for f in fs}
    falls = read_falls([ROOT / "data/fall_times_a09.csv", *sorted((ROOT / "data/A_02/evidence").glob("*phase_QC.csv")),
                        ROOT / "ofsyn_child_yolo26s/fall_times.csv"])
    todo = {"val": None, "val child legs hidden": lambda: windows(ROOT / "ofsyn_child_occ_lower_val", "val", falls),
            "val child strip hidden": lambda: windows(ROOT / "ofsyn_child_occ_pillar_val", "val", falls)}
    todo.update({k: v for k, v in conditions(None).items() if k != "real children 20-35 months"})
    todo["val"] = conditions(["val"])["val"]
    if a.val_only: todo = {k: todo[k] for k in VAL}
    th = json.load(open(ROOT / a.rule))
    out = ROOT / a.out; cache = out.parent / (out.stem + "_cache"); cache.mkdir(parents=True, exist_ok=True)
    res, rule = {}, {}
    for name, make in todo.items():
        X, y, clip, feat = make(); Xt, yt = torch.from_numpy(X), torch.from_numpy(y.astype(np.int64))
        f = cache / (name.replace(" ", "_").replace(",", "") + ".npz")
        done = dict(np.load(f)) if f.exists() else {}
        inputs = {"frame": Xt}
        for run, net in nets.items():
            if run in done and len(done[run]) == len(y): continue
            if net.center not in inputs:                       # same windows, built the way this model was trained
                eval_all.CENTER = net.center; X2, y2, clip2, _ = make(); eval_all.CENTER = "frame"
                assert (y2 == y).all() and clip2 == clip
                inputs[net.center] = torch.from_numpy(X2)
            Xt = inputs[net.center]
            if a.device != "cpu":                   # the accelerator must reproduce the CPU on this model first
                ref = np.asarray(run_eval(net.cpu(), Xt[:64], yt[:64], "cpu")[1])
                got = np.asarray(run_eval(net.to(a.device), Xt[:64], yt[:64], a.device)[1])
                assert np.abs(ref - got).max() < 1e-3, f"{a.device} differs from cpu for {run}: use --device cpu"
            done[run] = np.asarray(run_eval(net.to(a.device), Xt, yt, a.device)[1])[:, 1]
            np.savez(f, **done); print("predicted", name, run, flush=True)
        res[name] = {run: {t: score(y, done[run], clip, t) for t in THRESHOLDS} for run in nets}
        rule[name] = score(y, classify_window(feat, th["t_tilt"], th["t_drop"], th["both"])[:, 1], clip, 0.5)
        print("done", name, flush=True)

        if not all(v in res for v in VAL): continue
        f1 = {g: {t: np.array([[res[v][r][t][4] for v in VAL] for r in fs]) for t in THRESHOLDS} for g, fs in groups.items()}
        md = ["# Candidate selection (validation) and adoption check", "", "## Validation macro-F1, mean over runs", "",
              "| model (runs) | threshold | " + " | ".join(VAL) + " | mean of 3 |", "|" + "---|" * 6]
        md += [f"| {g} ({len(f1[g][t])}) | {t} | " + " | ".join(f"{x:.3f}" for x in f1[g][t].mean(0)) + f" | {f1[g][t].mean():.3f} |"
               for g in f1 for t in THRESHOLDS]
        for c in [k for k in res if k not in VAL]:
            md += ["", f"## {c}", "", "| model | threshold | falls caught | normal alarmed | macro-F1 | recall | false alarm |", "|" + "---|" * 7]
            for g, fs in groups.items():
                for t in THRESHOLDS:
                    r = np.array([res[c][x][t] for x in fs], float).mean(0)
                    md.append(f"| {g} | {t} | {r[0]:.1f}/{r[1]:.0f} | {r[2]:.1f}/{r[3]:.0f} ({r[2] / max(r[3], 1):.1%}) | {r[4]:.3f} | {r[5]:.3f} | {r[6]:.3f} |")
            q = rule[c]
            md.append(f"| rule | - | {q[0]}/{q[1]} | {q[2]}/{q[3]} ({q[2] / max(q[3], 1):.1%}) | {q[4]:.3f} | {q[5]:.3f} | {q[6]:.3f} |")
        needed = ("adult test", "external", REAL) + CHILD
        if all(c in res for c in needed):
            cur = {c: res[c][groups[current][0]][0.5] for c in needed}          # the current model as deployed
            for label, keys in (("clean val (original rule)", [0]), ("mean of 3 val sets", [0, 1, 2])):
                g, t, i = pick(f1, keys); run = groups[g][i]
                md += ["", f"## Chosen by {label}: {g}, threshold {t}, run `{run}`", "", "| condition | result | value |", "|---|---|---|"]
                md += [f"| {n} | {'pass' if ok else 'FAIL'} | {v} |"
                       for n, ok, v in checks({c: res[c][run][t] for c in needed}, cur, rule[REAL][2] / rule[REAL][3])]
        out.write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
