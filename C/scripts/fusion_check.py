"""Does combining the rule detector with a classifier help? Window-level OR / AND on saved predictions.

  python scripts/fusion_check.py runs_a09 --models lstc_adult lstc_adult_child tcn_adult_child shift_adult_child --out runs_a09/fusion_check.md

Parameter-free on purpose (the rule gives yes/no only): OR = either says fall, AND = both say fall. Seeds are averaged.
A reference for Member D, who owns fusion; pick the method on val, not on test or ext.
"""
import argparse, csv, re
from pathlib import Path
import numpy as np


def read(f):
    rows = list(csv.DictReader(open(f)))
    return ([r["clip_id"] for r in rows], np.array([r["label"] == "fall" for r in rows]),
            np.array([float(r["p_fall"]) > float(r["p_normal"]) for r in rows]))


def scores(y, p):
    f1 = [2 * np.sum((y == c) & (p == c)) / max(np.sum(y == c) + np.sum(p == c), 1) for c in (False, True)]
    return np.array([np.mean(f1), np.sum(y & p) / max(y.sum(), 1), np.sum(~y & p) / max((~y).sum(), 1)])


def main():
    p = argparse.ArgumentParser(); p.add_argument("runs"); p.add_argument("--models", nargs="+", required=True); p.add_argument("--out", required=True)
    a = p.parse_args(); root = Path(a.runs)
    md = ["Each cell: macro-F1 / fall recall / false-alarm rate (mean over seeds)."]
    for split in ("val", "test", "ext"):
        ids, y, rule = read(root / "rule" / f"{split}_preds.csv")
        fmt = lambda v: f"{v[0]:.3f} / {v[1]:.3f} / {v[2]:.3f}"
        md += ["", f"## {split}: {len(y)} windows, {int(y.sum())} fall", "", "| model | alone | rule OR model | rule AND model |", "|---|---|---|---|",
               f"| rule | {fmt(scores(y, rule))} | | |"]
        for name in a.models:
            runs = [d for d in sorted(root.iterdir()) if re.fullmatch(re.escape(name) + r"_s\d+", d.name)]
            assert runs, f"no runs for {name}"
            res = []
            for d in runs:
                ids2, y2, m = read(d / f"{split}_preds.csv")
                assert ids2 == ids and (y2 == y).all(), f"{d.name}/{split}: windows differ from the rule's"
                res.append([scores(y, m), scores(y, rule | m), scores(y, rule & m)])
            mean = np.mean(res, 0)
            md.append(f"| {name} ({len(runs)} seeds) | " + " | ".join(fmt(v) for v in mean) + " |")
    Path(a.out).write_text("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__":
    main()
