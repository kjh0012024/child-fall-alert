"""Collect every run into one results table (+ learning curves, confusion matrices).

  python scripts/results.py runs            # reads runs/*/{val,test}_preds.csv, log.csv, args.json
Writes runs/results.md and, if matplotlib is installed, runs/curves.png.
Runs named <name>_s<seed> are also summarised as mean ± std over seeds.
Any csv with columns clip_id,label,age + one p_<class> column per class counts as a run
(e.g. Member D's rule / fusion output dropped into runs/<name>/val_preds.csv).
"""
import csv, json, re, sys
from pathlib import Path
import numpy as np


def metrics(y, probs):  # same as train_cls.metrics, repeated so this file runs without torch
    n = probs.shape[1]; cm = np.zeros((n, n), int); np.add.at(cm, (y, probs.argmax(1)), 1)
    tp = np.diag(cm); f1 = np.where(cm.sum(0) + cm.sum(1) > 0, 2 * tp / np.maximum(cm.sum(0) + cm.sum(1), 1), np.nan)  # class absent everywhere -> nan, not 0
    return cm, f1, tp[-1] / cm[-1].sum() if cm[-1].sum() else np.nan


def row(name, split, cond, rows):
    classes = [k[2:] for k in rows[0] if k.startswith("p_")]
    y = np.array([classes.index(r["label"]) for r in rows])
    probs = np.array([[float(r[f"p_{c}"]) for c in classes] for r in rows])
    cm, f1, rec = metrics(y, probs)
    per = ", ".join(f"{c} {v:.3f}" for c, v in zip(classes, f1))
    return f"| {name} | {split} | {cond} | {len(y)} | {np.nanmean(f1):.3f} | {per} | {classes[-1]} {rec:.3f} |", cm, classes


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "runs")
    lines = ["| run | split | condition | n | macro-F1 | F1 per class | recall (most severe class) |", "|" + "---|" * 7]
    cms, hyper, seeds = [], ["| run | hyper-parameters |", "|---|---|"], {}
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        if (d / "args.json").exists():
            args = json.load(open(d / "args.json"))
            hyper.append(f"| {d.name} | " + ", ".join(f"{k}={v}" for k, v in args.items() if k not in ("data", "out")) + " |")
        for split in ("val", "test", "ext"):
            f = d / f"{split}_preds.csv"
            if not f.exists(): continue
            rows = list(csv.DictReader(open(f)))
            conds = {"all": rows, "adult": [r for r in rows if r["age"] == "adult"], "child": [r for r in rows if r["age"] != "adult"]}
            m = re.fullmatch(r"(.*)_s\d+", d.name)
            classes = [k[2:] for k in rows[0] if k.startswith("p_")]
            _, f1, rec = metrics(np.array([classes.index(r["label"]) for r in rows]), np.array([[float(r[f"p_{c}"]) for c in classes] for r in rows]))
            seeds.setdefault((m[1] if m else d.name, split), []).append((np.nanmean(f1), rec))
            for cond, rs in conds.items():
                if rs and (cond == "all" or len(rs) < len(rows)):
                    line, cm, classes = row(d.name, split, cond, rs); lines.append(line)
                    if cond == "all": cms.append(f"**{d.name} / {split}** (rows = truth, cols = prediction: {', '.join(classes)})\n\n```\n{cm}\n```")
    summary = ["| run | split | seeds | macro-F1 | recall (most severe class) |", "|" + "---|" * 5]
    for (name, split), v in sorted(seeds.items(), key=lambda kv: (("val", "test", "ext").index(kv[0][1]), kv[0][0])):
        mean, std = np.mean(v, 0), np.std(v, 0)
        summary.append(f"| {name} | {split} | {len(v)} | " + " | ".join(f"{a:.3f} ± {b:.3f}" if len(v) > 1 else f"{a:.3f}" for a, b in zip(mean, std)) + " |")
    md = "\n".join(["# Summary (mean ± std over seeds)", ""] + summary + ["", "# Classification results", ""] + lines + ["", "# Hyper-parameters", ""] + hyper + ["", "# Confusion matrices", ""] + cms) + "\n"
    (root / "results.md").write_text(md); print(md)

    logs = [d / "log.csv" for d in sorted(root.iterdir()) if (d / "log.csv").exists()]
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed -> skipped curves.png"); return
    if not logs: return
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for f in logs:
        L = {k: [float(r[k]) for r in csv.DictReader(open(f))] for k in ("epoch", "train_loss", "val_loss", "val_macro_f1")}
        for a, k in zip(ax, ("train_loss", "val_loss", "val_macro_f1")): a.plot(L["epoch"], L[k], label=f.parent.name)
    for a, k in zip(ax, ("train loss", "val loss", "val macro-F1")): a.set_title(k); a.set_xlabel("epoch"); a.grid(alpha=.3)
    ax[0].legend(fontsize=6, ncol=2); fig.tight_layout(); fig.savefig(root / "curves.png", dpi=150)
    print(f"saved {root / 'curves.png'}")


if __name__ == "__main__":
    main()
