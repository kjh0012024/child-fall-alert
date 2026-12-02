"""Which UP-Fall activities are classified wrong: miss rate on fall windows, false-alarm rate on normal windows.

  python scripts/errors_by_activity.py runs_a09 --models rule tcn_adult_child shiftgcn... --out runs_a09/errors_by_activity.md

A model name matches runs/NAME and runs/NAME_s<seed>; counts of all seeds are pooled.
"""
import argparse, csv, re
from collections import defaultdict
from pathlib import Path

NAMES = {1: "fall forward (hands)", 2: "fall forward (knees)", 3: "fall backwards", 4: "fall sideways", 5: "fall missing a chair",
         6: "walking", 7: "standing", 8: "sitting", 9: "picking up an object", 10: "jumping", 11: "lying down"}

p = argparse.ArgumentParser(); p.add_argument("runs"); p.add_argument("--models", nargs="+", required=True); p.add_argument("--out", required=True)
a = p.parse_args()
md = ["Activity names follow the UP-Fall numbering (A1-A11); external rows are datasets. Each cell: wrong windows / windows (rate), seeds pooled.",
      "Fall activities also contain normal windows (before the fall).", ""]
for split in ("test", "ext"):
    table = defaultdict(lambda: [0, 0])                              # (activity, true label, model) -> wrong, total
    for m in a.models:
        runs = [d for d in Path(a.runs).iterdir() if re.fullmatch(re.escape(m) + r"(_s\d+)?", d.name) and (d / f"{split}_preds.csv").exists()]
        assert runs, f"no {split}_preds.csv for {m}"
        for d in runs:
            for r in csv.DictReader(open(d / f"{split}_preds.csv")):
                if split == "test":
                    n = int(re.search(r"A(\d+)T", r["clip_id"])[1]); act = (n, f"A{n} {NAMES[n]}")
                else:                                                 # the external set mixes datasets: group by dataset
                    act = (0, r["clip_id"].split("_")[0])
                pred = "fall" if float(r["p_fall"]) > float(r["p_normal"]) else "normal"
                cell = table[act, r["label"], m]; cell[0] += pred != r["label"]; cell[1] += 1
    for label, title in (("fall", "missed falls"), ("normal", "false alarms")):
        md += [f"## {split}: {title}", "", f"| {'activity' if split == 'test' else 'dataset'} | " + " | ".join(a.models) + " |", "|" + "---|" * (len(a.models) + 1)]
        total = {m: [0, 0] for m in a.models}
        for act in sorted({k[0] for k in table if k[1] == label}):
            cells = []
            for m in a.models:
                w, n = table[act, label, m]; total[m][0] += w; total[m][1] += n
                cells.append(f"{w}/{n} ({w / n:.2f})" if n else "-")
            md.append(f"| {act[1]} | " + " | ".join(cells) + " |")
        md += ["| **all** | " + " | ".join(f"{w}/{n} ({w / n:.3f})" for w, n in total.values()) + " |", ""]
Path(a.out).write_text("\n".join(md) + "\n"); print("\n".join(md))
