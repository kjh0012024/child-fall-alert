"""Trained classifiers on the val/test child copies and on the adult clips they were made from.

  python scripts/eval_child.py upfall_A09_child_eval --runs runs_a09 --out runs_child_eval

Evaluation only (3 s windows, binary). The children are synthetic copies of adults, so this says nothing about real
children. Adult rows are limited to the parents of the child clips, so both columns hold the same events.
"""
import argparse, csv, json, re, sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from skel import BINARY, load_windows, read_falls, window_frames
from train_cls import load, metrics
from rule_baseline import classify_window, window_features

p = argparse.ArgumentParser()
p.add_argument("data"); p.add_argument("--runs", default="runs_a09"); p.add_argument("--out", default="runs_child_eval")
p.add_argument("--onnx", action="append", default=[], help="exported binary model (export_onnx.py, frame mode), repeatable")
p.add_argument("--names", default=r"(tcn|shift|lstc)_adult(_child)?_s\d+", help="regex for run folder names")
a = p.parse_args()
root = Path(a.data)
falls = read_falls([root / "fall_times.csv", root / "child_fall_times.csv"])
labels = list(csv.DictReader(open(root / "labels.csv", encoding="utf-8-sig")))
parents = {r["clip_id"].rsplit("_child", 1)[0] for r in labels if r["age"] != "adult"}
assert parents <= {r["clip_id"] for r in labels if r["age"] == "adult"}, "a child clip has no adult parent here"
cache = {}


def windows(split, center):
    if (split, center) not in cache:
        X, y, rows = load_windows(root, split, 3.0, 0.5, 64, falls, classes=BINARY, center=center)
        who = np.array([("adult" if r["src_clip"] in parents else "skip") if r["age"] == "adult" else "child" for r in rows])
        cache[split, center] = X, y, rows, who
    return cache[split, center]


def score(y, pred, who):
    out = {}
    for g in ("adult", "child"):
        t, q = y[who == g], pred[who == g]
        f1 = np.nanmean(metrics(t, np.eye(2)[q])[1])
        out[g] = np.array([f1, (q[t == 1] == 1).mean(), (q[t == 0] == 1).mean()])
    return out


results = {}                                                  # (model, split) -> list over seeds of {group: metrics}
for run in sorted(Path(a.runs).iterdir()):
    if not (re.fullmatch(a.names, run.name) and (run / "best.pt").exists()): continue
    model = load(run / "best.pt")
    assert model.classes == BINARY and model.win_sec == 3.0, run
    for split in ("test", "val"):
        X, y, _, who = windows(split, model.center)
        with torch.no_grad():
            pred = torch.cat([model(torch.from_numpy(X[i:i + 128])) for i in range(0, len(X), 128)]).argmax(1).numpy()
        results.setdefault((re.sub(r"_s\d+$", "", run.name), split), []).append(score(y, pred, who))
for path in a.onnx:      # shortcut: assumes the export's input (3 s, default normalisation, classes normal/fall)
    import onnxruntime as ort
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    for split in ("test", "val"):
        X, y, _, who = windows(split, "frame")
        pred = np.array([sess.run(None, {"x": x[None]})[0].argmax() for x in X])      # the export has batch size 1
        results[(Path(path).stem, split)] = [score(y, pred, who)]
rule = Path(a.runs) / "rule" / "args.json"
if rule.exists():
    th = json.load(open(rule))
    for split in ("test", "val"):
        _, y, rows, who = windows(split, "frame")
        feat = []
        for r in rows:
            d = dict(np.load(root / "poses" / f"{r['src_clip']}.npz", allow_pickle=False))
            feat.append(window_features(d["keypoints"][window_frames(d, r["t0"], th["win"], 64)], th["win"]))
        pred = classify_window(np.array(feat), th["t_tilt"], th["t_drop"], th["both"]).argmax(1)
        results[("rule", split)] = [score(y, pred, who)]
assert results, f"no run matching {a.names} in {a.runs}"

lines = []
for split in ("test", "val"):
    _, y, _, who = windows(split, "frame")
    n = {g: (int((who == g).sum()), int(((who == g) & (y == 1)).sum())) for g in ("adult", "child")}
    lines += [f"## {split}: adult {n['adult'][0]} windows ({n['adult'][1]} fall), child {n['child'][0]} ({n['child'][1]} fall)", "",
              "| model | seeds | adult F1 | child F1 | adult fall recall | child fall recall | adult false alarm | child false alarm |",
              "|" + "---|" * 8]
    for (name, s), seeds in results.items():
        if s != split: continue
        v = {g: np.array([x[g] for x in seeds]) for g in ("adult", "child")}
        cell = lambda g, k: f"{v[g][:, k].mean():.3f}" + (f" ± {v[g][:, k].std():.3f}" if len(seeds) > 1 else "")
        lines.append(f"| {name} | {len(seeds)} | " + " | ".join(cell(g, k) for k in range(3) for g in ("adult", "child")) + " |")
    lines.append("")
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
(out / "results.md").write_text("\n".join(lines))
print("\n".join(lines))
