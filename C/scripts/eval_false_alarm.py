"""False alarms on a folder of NORMAL-only clips (e.g. real child motor tasks), windows as in training.

  python scripts/eval_false_alarm.py DATA OUT.md --weights NAME=best.pt [more] [--rule runs_yolo26/rule/args.json]

A window is a false alarm when p_fall > 0.5; a clip is alarmed when any of its windows is.
"""
import argparse, collections, json, re, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


def rates(alarm, rows, key):
    """-> {group: (alarmed windows, windows, alarmed clips, clips)}"""
    groups = collections.defaultdict(lambda: [0, 0, set(), set()])
    for hit, r in zip(alarm, rows):
        g = groups[key(r)]; g[0] += bool(hit); g[1] += 1; g[3].add(r["src_clip"])
        if hit: g[2].add(r["src_clip"])
    return {k: (v[0], v[1], len(v[2]), len(v[3])) for k, v in sorted(groups.items())}


def main():
    p = argparse.ArgumentParser(); p.add_argument("data"); p.add_argument("out")
    p.add_argument("--weights", nargs="+", default=[], metavar="NAME=PATH"); p.add_argument("--rule")
    p.add_argument("--fill", action="store_true", help="fill undetected joints (skel.fill_missing) before models AND rule")
    a = p.parse_args()
    toy = [{"src_clip": c} for c in ("a", "a", "b")]
    assert rates([True, True, False], toy, lambda r: "all")["all"] == (2, 3, 1, 2)
    import torch
    from skel import BINARY, fill_missing, load_windows, to_input, window_frames
    X, y, rows = load_windows(a.data, None, 3.0, 0.5, 64, {}, classes=BINARY)
    assert len(y) and not y.any(), "expects normal clips only"
    cache = {}
    def clip(c):
        if c not in cache:
            cache[c] = dict(np.load(Path(a.data) / "poses" / f"{c}.npz"))
            if a.fill: cache[c]["keypoints"] = fill_missing(cache[c]["keypoints"])
        return cache[c]
    if a.fill:
        for i, r in enumerate(rows):
            d = clip(r["src_clip"]); X[i] = to_input(d["keypoints"][window_frames(d, r["t0"], 3.0, 64)])
    preds = {}
    if a.weights:
        from train_cls import load, run_eval
        for spec in a.weights:
            name, path = spec.split("=", 1)
            preds[name] = np.asarray(run_eval(load(path), torch.from_numpy(X), torch.from_numpy(y), "cpu")[1])[:, 1] > 0.5
            print("done", name, flush=True)
    if a.rule:
        from rule_baseline import classify_window, window_features
        th = json.load(open(a.rule)); feat = []
        for r in rows:
            d = clip(r["src_clip"])
            feat.append(window_features(d["keypoints"][window_frames(d, r["t0"], 3.0, 64)], 3.0))
        preds["rule"] = classify_window(np.array(feat), th["t_tilt"], th["t_drop"], th["both"])[:, 1] > 0.5
    def task(r):
        m = re.search(r"_GMS_(\d+)_", r["src_clip"])
        return f"{r.get('age_group', '')} task {m[1]}" if m else r.get("age_group", "all")
    md = [f"# False alarms: {Path(a.data).name} ({len(rows)} windows, {len({r['src_clip'] for r in rows})} clips, all normal"
          + (", missing joints filled)" if a.fill else ")"), "",
          "Cells: alarmed windows (%) / alarmed clips (%).", "", "| group | " + " | ".join(preds) + " |", "|" + "---|" * (len(preds) + 1)]
    def age(r): return "36-71 months (B+C)" if r.get("age_group") in ("B", "C") else "20-35 months (A)" if r.get("age_group") == "A" else "other"
    tables = {n: {**rates(v, rows, lambda r: "all"), **rates(v, rows, age), **rates(v, rows, task)} for n, v in preds.items()}
    for g in next(iter(tables.values())):
        md.append(f"| {g} | " + " | ".join(f"{w}/{n} ({w / n:.1%}) / {c}/{m} ({c / m:.1%})" for w, n, c, m in (t[g] for t in tables.values())) + " |")
    Path(a.out).write_text("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__":
    main()
