"""One table per condition for every candidate classifier, on the same windows.

  python scripts/eval_all.py runs_final/results.md --models "NAME=run_s0/best.pt,run_s1/best.pt,..." ["NAME2=..."] [--only val adult ...]

Conditions: val (adult + synthetic child; the ONLY one used to choose), adult test, external, synthetic child test,
the same child test re-extracted with a grey box over the legs / a vertical strip (real occlusion for the pose model),
adult test with keypoint occlusion, real children's motor tasks (all normal; missing OpenPose joints filled).
Cell: clips: falls caught, normal clips alarmed | windows: macro-F1, fall recall, false-alarm rate. Mean over runs.
"""
import argparse, collections, csv, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
THRESHOLDS = (0.5, 0.8)
CENTER = "frame"             # input normalization of the models being scored; set before building windows


def score(y, p, clip, thr):
    """-> (falls caught, fall clips, normal clips alarmed, normal clips, macro-F1, recall, false-alarm rate)"""
    hit = p > thr; clips = collections.defaultdict(list)
    for i, c in enumerate(clip): clips[c].append(i)
    fall = [v for v in clips.values() if y[v].any()]; norm = [v for v in clips.values() if not y[v].any()]
    f1 = [2 * np.sum((y == c) & (hit == c)) / max(np.sum(y == c) + np.sum(hit == c), 1) for c in (False, True) if (y == c).any()]
    return (sum(hit[v][y[v]].any() for v in fall), len(fall), sum(hit[v].any() for v in norm), len(norm),
            float(np.mean(f1)), float(hit[y].mean()) if y.any() else np.nan, float(hit[~y].mean()) if (~y).any() else np.nan)


def self_check():
    y = np.array([0, 1, 1, 0, 0], bool); p = np.array([.9, .6, .1, .2, .85])
    r = score(y, p, ["a", "a", "a", "b", "c"], 0.8)
    assert r[:4] == (0, 1, 1, 2) and score(y, p, ["a", "a", "a", "b", "c"], 0.5)[:4] == (1, 1, 1, 2)
    assert abs(r[6] - 2 / 3) < 1e-9 and r[5] == 0


def windows(root, split, falls, keep=None, change=None):
    """load_windows, optionally restricted to clip ids `keep` and with raw keypoints passed through `change`.
    -> X, y, clip ids, rule-baseline features (from the same raw frames)."""
    from rule_baseline import window_features
    from skel import BINARY, load_windows, to_input, window_frames
    X, y, rows = load_windows(root, split, 3.0, 0.5, 64, falls, classes=BINARY, center=CENTER)
    if keep is not None:
        m = np.array([r["src_clip"] in keep for r in rows]); X, y, rows = X[m], y[m], [r for r, k in zip(rows, m) if k]
    cache, feat = {}, []
    for i, r in enumerate(rows):
        c = r["src_clip"]
        if c not in cache:
            cache[c] = dict(np.load(Path(root) / "poses" / f"{c}.npz"))
            if change: cache[c]["keypoints"] = change(c, cache[c]["keypoints"])
        kp = cache[c]["keypoints"][window_frames(cache[c], r["t0"], 3.0, 64)]
        if change: X[i] = to_input(kp, center=CENTER)
        feat.append(window_features(kp, 3.0))
    return X, y.astype(bool), [r["src_clip"] for r in rows], np.array(feat)


def join(parts):
    return tuple(sum((p[i] for p in parts), []) if i == 2 else np.concatenate([p[i] for p in parts]) for i in range(4))


def hide(joints):
    def change(_, kp):
        k = kp.copy(); k[:, joints] = 0
        return k
    return change


def conditions(only):
    from skel import fill_missing, read_falls
    falls = read_falls([ROOT / "data/fall_times_a09.csv", *sorted((ROOT / "data/A_02/evidence").glob("*phase_QC.csv"))]
                       + [p for p in (ROOT / "ofsyn_child_yolo26s/fall_times.csv",) if p.exists()])
    adult, child, real = ROOT / "upfall_A09_yolo26", ROOT / "ofsyn_child_yolo26s", ROOT / "kinder_real_openpose_all"
    read = lambda f: list(csv.DictReader(open(f, encoding="utf-8-sig")))
    seen = {r["subject"] for r in read(adult / "labels.csv") if r["split"] == "train"}
    ext_keep = {r["clip_id"] for r in read(ROOT / "data/A_02/labels.csv") if r["subject"] not in seen}
    occ = {k: ROOT / f"ofsyn_child_occ_{k}" for k in ("lower", "pillar")}
    both = lambda: [windows(adult, "val", falls), windows(ROOT / "train_mix_child", "val", falls,
                    keep={r["clip_id"] for r in read(ROOT / "train_mix_child/labels.csv") if r.get("age") == "child"})]
    todo = {
        "val": lambda: join(both()),
        "adult test": lambda: windows(adult, "test", falls),
        "external": lambda: windows(ROOT / "data/A_02", None, falls, keep=ext_keep),
        "adult test, legs missing": lambda: windows(adult, "test", falls, change=hide([13, 14, 15, 16])),
        "adult test, one side missing": lambda: windows(adult, "test", falls, change=hide([1, 3, 5, 7, 9, 11, 13, 15])),
        "child synthetic test": lambda: windows(child, "test", falls),
        **{f"child synthetic test, {k} box": (lambda d=d: windows(d, None, falls)) for k, d in occ.items() if (d / "labels.csv").exists()},
        # age group A was used while diagnosing the missing-joint problem: B and C are the untouched ones
        "real children 36-71 months (unseen)": lambda: windows(real, None, falls, change=lambda _, k: fill_missing(k),
                    keep={r["clip_id"] for r in read(real / "labels.csv") if r["age_group"] in ("B", "C")}),
        "real children 20-35 months": lambda: windows(real, None, falls, change=lambda _, k: fill_missing(k),
                    keep={r["clip_id"] for r in read(real / "labels.csv") if r["age_group"] == "A"}),
    }
    return {k: v for k, v in todo.items() if not only or any(k.startswith(o) for o in only)}


def main():
    p = argparse.ArgumentParser(); p.add_argument("out"); p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--only", nargs="*"); p.add_argument("--device", default="cpu")
    p.add_argument("--rule", help="rule baseline args.json: adds a rule row to every table")
    a = p.parse_args(); self_check()
    import torch
    from rule_baseline import classify_window
    from train_cls import load, run_eval
    th = json.load(open(ROOT / a.rule)) if a.rule else None
    models = {s.split("=", 1)[0]: [load(ROOT / f) for f in s.split("=", 1)[1].split(",")] for s in a.models}
    md = ["# All candidates on the same windows (YOLO26 unless noted). Mean over runs.", "",
          "Cell: falls caught / normal clips alarmed (clips) · window macro-F1, fall recall, false-alarm rate."]
    for name, make in conditions(a.only).items():
        X, y, clip, feat = make(); Xt, yt = torch.from_numpy(X), torch.from_numpy(y.astype(np.int64))
        probs = {m: [np.asarray(run_eval(net.to(a.device), Xt, yt, a.device)[1])[:, 1] for net in nets] for m, nets in models.items()}
        md += ["", f"## {name}: {len(y)} windows, {len(set(clip))} clips", "", "| model | threshold | falls caught | normal alarmed | macro-F1 | recall | false alarm |", "|" + "---|" * 7]
        for m, ps in probs.items():
            for t in THRESHOLDS:
                r = np.array([score(y, q, clip, t) for q in ps], float).mean(0)
                md.append(f"| {m} ({len(ps)}) | {t} | {r[0]:.1f}/{r[1]:.0f} | {r[2]:.1f}/{r[3]:.0f} ({r[2] / max(r[3], 1):.1%}) | "
                          f"{r[4]:.3f} | {r[5]:.3f} | {r[6]:.3f} |")
        if th:
            r = score(y, classify_window(feat, th["t_tilt"], th["t_drop"], th["both"])[:, 1], clip, 0.5)
            md.append(f"| rule | - | {r[0]}/{r[1]} | {r[2]}/{r[3]} ({r[2] / max(r[3], 1):.1%}) | {r[4]:.3f} | {r[5]:.3f} | {r[6]:.3f} |")
        Path(a.out).parent.mkdir(parents=True, exist_ok=True); Path(a.out).write_text("\n".join(md) + "\n"); print("done", name, flush=True)
    print("\n".join(md))


if __name__ == "__main__":
    main()
