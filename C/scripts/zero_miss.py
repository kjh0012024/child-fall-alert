"""Can any setting miss ZERO validation falls, what does it cost, and does it carry over to falls it was not set on?

  python scripts/zero_miss.py runs_final/final_lstc_cache runs_final/zero_miss.md

For each model (single runs and 3-run ensembles, optionally OR-ed with the rule): the highest threshold that still
catches every fall clip of all three val sets, and the false alarms there. Carry-over check: set that threshold on a
random half of the fall videos (the same video in all three sets goes to the same half), count misses on the other half.
"""
import collections, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from eval_all import score, windows, join
from rule_baseline import classify_window
from skel import read_falls


def fall_peaks(y, p, clip):
    """{fall clip: highest probability among its fall windows}: the clip is caught iff this exceeds the threshold."""
    peak = {}
    for t, q, c in zip(y, p, clip):
        if t: peak[c] = max(peak.get(c, 0.0), float(q))
    return peak


def main(cache, out):
    assert fall_peaks([1, 0, 1], [.2, .9, .4], ["a", "a", "a"]) == {"a": .4}
    falls = read_falls([ROOT / "data/fall_times_a09.csv", *sorted((ROOT / "data/A_02/evidence").glob("*phase_QC.csv")),
                        ROOT / "ofsyn_child_yolo26s/fall_times.csv"])
    child = {r.split(",")[0] for r in open(ROOT / "train_mix_child/labels.csv", encoding="utf-8-sig") if ",child," in r}
    sets = {"val": join([windows(ROOT / "upfall_A09_yolo26", "val", falls), windows(ROOT / "train_mix_child", "val", falls, keep=child)]),
            "val_child_legs_hidden": windows(ROOT / "ofsyn_child_occ_lower_val", "val", falls),
            "val_child_strip_hidden": windows(ROOT / "ofsyn_child_occ_pillar_val", "val", falls)}
    th = json.load(open(ROOT / "runs_yolo26/rule/args.json"))
    rule = {n: classify_window(f, th["t_tilt"], th["t_drop"], th["both"])[:, 1] > 0.5 for n, (_, _, _, f) in sets.items()}
    P = {}
    for n in sets:
        d = np.load(ROOT / cache / f"{n}.npz")
        for k in d.files:
            P.setdefault(k.split("/")[-2], {})[n] = d[k]
    for g in sorted({r.rsplit("_s", 1)[0] for r in P}):
        runs = [r for r in P if r.rsplit("_s", 1)[0] == g]
        if len(runs) == 3: P[g + " ensemble"] = {n: np.mean([P[r][n] for r in runs], 0) for n in sets}
    res = []
    for name, p in list(P.items()):
        for use_rule in (False, True):
            q = {n: np.where(rule[n], 1.0, p[n]) if use_rule else p[n] for n in sets}
            peaks = {n: fall_peaks(sets[n][1], q[n], sets[n][2]) for n in sets}
            t = min(min(v.values()) for v in peaks.values()) * (1 - 1e-6)
            r = [score(sets[n][1], q[n], sets[n][2], t) for n in sets]
            assert all(x[0] == x[1] for x in r)
            res.append((float(np.mean([x[2] / x[3] for x in r])), name + (" + rule" if use_rule else ""), t, r, peaks, q))
    res.sort(key=lambda x: x[0])
    md = ["# Zero missed falls on validation", "", "| model | threshold | clean | legs hidden | strip hidden | mean false alarm |", "|" + "---|" * 6]
    fa = lambda x: f"{x[2]}/{x[3]} ({x[2] / x[3]:.0%})"
    md += [f"| {n} | {t:.4f} | " + " | ".join(map(fa, r)) + f" | {m:.0%} |" for m, n, t, r, _, _ in res[:8]]
    cur = [x for x in res if x[1] == "lstc_yolo_s0"][0]
    md += [f"| current model | {cur[2]:.4f} | " + " | ".join(map(fa, cur[3])) + f" | {cur[0]:.0%} |"]

    rng = np.random.default_rng(0)
    md += ["", "## Carry-over: threshold set on half of the fall videos, tested on the other half (1000 splits)", "",
           "| model | misses on the unseen half (mean) | splits with at least one miss |", "|---|---|---|"]
    for m, n, t, r, peaks, q in res[:4]:
        videos = sorted({c for v in peaks.values() for c in v}); missed = []
        for _ in range(1000):
            half = set(rng.permutation(videos)[: len(videos) // 2])
            tt = min(x for v in peaks.values() for c, x in v.items() if c in half) * (1 - 1e-6)
            missed.append(sum(x <= tt for v in peaks.values() for c, x in v.items() if c not in half))
        total = sum(len(v) for v in peaks.values()) // 2
        md.append(f"| {n} | {np.mean(missed):.2f} of about {total} | {np.mean(np.array(missed) > 0):.0%} |")

    best = res[0]
    hardest = sorted((x, s, c) for s, v in best[4].items() for c, x in v.items())[:6]
    md += ["", f"## Hardest falls for `{best[1]}`", "", "| set | video | highest probability | joints detected in its fall windows |", "|---|---|---|---|"]
    for x, s, c in hardest:
        X, y, clip, _ = sets[s]
        m = (np.array(clip) == c) & y
        md.append(f"| {s} | {c} | {x:.4f} | {(X[m][:, 2] > 0).mean():.0%} |")
    (ROOT / out).write_text("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__":
    main(*sys.argv[1:3])
