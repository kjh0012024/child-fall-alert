"""Cheap ways to lower false alarms, on the three VALIDATION sets only, from cached probabilities (no retraining).

  python scripts/fa_options.py runs_final/final_lstc_cache lstc_mix_occ runs_final/fa_options.md

Options: one model (mean of the 3 seeds' results) or the 3-seed ensemble; alarm threshold; alarm only after k
consecutive windows (0.5 s apart; a clip with fewer windows needs all of them).
Rule fixed before looking: lowest mean false-alarm rate among options that lose at most 2 points of mean fall
detection against the baseline (one model, threshold 0.8, k = 1).
"""
import collections, csv, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from eval_all import score
from skel import BINARY, load_windows, read_falls


def confirm(p, clip, k):
    """Probability that must exceed the threshold to alarm: the minimum over the last k windows of the same clip."""
    out = np.zeros_like(p); idx = collections.defaultdict(list)
    for i, c in enumerate(clip): idx[c].append(i)          # windows of a clip are stored in time order
    for v in idx.values():
        n = min(k, len(v))
        for j in range(n - 1, len(v)): out[v[j]] = p[v[j - n + 1:j + 1]].min()
    return out


def main(cache, group, out):
    p = np.array([.9, .1, .9, .9, .7]); c = ["a", "a", "a", "a", "b"]
    assert confirm(p, c, 2).tolist() == [0, .1, .1, .9, .7] and (confirm(p, c, 1) == p).all()
    child = ROOT / "ofsyn_child_yolo26s"
    falls = read_falls([ROOT / "data/fall_times_a09.csv", *sorted((ROOT / "data/A_02/evidence").glob("*phase_QC.csv")), child / "fall_times.csv"])
    load = lambda d: load_windows(ROOT / d, "val", 3.0, 0.5, 64, falls, classes=BINARY)[1:]
    ya, ra = load("upfall_A09_yolo26"); ym, rm = load("train_mix_child"); m = [r["age"] == "child" for r in rm]
    sets = {"val": (np.r_[ya, ym[m]], ra + [r for r, k in zip(rm, m) if k]),
            "val_child_legs_hidden": load("ofsyn_child_occ_lower_val"), "val_child_strip_hidden": load("ofsyn_child_occ_pillar_val")}
    probs = {}
    for name, (y, rows) in sets.items():
        d = np.load(ROOT / cache / f"{name}.npz")
        probs[name] = [d[k] for k in sorted(d.files) if k.split("/")[-2].rsplit("_s", 1)[0] == group]
        assert len(probs[name]) == 3 and len(probs[name][0]) == len(y), name

    table = {}
    for ens in (False, True):
        for thr in (0.5, 0.8, 0.9, 0.95):
            for k in (1, 2, 3):
                row = []
                for name, (y, rows) in sets.items():
                    clip = [r["src_clip"] for r in rows]
                    ps = [np.mean(probs[name], 0)] if ens else probs[name]
                    r = np.array([score(y.astype(bool), confirm(q, clip, k), clip, thr) for q in ps], float).mean(0)
                    row.append((r[0], r[1], r[2], r[3]))
                table[ens, thr, k] = row
    det = lambda v: float(np.mean([a / b for a, b, _, _ in v])); fa = lambda v: float(np.mean([c / d for _, _, c, d in v]))
    base = table[False, 0.8, 1]
    best = min((o for o in table if det(table[o]) >= det(base) - 0.02), key=lambda o: (fa(table[o]), -det(table[o])))
    cell = lambda x: f"{x[2] / x[3]:.1%} ({x[0]:.1f}/{x[1]:.0f})"
    md = [f"# False-alarm options for {group} (validation only)", "", __doc__.split("Options:")[1].strip(), "",
          "Cell: normal clips alarmed (falls caught).", "", "| models | threshold | k | clean | legs hidden | strip hidden | mean alarm | mean detection |", "|" + "---|" * 8]
    for o, v in table.items():
        mark = "**" if o == best else ""
        md.append(f"| {mark}{'ensemble' if o[0] else 'one'}{mark} | {o[1]} | {o[2]} | " + " | ".join(map(cell, v)) + f" | {fa(v):.1%} | {det(v):.1%} |")
    md += ["", f"Chosen by the rule: {'ensemble' if best[0] else 'one model'}, threshold {best[1]}, k={best[2]}"]

    # which activities do the baseline's false alarms come from (clean val, share of normal WINDOWS alarmed)
    y, rows = sets["val"]
    spans = collections.defaultdict(list)
    for r in csv.DictReader(open(ROOT / "data/omnifall_child_tables/intervals_6590.csv", encoding="utf-8-sig")):
        spans["ofsyn_" + Path(r["archive_member"]).stem].append((r["source_action"], float(r["start_s"]), float(r["end_s"])))
    up = {"6": "walking", "7": "standing", "8": "sitting", "9": "picking up", "10": "jumping", "11": "laying"}
    hit = np.mean([q > 0.8 for q in probs["val"]], 0)
    act = collections.defaultdict(list)
    for r, truth, h in zip(rows, y, hit):
        if truth: continue
        if r["age"] == "child":
            s = spans[r["src_clip"]]
            assert s, r["src_clip"]
            a = max(s, key=lambda x: min(x[2], r["t0"] + 3) - max(x[1], r["t0"]))[0]
            act["child", a].append((h, r["src_clip"]))
        else:
            act["adult", up.get(r.get("activity"), "fall clip, before the fall")].append((h, r["src_clip"]))
    total = sum(h for v in act.values() for h, _ in v)
    md += ["", "## Where the baseline's false alarms come from (clean val, normal windows, mean of 3 runs)", "",
           "| who | activity (main one in the window) | windows | clips | alarmed windows | share of all false alarms |", "|" + "---|" * 6]
    for (who, a), v in sorted(act.items(), key=lambda kv: -sum(h for h, _ in kv[1])):
        s = sum(h for h, _ in v)
        md.append(f"| {who} | {a} | {len(v)} | {len({c for _, c in v})} | {s / len(v):.1%} | {s / max(total, 1e-9):.0%} |")
    Path(ROOT / out).write_text("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__":
    main(*sys.argv[1:4])
