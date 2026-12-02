"""How well does the live 5-second judgement place the 5 s boundary? EDF / OCCU videos with timed labels.

  python scripts/judge_timing_eval.py POSE_DIR LABEL_DIR OUT_DIR

Truth per fall: down time from the end of the "fall" segment to the end of the following "fallen"/"lying" segments
(0 when the person gets up at once); >= 5 s is 낙상, less is 경미한 낙상. The deployed detector is fed frame by frame
(judge.LiveJudge + judge.LyingWatch). An event belongs to a fall when its detection time lies between 1 s before
the fall starts and 3 s after the down time ends.
Fixed before looking at results: OCCU jiayan, wangde, yangyi are for TUNING; zhangbo, zhouhui and all EDF are CHECK.
"""
import csv, hashlib, sys
from collections import Counter
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from judge import DEPLOY, LiveJudge, LyingWatch, make_detector
from omnifall_down_times import down_spells

TUNE = ("OCCU_jiayan", "OCCU_wangde", "OCCU_yangyi")


def falls_of(segments):
    """[(label, start, end)] -> [(fall start, down onset, down seconds)]; falls the labels cannot decide are left out."""
    spells = {onset: (end, nxt) for onset, end, nxt in down_spells(segments)}
    out = []
    for label, start, end in sorted(segments, key=lambda x: x[1]):
        if label != 1: continue
        down_end, nxt = spells.get(end, (end, "rose"))
        if nxt == "ends down" and down_end - end < 5: continue
        out.append((start, end, down_end - end))
    return out


def verdict(events):
    found = {e["label"] for e in events}
    return next((c for c in ("dangerous_fall", "check", "light_fall") if c in found), "missed")


def main(poses, labels, out):
    assert falls_of([(1, 0, 1), (2, 1, 7), (7, 7, 8), (1, 9, 10), (7, 10, 11)]) == [(0, 1, 6), (9, 10, 0)]
    assert falls_of([(1, 0, 1), (2, 1, 3)]) == [] and verdict([]) == "missed"
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    memo_file = out / "detector_memo.npz"
    memo = dict(np.load(memo_file)) if memo_file.exists() else {}
    win, base = make_detector([ROOT / w for w in DEPLOY["weights"]], or_rule=ROOT / DEPLOY["or_rule"])

    def detector(window, sec):
        key = hashlib.md5(window.tobytes()).hexdigest()
        if key not in memo: memo[key] = np.float32(base(window, sec))
        return float(memo[key])

    segments = {}
    for ds in ("edf", "occu"):
        for r in csv.DictReader(open(Path(labels) / f"{ds}.csv", encoding="utf-8-sig")):
            segments.setdefault(f"{ds.upper()}_{r['path'].rsplit('/', 1)[-1]}", []).append((int(r["label"]), float(r["start"]), float(r["end"])))
    rows, extra = [], Counter()
    for f in sorted(Path(poses).glob("*.npz")):
        name = f.stem; d = np.load(f); kp, t = d["keypoints"], d["time_s"]
        judge_, watch, events, alarms = LiveJudge(detector, win, thr=DEPLOY["thr"]), LyingWatch(), [], []
        for ti, k in zip(t, kp):
            events += judge_.add(ti, k); judge_.suspects.clear()
            a = watch.add(ti, k)
            if a: alarms.append(a)
        events += judge_.close()
        used = set()
        for start, onset, down in falls_of(segments[name]):
            mine = [e for e in events if start - 1 <= e["detected_s"] <= onset + down + 3]
            used |= {id(e) for e in mine}
            lie = next((e for e in mine if e["lying_s"] is not None), None)
            rows.append(dict(video=name, group="tune" if name.startswith(TUNE) else "check", dataset=name.split("_")[0], fall_s=round(start, 2),
                             onset_s=round(onset, 2), down_s=round(down, 2), truth="dangerous_fall" if down >= 5 else "light_fall", predicted=verdict(mine),
                             lying_err=None if lie is None else round(lie["lying_s"] - onset, 2),
                             rise_err=None if lie is None or lie["rise_s"] is None else round(lie["rise_s"] - (onset + down), 2),
                             lying_alarm=any(start <= x["detected_s"] <= onset + down + 3 for x in alarms)))
        extra[name.split("_")[0], "events outside any fall"] += sum(id(e) not in used for e in events)
        extra[name.split("_")[0], "minutes"] += float(t[-1]) / 60
        np.savez(memo_file, **memo); print("done", name, flush=True)
    with open(out / "falls.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    md = ["# Live 5-second judgement against timed labels (EDF, OCCU)", "", __doc__.split("Truth per fall:")[1].strip()]
    for group, ds in (("tune", "OCCU"), ("check", "OCCU"), ("check", "EDF")):
        r = [x for x in rows if x["group"] == group and x["dataset"] == ds]
        md += ["", f"## {ds}, {group}: {len(r)} falls", "", "| truth | falls | judged 낙상 | judged 경미 | check | missed | 5 s lying alarm |", "|" + "---|" * 7]
        for truth in ("dangerous_fall", "light_fall"):
            v = [x for x in r if x["truth"] == truth]; c = Counter(x["predicted"] for x in v)
            md.append(f"| {truth} | {len(v)} | {c['dangerous_fall']} | {c['light_fall']} | {c['check']} | {c['missed']} | {sum(x['lying_alarm'] for x in v)} |")
        for key, text in (("lying_err", "lying onset: judge - truth"), ("rise_err", "rise: judge - truth")):
            e = np.array([x[key] for x in r if x[key] is not None], float)
            if len(e): md.append(f"\n{text} (s): n={len(e)}, median {np.median(e):+.2f}, quartiles {np.percentile(e, 25):+.2f} / {np.percentile(e, 75):+.2f}, mean absolute {np.abs(e).mean():.2f}")
    md += ["", "| dataset | judged events outside any labelled fall | minutes of video |", "|---|---|---|"]
    md += [f"| {ds} | {extra[ds, 'events outside any fall']} | {extra[ds, 'minutes']:.0f} |" for ds in ("OCCU", "EDF")]
    (out / "timing.md").write_text("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__":
    main(*sys.argv[1:4])
