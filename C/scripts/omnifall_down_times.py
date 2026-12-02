"""From the OmniFall segment labels: how long each person stays down after a fall, and whether they get up.

  python -I scripts/omnifall_down_times.py LABEL_DIR OUT.csv

Down time = from the end of a "fall" segment to the end of the "fallen"/"lying" segments that directly follow it
(the team's 5 s run from the moment the person is down). "rises" = another action follows; "ends down" = the
annotation stops while still down. Rows: dataset, path, cam, onset, down_end, seconds, next.
"""
import csv, sys
from collections import defaultdict
from pathlib import Path

NAMES = "walk fall fallen sit_down sitting lie_down lying stand_up standing other kneel_down kneeling squat_down squatting crawl jump".split()
DOWN, FALL = {2, 6}, 1


def down_spells(segments, gap=0.5):
    """segments [(label id, start, end)] of ONE video -> [(onset, down_end, next label name or "ends down")]"""
    s = sorted(segments, key=lambda x: (x[1], x[2])); out = []
    for i, (label, _, end) in enumerate(s):
        if label != FALL: continue
        j, last = i + 1, end
        while j < len(s) and s[j][0] in DOWN and s[j][1] - last <= gap: last = s[j][2]; j += 1
        if j == i + 1: continue                                   # got up (or something else) straight away
        nxt = NAMES[s[j][0]] if j < len(s) and s[j][1] - last <= gap else "ends down" if j == len(s) else "gap"
        out.append((end, last, nxt))
    return out


def main(folder, out):
    toy = [(8, 0, 1), (1, 1, 2), (2, 2, 4), (6, 4, 8), (7, 8, 9)]
    assert down_spells(toy) == [(2, 8, "stand_up")] and down_spells(toy[:4]) == [(2, 8, "ends down")] and down_spells([(1, 0, 1), (7, 1, 2)]) == []
    names = {int(r["id"]): r["label"] for r in csv.DictReader(open(Path(folder) / "label2id.csv"))}
    assert [names[i] for i in range(len(NAMES))] == NAMES
    videos = defaultdict(list)
    for f in sorted(Path(folder).glob("*.csv")):
        if f.name == "label2id.csv": continue
        for r in csv.DictReader(open(f, encoding="utf-8-sig")):
            videos[f.stem, r["path"], r["cam"]].append((int(r["label"]), float(r["start"]), float(r["end"])))
    rows, falls = [], defaultdict(int)
    for (ds, path, cam), seg in videos.items():
        falls[ds] += any(x[0] == FALL for x in seg)
        for onset, end, nxt in down_spells(seg):
            rows.append({"dataset": ds, "path": path, "cam": cam, "onset": round(onset, 3), "down_end": round(end, 3), "seconds": round(end - onset, 3), "next": nxt})
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    rose = lambda r: r["next"] not in ("ends down", "gap")
    print("| dataset | videos with a fall | down >= 5 s | of those, rises after | rises after 3-5 s (light) | rises after 5-7 s (낙상) |\n|" + "---|" * 6)
    for ds in sorted(falls):
        v = [r for r in rows if r["dataset"] == ds]
        long = [r for r in v if r["seconds"] >= 5]
        print(f"| {ds} | {falls[ds]} | {len(long)} | {sum(map(rose, long))} | {sum(rose(r) and 3 <= r['seconds'] < 5 for r in v)} | {sum(rose(r) and 5 <= r['seconds'] <= 7 for r in v)} |")


if __name__ == "__main__":
    main(*sys.argv[1:3])
