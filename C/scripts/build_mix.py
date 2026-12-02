"""Training folder = adult UP-Fall (YOLO26, all splits) + a balanced pick of synthetic child clips (train and val).

  python scripts/build_mix.py upfall_A09_yolo26 ofsyn_child_yolo26s data/omnifall_child_tables/intervals_6590.csv train_mix_child

Child train / val: every fall clip, plus 1.5 normal clips per fall clip, 70 % of them with lying, sitting, crawling,
kneeling or squatting (the movements that look like falls). Clips where the person was found in under half of the
frames are left out. Child TEST clips are not copied: they are evaluated separately. Adult rows are unchanged.
"""
import csv, hashlib, shutil, sys
from collections import defaultdict
from pathlib import Path

HARD = {"lie_down", "lying", "sit_down", "sitting", "crawl", "kneel_down", "kneeling", "squat_down", "squatting"}
RATIO, HARD_SHARE = 1.5, 0.7


def choose(clips, hard):
    """clips [(clip_id, label)] of one split -> chosen ids (all falls + a fixed pseudo-random pick of normals)."""
    order = sorted(clips, key=lambda c: hashlib.md5(("mix:" + c[0]).encode()).hexdigest())
    falls = [c for c, l in order if l != "normal"]
    h = [c for c, l in order if l == "normal" and c in hard]; o = [c for c, l in order if l == "normal" and c not in hard]
    want = round(RATIO * len(falls)); h = h[:round(HARD_SHARE * want)]
    return falls + h + o[:want - len(h)]


def main(adult, child, intervals, out):
    toy = [(f"f{i}", "dangerous_fall") for i in range(10)] + [(f"h{i}", "normal") for i in range(30)] + [(f"o{i}", "normal") for i in range(30)]
    got = choose(toy, {c for c, _ in toy if c[0] == "h"})
    assert len(got) == 25 and sum(c[0] == "f" for c in got) == 10 and sum(c[0] == "h" for c in got) == 10 and len(set(got)) == 25
    adult, child, out = Path(adult), Path(child), Path(out)
    (out / "poses").mkdir(parents=True)                                   # refuses to mix with an earlier build
    read = lambda f: list(csv.DictReader(open(f, encoding="utf-8-sig")))
    hard = {f"ofsyn_{Path(r['archive_member']).stem}" for r in read(intervals) if r["source_action"] in HARD}
    found = {r["clip_id"]: float(r["found"]) for r in read(child / "qc.csv")}
    rows = {r["clip_id"]: r for r in read(child / "labels.csv")}
    keep = []
    for split in ("train", "val"):
        pool = [(c, r["label"]) for c, r in rows.items() if r["split"] == split and found[c] >= 0.5]
        keep += [rows[c] for c in choose(pool, hard)]
    a = read(adult / "labels.csv")
    for src, part in ((adult, a), (child, keep)):
        for r in part: shutil.copy(src / "poses" / f"{r['clip_id']}.npz", out / "poses" / f"{r['clip_id']}.npz")
    assert len(list((out / "poses").glob("*.npz"))) == len(a) + len(keep), "adult and child clip names collide"
    fields = list(dict.fromkeys(list(a[0]) + list(keep[0])))
    with open(out / "labels.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(a + keep)
    ids = {r["clip_id"] for r in keep}
    falls = [r for r in read(child / "fall_times.csv") if r["clip_id"] in ids]
    with open(out / "fall_times_child.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(falls[0])); w.writeheader(); w.writerows(falls)
    count = defaultdict(int)
    for r in a + keep: count[r.get("age") or "adult", r["split"], "normal" if r["label"] == "normal" else "fall"] += 1
    print(f"{out}: {len(a)} adult + {len(keep)} child clips"); [print(" ", k, v) for k, v in sorted(count.items())]


if __name__ == "__main__":
    main(*sys.argv[1:5])
