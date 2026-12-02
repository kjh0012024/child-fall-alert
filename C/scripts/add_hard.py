"""train_mix_vocc + every UNUSED synthetic child normal TRAIN clip showing an action that caused validation false
alarms (crawl, lie_down, lying, other). Val and test unchanged. Also writes the small bundle for the GPU machine.

  python scripts/add_hard.py train_mix_vocc ofsyn_child_yolo26s data/omnifall_child_tables/intervals_6590.csv train_mix_hard hard_bundle.zip
"""
import csv, shutil, sys, zipfile
from pathlib import Path

ACTIONS = {"crawl", "lie_down", "lying", "other"}


def choose(rows, used, actions, found):
    """Train + normal + not already used + shows a wanted action + person found in at least half of the frames."""
    return [r for r in rows if r["split"] == "train" and r["label"] == "normal" and r["clip_id"] not in used
            and actions.get(r["clip_id"], set()) & ACTIONS and found[r["clip_id"]] >= 0.5]


def main(base, child, intervals, out, bundle):
    row = lambda c, s="train", l="normal": {"clip_id": c, "split": s, "label": l}
    toy = [row("ok"), row("used"), row("val", "val"), row("fall", l="dangerous_fall"), row("walk"), row("lost")]
    acts = {r["clip_id"]: {"crawl"} for r in toy} | {"walk": {"walk"}}
    assert [r["clip_id"] for r in choose(toy, {"used"}, acts, {r["clip_id"]: 0.2 if r["clip_id"] == "lost" else 1 for r in toy})] == ["ok"]
    base, child, out = Path(base), Path(child), Path(out)
    read = lambda f: list(csv.DictReader(open(f, encoding="utf-8-sig")))
    actions = {}
    for r in read(intervals): actions.setdefault(f"ofsyn_{Path(r['archive_member']).stem}", set()).add(r["source_action"])
    rows = read(base / "labels.csv")
    new = choose(read(child / "labels.csv"), {r["clip_id"] for r in rows}, actions, {r["clip_id"]: float(r["found"]) for r in read(child / "qc.csv")})
    (out / "poses").mkdir(parents=True)                                   # refuses to mix with an earlier build
    for src, part in ((base, rows), (child, new)):
        for r in part: shutil.copy(src / "poses" / f"{r['clip_id']}.npz", out / "poses" / f"{r['clip_id']}.npz")
    assert len(list((out / "poses").glob("*.npz"))) == len(rows) + len(new), "clip names collide"
    with open(out / "labels.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), extrasaction="raise"); w.writeheader(); w.writerows(rows + new)
    shutil.copy(base / "fall_times_child.csv", out / "fall_times_child.csv")   # only normal clips were added
    root = out.resolve().parent
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as z:
        for f in [root / "scripts/run_lstc_gpu.py", *sorted(f for f in out.resolve().rglob("*") if f.is_file())]:
            z.write(f, "cv_gpu/" + f.relative_to(root).as_posix())
    print(f"{out}: {len(rows)} clips + {len(new)} hard normal clips = {len(rows) + len(new)}; {bundle} {Path(bundle).stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main(*sys.argv[1:6])
