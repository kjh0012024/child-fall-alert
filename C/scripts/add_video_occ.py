"""train_mix_child + the video-occluded copies of its child TRAIN clips (val and test unchanged).

  python scripts/add_video_occ.py train_mix_child ofsyn_child_vocc ofsyn_child_yolo26s train_mix_vocc

A copy is used only if the skeleton still follows the same child in at least half of the frames (compared with the
un-occluded extraction), so that a "fall" label is not attached to a bystander or an empty clip.
"""
import csv, shutil, sys
from pathlib import Path
import numpy as np


def same_person(clean, occ):
    """Fraction of frames where the joints both see are close (median distance < 15 % of the clean person size)."""
    ok = 0
    for a, b in zip(clean, occ):
        va = a[:, 2] > 0.5; v = va & (b[:, 2] > 0.5)
        if va.sum() < 2 or v.sum() < 2: continue
        size = np.linalg.norm(np.ptp(a[va, :2], axis=0)) + 1e-6
        ok += np.median(np.linalg.norm(a[v, :2] - b[v, :2], axis=1)) < 0.15 * size
    return ok / len(clean)


def main(base, occ, clean, out):
    k = np.ones((4, 17, 3)); k[:, :, 0] = np.arange(17) * 10; far = k.copy(); far[:2, :, :2] += 500
    assert same_person(k, k) == 1 and same_person(k, far) == 0.5
    base, occ, clean, out = map(Path, (base, occ, clean, out))
    (out / "poses").mkdir(parents=True)
    read = lambda f: list(csv.DictReader(open(f, encoding="utf-8-sig")))
    rows = read(base / "labels.csv"); falls = {r["clip_id"]: r for r in read(base / "fall_times_child.csv")}
    add, new_falls, dropped = [], [], 0
    for r in rows:
        shutil.copy(base / "poses" / f"{r['clip_id']}.npz", out / "poses" / f"{r['clip_id']}.npz")
        if r.get("age") != "child" or r["split"] != "train": continue
        c = r["clip_id"]; new = c + "_vocc"
        if same_person(np.load(clean / "poses" / f"{c}.npz")["keypoints"], np.load(occ / "poses" / f"{c}.npz")["keypoints"]) < 0.5:
            dropped += 1; continue
        shutil.copy(occ / "poses" / f"{c}.npz", out / "poses" / f"{new}.npz")
        add.append({**r, "clip_id": new, "source": r["source"] + "_vocc"})
        if c in falls: new_falls.append({**falls[c], "clip_id": new})
    for name, data in (("labels.csv", rows + add), ("fall_times_child.csv", list(falls.values()) + new_falls)):
        with open(out / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
    print(f"{out}: {len(rows)} clips + {len(add)} occluded copies ({len(new_falls)} falls); {dropped} copies left out")


if __name__ == "__main__":
    main(*sys.argv[1:5])
