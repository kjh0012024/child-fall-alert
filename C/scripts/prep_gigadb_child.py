"""Real child skeletons (GigaDB 10.5524/102382, CC0, OpenPose BODY_25, 30 fps) -> team-format COCO17 clips.

  python scripts/prep_gigadb_child.py OUT A_filtered.zip B_filtered.zip C_filtered.zip

All clips are everyday motor tasks of Korean children aged 20-71 months (no falls): label "normal", split "test".
Use them to count false alarms. Only files with exactly ONE skeleton in every frame are kept, because nothing says
which of several people is the child; files shorter than 3 s are dropped (shorter than one classifier window).
"""
import argparse, collections, csv, json, re, zipfile
from pathlib import Path
import numpy as np

# COCO17 index -> BODY_25 index
BODY25 = [0, 16, 15, 18, 17, 5, 2, 6, 3, 7, 4, 12, 9, 13, 10, 14, 11]
FPS, MIN_FRAMES = 30.0, 91


def to_coco(pose, score):
    """pose: 50 floats, score: 25 floats -> (17,3) pixel x,y,conf; OpenPose writes missing joints as (0,0)."""
    k = np.c_[np.array(pose, np.float32).reshape(25, 2), np.array(score, np.float32)][BODY25]
    k[(k[:, :2] == 0).all(1)] = 0
    return k


def self_check():
    pose = np.arange(1, 26).repeat(2).astype(float); pose[12:14] = 0          # joint 6 (left elbow) missing
    k = to_coco(pose, np.ones(25))
    assert k[5, 0] == 6 and k[6, 0] == 3 and k[11, 0] == 13 and k[12, 0] == 10        # shoulders, hips: left, right
    assert (k[7] == 0).all() and k[0, 2] == 1


def main():
    p = argparse.ArgumentParser(); p.add_argument("out"); p.add_argument("zips", nargs="+")
    a = p.parse_args(); self_check()
    out = Path(a.out); (out / "poses").mkdir(parents=True, exist_ok=True)
    rows, why = [], collections.Counter()
    for path in a.zips:
        with zipfile.ZipFile(path) as z:
            for name in z.namelist():
                m = re.fullmatch(r"(?:.*/)?(([ABC])\d+)_(\w+)\.json", name)
                if not m: why["not a clip json"] += not name.endswith("/"); continue
                d = json.loads(z.read(name))["data"]
                if len(d) < MIN_FRAMES: why["shorter than 3 s"] += 1; continue
                if any(len(f["skeleton"]) != 1 for f in d): why["not exactly one person"] += 1; continue
                idx = [f["frame_index"] for f in d]
                if idx != list(range(idx[0], idx[0] + len(idx))): why["missing frames"] += 1; continue
                kp = np.stack([to_coco(f["skeleton"][0]["pose"], f["skeleton"][0]["score"]) for f in d])
                clip = f"kdst_{m[1]}_{m[3]}"
                np.savez_compressed(out / "poses" / f"{clip}.npz", keypoints=kp, fps=np.float32(FPS), img_shape=np.array([1080, 1920], np.int32))
                rows.append([clip, "normal", f"kdst_{m[1]}", "gigadb_openpose_real", "test", "child", m[2]])
    assert rows and len({r[0] for r in rows}) == len(rows), "no clips, or clip names collide"
    with open(out / "labels.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["clip_id", "label", "subject", "source", "split", "age", "age_group"]); w.writerows(rows)
    print(f"{len(rows)} clips, {len({r[2] for r in rows})} children -> {out}; by group {dict(collections.Counter(r[6] for r in rows))}; left out {dict(why)}")


if __name__ == "__main__":
    main()
