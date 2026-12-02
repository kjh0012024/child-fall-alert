"""train_mix_ha = train_mix_vocc + Member B's high-angle train copies (broken geometry left out) -> ha_bundle.zip.

  python scripts/pack_ha.py
"""
import csv, re, shutil, zipfile
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BASE, HA, OUT = ROOT / "train_mix_vocc", ROOT / "highangle_train", ROOT / "train_mix_ha"
read = lambda f: list(csv.DictReader(open(f, encoding="utf-8-sig")))


def broken(kp, angle):
    """True if the conversion magnified any seen joint more than 2x or put it behind the camera (D = 3 body heights)."""
    seen = kp[..., 2] > 0
    torso = np.linalg.norm(kp[:, [5, 6], :2].mean(1) - kp[:, [11, 12], :2].mean(1), axis=1)[(kp[:, [5, 6, 11, 12], 2] > 0).all(1)]
    if not len(torso) or not seen.any(): return False
    low = np.where(seen, kp[..., 1], -np.inf).max(1); floor = np.percentile(low[np.isfinite(low)], 90)
    rel = 1 - (floor - kp[..., 1]) * np.sin(np.radians(angle)) / (3 * 3.4 * np.median(torso))     # depth / D
    return bool((rel[seen] < 0.5).any())


def main():
    k = np.zeros((4, 17, 3), np.float32); k[:, :, 2] = 1; k[:, [5, 6], 1] = 100; k[:, 11:, 1] = 200
    assert not broken(k, 60); k[0, 0, 1] = -2000; assert broken(k, 60)
    base, add = read(BASE / "labels.csv"), read(HA / "labels.csv")
    skip = {r["clip_id"] for r in add
            if broken(np.load(BASE / "poses" / f"{re.fullmatch(r'(.+)_ha[0-9]+', r['clip_id'])[1]}.npz")["keypoints"].astype(float), int(r["angle"]))}
    add = [r for r in add if r["clip_id"] not in skip]
    assert all(r["split"] == "train" for r in add) and not {r["clip_id"] for r in add} & {r["clip_id"] for r in base}
    (OUT / "poses").mkdir(parents=True)
    for folder, rows in ((BASE, base), (HA, add)):
        for r in rows: shutil.copy(folder / "poses" / f"{r['clip_id']}.npz", OUT / "poses")
    with open(OUT / "labels.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[*base[0], "angle"]); w.writeheader(); w.writerows(base + add)
    ids = {r["clip_id"] for r in add}
    times = read(BASE / "fall_times_child.csv") + [r for r in read(HA / "fall_times.csv") if r["clip_id"] in ids]
    with open(OUT / "fall_times_child.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(times[0])); w.writeheader(); w.writerows(times)
    with zipfile.ZipFile(ROOT / "ha_bundle.zip", "x", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(OUT.rglob("*")):
            if f.is_file(): z.write(f, f.relative_to(ROOT).as_posix())
        for n in ("run_lstc_gpu.py", "train_cls.py", "skel.py"): z.write(ROOT / "scripts" / n, f"scripts/{n}")
    print(f"added {len(add)} high-angle clips, left out {len(skip)}; train_mix_ha {len(base) + len(add)} clips")


if __name__ == "__main__":
    main()
