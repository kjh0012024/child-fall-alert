"""Check Member B's high-angle copies against the originals they were made from. Reads data only.

  python -I scripts/check_highangle.py ORIGINAL_DIR HA_TRAIN HA_VAL
"""
import collections, csv, re, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
read = lambda f: list(csv.DictReader(open(f, encoding="utf-8-sig")))


def main(orig, train, val):
    from skel import to_input
    orig = Path(orig); olab = {r["clip_id"]: r for r in read(orig / "labels.csv")}
    ofall = collections.defaultdict(list)
    for f in (orig / "fall_times_child.csv", ROOT / "data/fall_times_a09.csv"):
        for r in read(f): ofall[r["clip_id"]].append((float(r["fall_from_s"]), float(r["fall_to_s"])))
    for folder, split in ((Path(train), "train"), (Path(val), "val")):
        rows = read(folder / "labels.csv"); bad = collections.Counter(); angles = collections.Counter()
        files = {p.stem for p in (folder / "poses").glob("*.npz")}
        assert files == {r["clip_id"] for r in rows} and len(files) == len(rows), "labels.csv and poses/ differ"
        falls = collections.defaultdict(list)
        for r in read(folder / "fall_times.csv"): falls[r["clip_id"]].append((float(r["fall_from_s"]), float(r["fall_to_s"])))
        src = collections.Counter(); ks = []; stats = collections.defaultdict(list)
        for r in rows:
            m = re.fullmatch(r"(.+)_ha(\d+)", r["clip_id"]); o = olab[m[1]]; angle = int(m[2]); angles[angle, o["age"], o["label"] != "normal"] += 1; src[m[1]] += 1
            if o["split"] != split or r["split"] != split: bad["wrong split"] += 1
            if m[1].endswith("_vocc"): bad["made from an occluded copy"] += 1
            if any(r[k] != o[k] for k in o if k not in ("clip_id", "source")) or r["source"] != o["source"] + "_ha" or int(r["angle"]) != angle: bad["label fields changed"] += 1
            if sorted(falls.get(r["clip_id"], [])) != sorted((round(a, 3), round(b, 3)) for a, b in ofall.get(m[1], [])):
                if not np.allclose(sorted(falls.get(r["clip_id"], [(-1, -1)])), sorted(ofall.get(m[1], [(-1, -1)])), atol=2e-3): bad["fall times changed"] += 1
            a, b = np.load(orig / "poses" / f"{m[1]}.npz"), np.load(folder / "poses" / f"{r['clip_id']}.npz")
            if set(a.files) != set(b.files) or any(not np.array_equal(a[k], b[k]) for k in a.files if k != "keypoints"): bad["other arrays changed"] += 1
            x, y = a["keypoints"].astype(float), b["keypoints"].astype(float)
            if x.shape != y.shape: bad["shape"] += 1; continue
            seen = x[..., 2] > 0
            if not np.allclose(x[..., 2], y[..., 2], atol=1e-4): bad["confidence changed"] += 1
            if not np.isfinite(y).all(): bad["not finite"] += 1; continue
            if np.abs(y[~seen][:, :2]).sum() > 0: bad["unseen joint moved from 0"] += 1
            if not seen.any(): continue
            # rebuild the formula in METHOD.md; k is not written there, so solve for it from the data
            th = np.radians(angle)
            torso = np.linalg.norm(x[:, [5, 6], :2].mean(1) - x[:, [11, 12], :2].mean(1), axis=1)[(x[:, [5, 6, 11, 12], 2] > 0).all(1)]
            if not len(torso): continue
            H = 3.4 * np.median(torso)
            low = np.where(seen, x[..., 1], -np.inf).max(1); floor = np.percentile(low[np.isfinite(low)], 90)
            h = floor - x[..., 1]
            use = seen & (np.abs(h) > 0.3 * H)
            ratio = (floor - y[..., 1])[use] / (h[use] * np.cos(th))          # = D / (D - h sin)
            use2 = np.abs(ratio - 1) > 0.02
            if use2.any():
                D = ratio[use2] * h[use][use2] * np.sin(th) / (ratio[use2] - 1); ks.append(np.median(D) / H)
                D = np.median(D)
                hips = x[:, [11, 12], 0][(x[:, [11, 12], 2] > 0)]; xc = np.median(hips) if len(hips) else 0
                yy = floor - h * np.cos(th) * D / (D - h * np.sin(th)); xx = xc + (x[..., 0] - xc) * D / (D - h * np.sin(th))
                err = np.hypot(xx - y[..., 0], yy - y[..., 1])[seen]; stats["formula error px (99th pct)"].append(np.percentile(err, 99))
            h_img = a["img_shape"][0]; w_img = a["img_shape"][1]
            out = (y[..., 0] < -0.5 * w_img) | (y[..., 0] > 1.5 * w_img) | (y[..., 1] < -0.5 * h_img) | (y[..., 1] > 1.5 * h_img)
            stats["far outside the image (share of seen joints)"].append(out[seen].mean())
            stats["largest move / body height"].append(np.hypot(*(y - x)[..., :2][seen].T).max() / H)
            stats["largest |classifier input|"].append(float(np.abs(to_input(y.astype(np.float32), T=64)[..., :2]).max()))
        print(f"== {split}: {len(rows)} clips from {len(src)} originals (copies per original: {sorted(set(src.values()))})")
        want = {i for i, o in olab.items() if o["split"] == split and not i.endswith("_vocc")}
        print("   originals missing:", len(want - set(src)), "| unexpected:", len(set(src) - want))
        print("   problems:", dict(bad) or "none")
        print("   angle x age x fall:", {k: angles[k] for k in sorted(angles)})
        if ks: print(f"   k recovered (D = k x body height): median {np.median(ks):.3f}, 5-95% {np.percentile(ks, 5):.3f}-{np.percentile(ks, 95):.3f}")
        for n, v in stats.items(): print(f"   {n}: median {np.median(v):.4g}, 99th {np.percentile(v, 99):.4g}, max {np.max(v):.4g}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
