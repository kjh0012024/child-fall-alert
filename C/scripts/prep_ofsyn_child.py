"""OmniFall OF-Synthetic child videos (toddlers_1_4, children_5_12) -> team-format YOLO26-Pose dataset.

  python scripts/prep_ofsyn_child.py TAR LIST.csv INTERVALS.csv OUT --model yolo26s-pose.pt [--limit N]

LIST / INTERVALS are Member A's pack 05 tables (clip list with age_group; action intervals in seconds).
Videos are read one at a time from the TAR (never unpacked). Re-run to continue: finished clips are skipped.
Writes OUT/poses/<id>.npz, OUT/labels.csv, OUT/fall_times.csv, OUT/qc.csv.
Clip label: "dangerous_fall" if it has a fall interval (train with --binary), else "normal". Left out: clips with two
fall intervals (one fall time per clip is supported) and clips showing "fallen" without a fall (unclear label).
Synthetic data: CC BY-NC 4.0 videos, CC BY-NC-SA 4.0 annotations (Schneider et al., OmniFall); non-commercial only.

shortcut: the main person is the most prominent detection in the first frame with anybody, then the box that overlaps
it most; two people crossing can swap. Check qc.csv and replace with ByteTrack if swaps matter.
"""
import argparse, csv, hashlib, tarfile, tempfile, time
from collections import defaultdict
from pathlib import Path
import numpy as np


def clip_info(actions):
    """actions [(name, start, end)] of one video -> (label, fall (from, to) or None), or None to leave the clip out."""
    falls = [(s, e) for n, s, e in actions if n == "fall"]
    if len(falls) > 1 or (not falls and any(n == "fallen" for n, _, _ in actions)): return None
    return ("dangerous_fall", falls[0]) if falls else ("normal", None)


def split_of(clip):
    """Fixed 70 / 10 / 20 train / val / test split by clip name."""
    h = int(hashlib.md5(clip.encode()).hexdigest(), 16) % 10
    return "val" if h == 0 else "test" if h < 3 else "train"


def pick(boxes, conf, prev):
    """Index of the person to follow. boxes (N,4) xyxy; prev = their last box or None."""
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    if prev is None: return int((area * conf).argmax())
    wh = np.clip(np.minimum(boxes[:, 2:], prev[2:]) - np.maximum(boxes[:, :2], prev[:2]), 0, None)
    inter = wh[:, 0] * wh[:, 1]
    iou = inter / (area + (prev[2] - prev[0]) * (prev[3] - prev[1]) - inter)
    return int(iou.argmax()) if iou.max() > 0.1 else None


def self_check():
    assert clip_info([("walk", 0, 1), ("fall", 1, 2), ("fallen", 2, 5)]) == ("dangerous_fall", (1, 2))
    assert clip_info([("sitting", 0, 1), ("lie_down", 1, 2)]) == ("normal", None)
    assert clip_info([("fallen", 0, 5)]) is None and clip_info([("fall", 0, 1), ("fall", 3, 4)]) is None
    b = np.array([[0, 0, 10, 10], [20, 20, 60, 60]], float)
    assert pick(b, np.array([.9, .5]), None) == 1 and pick(b, np.ones(2), np.array([1, 1, 11, 11.])) == 0
    assert pick(b, np.ones(2), np.array([200, 200, 210, 210.])) is None
    assert {split_of(f"c{i}") for i in range(200)} == {"train", "val", "test"}
    k2 = np.zeros((80, 17, 3)); k2[:, 0] = (100, 100, 1); k2[:, 1] = (300, 500, 1)
    got = [random_occlusion(k2, f"c{i}", 16.0, (720, 1280)) for i in range(60)]
    assert got[3] == random_occlusion(k2, "c3", 16.0, (720, 1280)) and any(o["black"] for o in got) and not all(o["black"] for o in got)
    assert all(0 <= o["box"][0] < o["box"][2] <= 1280 and 0 <= o["box"][1] < o["box"][3] <= 720 for o in got)
    assert all(20 <= o["frames"][1] - o["frames"][0] <= 80 and o["frames"][1] <= 80 for o in got)
    k = np.zeros((1, 17, 3)); k[0, 0] = (100, 100, 1); k[0, 1] = (200, 300, 1)
    assert occluder(k, "lower", (720, 1280)) == (90, 230, 210, 320) and occluder(k, "pillar", (720, 1280)) == (135, 0, 165, 720)


def occluder(kp, kind, shape):
    """Static grey box (x0, y0, x1, y1) placed from where the person is in the CLEAN keypoints of the whole clip,
    like furniture in front of them: "lower" hides the bottom 35 % of that area, "pillar" a vertical 30 % strip."""
    pts = kp[kp[..., 2] > 0.5][:, :2]
    if len(pts) < 2: return None
    (x0, y0), (x1, y1) = pts.min(0), pts.max(0); w, h = x1 - x0, y1 - y0
    box = (x0 - 0.1 * w, y0 + 0.65 * h, x1 + 0.1 * w, y1 + 0.1 * h) if kind == "lower" else (x0 + 0.35 * w, 0, x0 + 0.65 * w, shape[0])
    return tuple(int(np.clip(v, 0, shape[1 - i % 2])) for i, v in enumerate(box))


def random_occlusion(kp, clip, fps, shape):
    """Training occlusion after Sensors 2025 25(21):6783 (black boxes over consecutive frames + short full blackouts,
    poses re-extracted). The paper gives no sizes or durations: these are ours. Seeded by clip name.
    -> {"box": (x0, y0, x1, y1), "frames": (a, b)} and "black": (a, b) or None.
    shortcut: one occluded variant per clip (paper: 10); make more if the single variant helps."""
    rng = np.random.default_rng(int(hashlib.md5(("vocc:" + clip).encode()).hexdigest()[:8], 16))
    T = len(kp); pts = kp[..., :2][kp[..., 2] > 0.5]
    out = {"box": None, "frames": (0, 0), "black": None}
    if len(pts) >= 2:
        lo, hi = pts.min(0), pts.max(0); size = (hi - lo) * rng.uniform((0.3, 0.2), (0.7, 0.6))
        c = pts[rng.integers(len(pts))]
        box = (c[0] - size[0] / 2, c[1] - size[1] / 2, c[0] + size[0] / 2, c[1] + size[1] / 2)
        out["box"] = tuple(int(np.clip(v, 0, shape[1 - i % 2])) for i, v in enumerate(box))
        n = int(T * rng.uniform(0.25, 1.0)); a = int(rng.integers(0, T - n + 1)); out["frames"] = (a, a + n)
    if rng.random() < 0.5:
        n = max(int(fps * rng.uniform(0.25, 1.0)), 1); a = int(rng.integers(0, max(T - n, 1))); out["black"] = (a, a + n)
    return out


def poses(model, path, device, hide=None):
    import cv2
    cap = cv2.VideoCapture(str(path)); fps = cap.get(cv2.CAP_PROP_FPS); frames = []
    while True:
        ok, f = cap.read()
        if not ok: break
        frames.append(f)
    cap.release()
    assert frames and fps > 0, "video did not decode"
    if hide and hide[1] == "random":
        o = random_occlusion(hide[0], hide[2], fps, frames[0].shape[:2])
        if o["box"]:
            for f in frames[slice(*o["frames"])]: f[o["box"][1]:o["box"][3], o["box"][0]:o["box"][2]] = 0
        if o["black"]:
            for f in frames[slice(*o["black"])]: f[:] = 0
    elif hide:
        box = occluder(hide[0], hide[1], frames[0].shape[:2])
        if box:
            for f in frames: f[box[1]:box[3], box[0]:box[2]] = 128
    kp = np.zeros((len(frames), 17, 3), np.float32); found = np.zeros(len(frames), bool); prev = None
    for start in range(0, len(frames), 16):
        for i, r in enumerate(model.predict(frames[start:start + 16], imgsz=640, conf=0.18, device=device, verbose=False), start):
            if r.boxes is None or not len(r.boxes): continue
            boxes = r.boxes.xyxy.cpu().numpy(); j = pick(boxes, r.boxes.conf.cpu().numpy(), prev)
            if j is None: continue
            kp[i], found[i], prev = r.keypoints.data[j].cpu().numpy(), True, boxes[j]
    return kp, found, float(fps), frames[0].shape[:2]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("tar"); p.add_argument("list"); p.add_argument("intervals"); p.add_argument("out")
    p.add_argument("--model", required=True); p.add_argument("--device", default="mps"); p.add_argument("--limit", type=int)
    p.add_argument("--occlude", choices=["lower", "pillar", "random"], help="re-extract the --split clips: grey test box, or random training occlusion")
    p.add_argument("--split", default="test", choices=["train", "val", "test"], help="which clips --occlude processes")
    p.add_argument("--keep", help="labels.csv: process only these clip ids")
    p.add_argument("--clean", help="finished un-occluded output folder (needed with --occlude: it places the box)")
    a = p.parse_args(); self_check()
    from ultralytics import YOLO
    read = lambda f: list(csv.DictReader(open(f, encoding="utf-8-sig")))
    actions = defaultdict(list)
    for r in read(a.intervals): actions[r["archive_member"]].append((r["source_action"], float(r["start_s"]), float(r["end_s"])))
    wanted = {}
    for r in read(a.list):
        m = r["archive_member"]; info = clip_info(actions[m])
        assert actions[m], f"no action intervals for {m}"
        if info and (not a.occlude or split_of(f"ofsyn_{Path(m).stem}") == a.split): wanted[m] = (f"ofsyn_{Path(m).stem}", r["age_group"], *info)
    assert not a.occlude or a.clean, "--occlude needs --clean"
    if a.keep:
        ids = {r["clip_id"] for r in read(a.keep)}; wanted = {m: w for m, w in wanted.items() if w[0] in ids}
        assert wanted, "--keep leaves nothing"
    assert len({w[0] for w in wanted.values()}) == len(wanted), "clip names collide"
    out = Path(a.out); (out / "poses").mkdir(parents=True, exist_ok=True)
    model = YOLO(a.model)
    qc_file = out / "qc.csv"
    if not qc_file.exists(): qc_file.write_text("clip_id,frames,found\n")
    done, seen, t0 = 0, set(), time.time()
    with tarfile.open(a.tar, "r:") as tar, tempfile.TemporaryDirectory() as tmp:
        for member in tar:
            name = member.name.removeprefix("./")
            if name not in wanted or not member.isfile(): continue
            seen.add(name); clip = wanted[name][0]; target = out / "poses" / f"{clip}.npz"
            if target.exists(): continue
            video = Path(tmp) / "v.mp4"; video.write_bytes(tar.extractfile(member).read())
            hide = (np.load(Path(a.clean) / "poses" / f"{clip}.npz")["keypoints"], a.occlude, clip) if a.occlude else None
            kp, found, fps, shape = poses(model, video, a.device, hide)
            part = out / "poses" / f"{clip}.tmp.npz"
            np.savez_compressed(part, keypoints=kp, fps=np.float32(fps), img_shape=np.array(shape, np.int32),
                                time_s=np.arange(len(kp)) / fps, track_id=np.where(found, 1, -1))
            part.replace(target)
            with open(qc_file, "a") as f: f.write(f"{clip},{len(kp)},{found.mean():.3f}\n")
            done += 1
            if done % 50 == 0: print(f"{done} done, {len(seen)}/{len(wanted)} seen, {(time.time() - t0) / done:.2f} s/clip", flush=True)
            if a.limit and done >= a.limit: break
    have = [(m, w) for m, w in wanted.items() if (out / "poses" / f"{w[0]}.npz").exists()]
    with open(out / "labels.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["clip_id", "label", "subject", "source", "split", "age", "age_group"])
        for m, (clip, group, label, _) in have: w.writerow([clip, label, clip, "ofsyn_yolo26s_synthetic", split_of(clip), "child", group])
    with open(out / "fall_times.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["clip_id", "fall_from_s", "fall_to_s"])
        for m, (clip, _, _, fall) in have:
            if fall: w.writerow([clip, *fall])
    print(f"finished: {len(have)}/{len(wanted)} clips in {out} ({done} new)")
    if not a.limit: assert len(have) == len(wanted), f"{len(wanted) - len(have)} listed videos are not in the TAR"


if __name__ == "__main__":
    main()
