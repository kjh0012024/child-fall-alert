"""Member B pose pack -> classifier tensors. Numpy only; shared by training, checks and inference."""
import csv
from pathlib import Path
import numpy as np

CLASSES = ["normal", "light_fall", "dangerous_fall"]
BINARY = ["normal", "fall"]    # classifier labels under the 5 s rule: severity is decided after the fall, not here


def as_class(label, classes):
    return "fall" if "fall" in classes and label != "normal" else label


MAX_INPUT = 100.0                                        # largest |x|, |y| to_input can return, in torso lengths


def to_input(kp, T=64, center="frame"):
    """(T0,17,3) pixel x,y,conf -> (C=3,T,V=17,M=1): hip-centred, scaled by median torso length.
    Resolution-independent, so img_shape is not needed (per-axis /W,/H would distort the body).
    center="frame": hip is the origin in every frame (body shape only).
    center="window": one origin (hip of the first detected frame), so the pelvis moving or dropping stays visible.
    center="d": Member D's skeleton_utils (gap interpolation, first-frame hip origin, bone-length height) per window."""
    if center == "d":
        return _resample(_d_normalize(kp), T)
    # confidence -> detected 0/1: training data (MediaPipe) only has 0/1, inference (YOLO) is continuous
    xy, c = kp[..., :2], (kp[..., 2:3] > 0).astype(np.float32)
    hip, hip_seen = _midpoint(xy, c, [11, 12])
    sh, sh_seen = _midpoint(xy, c, [5, 6])
    seen = (c[:, [5, 6, 11, 12], 0] > 0).all(1)          # frames where both shoulders and hips are detected
    if not seen.any(): seen = hip_seen & sh_seen         # one side hidden: any hip and any shoulder will do
    t_len = np.linalg.norm((sh - hip)[:, 0], axis=-1)
    sizes = [np.ptp(p[v[:, 0] > 0], axis=0).max() for p, v in zip(xy, c) if v.sum() >= 2]
    extent = np.median(sizes) if sizes else 0.0
    # shortcut: no torso at all, guess 0.35 x the visible extent
    torso = np.median(t_len[seen]) if seen.any() else 0.35 * extent
    # a torso that collapses onto a point must not blow the input up (real data stays above 0.015 x extent)
    scale = max(float(torso), 0.01 * float(extent))
    assert center in ("frame", "window"), center
    if center == "window":
        hips = (c[:, [11, 12], 0] > 0).all(1)
        origin = hip[hips.argmax() if hips.any() else 0]
    else:
        origin = hip
    xy = (xy - origin) / scale if scale > 0 else np.zeros_like(xy)          # no scale at all: no positions
    xy = np.clip(xy, -MAX_INPUT, MAX_INPUT) * (c > 0)       # hard bound (real data stays below 51; safe for FP16)
    x = np.concatenate([xy, c], -1)
    return _resample(x, T)


def fill_missing(kp):
    """Give every undetected joint (conf 0) a position: interpolate in time; a joint never seen in the clip takes the
    mean of that frame's visible joints. For pose sources that leave occluded joints empty (OpenPose); YOLO does not."""
    k = np.array(kp, np.float32); seen = k[..., 2] > 0; t = np.arange(len(k))
    for j in range(k.shape[1]):
        s = seen[:, j]
        if s.any() and not s.all():
            for c in (0, 1): k[:, j, c] = np.interp(t, t[s], k[s, j, c])
            k[:, j, 2] = np.where(s, k[:, j, 2], 1)
    for i in range(len(k)):
        have = k[i, :, 2] > 0
        if have.any() and not have.all(): k[i, ~have, :2] = k[i, have, :2].mean(0); k[i, ~have, 2] = 1
    return k


def _midpoint(xy, c, joints):
    """Mean of the DETECTED joints of a pair per frame, (T,1,2), and which frames had one. A frame with neither
    takes the value interpolated in time; a pair never seen takes the mean of that frame's visible joints."""
    w = c[:, joints]; n = w.sum(1, keepdims=True)
    mid = (xy[:, joints] * w).sum(1, keepdims=True) / np.maximum(n, 1)
    have = n[:, 0, 0] > 0
    if not have.any():
        mid = (xy * c).sum(1, keepdims=True) / np.maximum(c.sum(1, keepdims=True), 1)
    elif not have.all():
        t = np.arange(len(xy))
        for i in (0, 1): mid[:, 0, i] = np.interp(t, t[have], mid[have, 0, i])
    return mid, have


def _d_normalize(kp):
    from skeleton_utils import CONF_TH, interpolate, normalize, sequence_height
    k, _, missing = interpolate(kp)                      # shortcut: max_gap counts frames of the given window
    h = sequence_height(k)
    if not np.isfinite(h) or h <= 0:                     # D's normalize raises here: use the visible-joint box size
        sizes = [np.ptp(f[f[:, 2] >= CONF_TH, :2], axis=0).max() for f in k if (f[:, 2] >= CONF_TH).sum() >= 2]
        h = float(np.median(sizes)) if sizes else 0.0
    if h <= 0: return np.zeros(kp.shape, np.float32)     # nobody visible
    n = normalize(k, height=h, missing=missing)[0]
    n[..., 2] = ~missing                                 # 0/1 as in the other modes (MediaPipe vs YOLO confidence)
    return n


def _resample(x, T):
    # shortcut: whole clip uniformly resampled to T, so inference windows must span about the same
    # duration as training clips; switch to fixed-fps sliding windows if clip lengths vary a lot
    idx = np.linspace(0, len(x) - 1, T).round().astype(int)
    return x[idx].transpose(2, 0, 1)[..., None].astype(np.float32)


def load_split(root, split, T=64, child=True, classes=CLASSES, skip_source=None, center="frame"):
    """-> X (N,3,T,17,1) float32, y (N,) int64, rows (labels.csv dicts). child=False drops child copies."""
    root = Path(root)
    rows = [r for r in csv.DictReader(open(root / "labels.csv", encoding="utf-8-sig"))
            if r["split"] == split and (child or not r["source"].endswith("_child"))
            and not (skip_source and skip_source in r["source"])]
    X = []
    for r in rows:
        r.setdefault("age", "adult")   # A's labels.csv has no age column
        d = np.load(root / "poses" / f"{r['clip_id']}.npz", allow_pickle=False)
        r["sec"] = len(d["keypoints"]) / float(d["fps"])   # clip duration: inference windows must span the same time
        X.append(to_input(d["keypoints"], T, center))
        r["label"] = as_class(r["label"], classes)
    y = np.array([classes.index(r["label"]) for r in rows], np.int64)
    return (np.stack(X) if X else np.zeros((0, 3, T, 17, 1), np.float32)), y, rows


def read_falls(paths):
    """Fall-time csv files -> {clip_id: (fall_from_s, fall_to_s)}. Accepts Member A's phase_QC
    (clip_id, phase, from_s, to_s_exclusive) and Member B's fall_times (clip_id, fall_from_s, fall_to_s)."""
    falls = {}
    for p in paths:
        for r in csv.DictReader(open(p, encoding="utf-8-sig")):
            if "fall_from_s" in r:
                if r["fall_from_s"] and r["fall_to_s"]:      # empty = fall time unknown
                    falls[r.get("child_clip_id") or r["clip_id"]] = (float(r["fall_from_s"]), float(r["fall_to_s"]))
            elif r["phase"] == "fall":
                falls[r["clip_id"]] = (float(r["from_s"]), float(r["to_s_exclusive"]))
    return falls


def window_label(label, fall, t0, t1, min_cover=0.5):
    """Label of window [t0,t1). Normal clip -> normal. Fall clip: window holding >= min_cover of the fall
    -> clip label; window ending before the fall starts -> normal; anything else -> None (excluded).
    shortcut: post-fall windows (lying / getting up) are excluded until the team agrees how to label them."""
    if label == "normal":
        return "normal"
    f0, f1 = fall
    if t1 <= f0:
        return "normal"
    return label if (min(t1, f1) - max(t0, f0)) >= min_cover * (f1 - f0) else None


def coarse_fall(fall, t, frac):
    """True when the fall label covers at least `frac` of the clip, so lying afterwards is labelled "fall" as well."""
    return fall[1] - fall[0] >= frac * (t[-1] - t[0])


def window_frames(d, t0, sec, T):
    """Frame indices of the window starting at t0: T time points evenly spread, nearest earlier frame (variable fps)."""
    t = d["time_s"] if "time_s" in d else np.arange(len(d["keypoints"])) / float(d["fps"])
    return np.clip(np.searchsorted(t, t0 + np.arange(T) * sec / T, side="right") - 1, 0, len(t) - 1)


def load_windows(root, split=None, sec=3.0, stride=0.5, T=64, falls=None, child=True, classes=CLASSES, skip_source=None,
                 center="frame"):
    """Cut every clip into `sec`-second windows every `stride` seconds and label each window (see window_label).
    split=None takes every clip (external test set). falls: {clip_id: (from_s, to_s)}; fall clips without
    an entry are skipped. -> X (N,3,T,17,1), y (N,), rows (one dict per window, clip_id = '<clip>@<t0>')."""
    root, falls = Path(root), falls or {}
    rows = [r for r in csv.DictReader(open(root / "labels.csv", encoding="utf-8-sig"))
            if (split is None or r["split"] == split) and (child or not r["source"].endswith("_child"))
            and not (skip_source and skip_source in r["source"])]
    X, out, skipped = [], [], []
    for r in rows:
        if r["label"] != "normal" and r["clip_id"] not in falls:
            skipped.append(r["clip_id"]); continue
        d = np.load(root / "poses" / f"{r['clip_id']}.npz", allow_pickle=False)
        kp = d["keypoints"]
        t = d["time_s"] if "time_s" in d.files else np.arange(len(kp)) / float(d["fps"])
        for t0 in np.arange(t[0], t[-1] - sec + 1e-6, stride):
            lab = window_label(r["label"], falls.get(r["clip_id"]), t0, t0 + sec)
            if lab is None: continue
            X.append(to_input(kp[window_frames(d, t0, sec, T)], T, center))
            out.append({**r, "age": r.get("age", "adult"), "label": as_class(lab, classes), "clip_id": f"{r['clip_id']}@{t0 - t[0]:.1f}",
                        "sec": sec, "src_clip": r["clip_id"], "t0": float(t0)})
    if skipped:
        print(f"!! skipped {len(skipped)} fall clips with no fall time: {skipped}")
    y = np.array([classes.index(r["label"]) for r in out], np.int64)
    return (np.stack(X) if X else np.zeros((0, 3, T, 17, 1), np.float32)), y, out
