"""NumPy/SciPy matching backend for ByteTrack (no PyTorch, LAP or Cython wheels)."""
import numpy as np
from scipy.optimize import linear_sum_assignment


def iou_distance(tracks, detections):
    if not tracks or not detections:
        return np.empty((len(tracks), len(detections)))
    a = np.array([t.tlbr for t in tracks])[:, None, :]
    b = np.array([d.tlbr for d in detections])[None, :, :]
    intersect = np.maximum(0, np.minimum(a[..., 2:], b[..., 2:]) - np.maximum(a[..., :2], b[..., :2])).prod(-1)
    union = (a[..., 2:] - a[..., :2]).prod(-1) + (b[..., 2:] - b[..., :2]).prod(-1) - intersect
    return 1 - intersect / np.maximum(union, 1e-9)


def fuse_score(cost, detections):
    return 1 - (1 - cost) * np.array([d.score for d in detections])


def linear_assignment(cost, thresh):
    n, m = cost.shape
    # Each track can instead match a dummy at the cost limit.
    padded = np.full((n, m + n), thresh + 1e-10)
    padded[:, :m] = np.where(cost <= thresh, cost, thresh + 1)
    rows, cols = linear_sum_assignment(padded)
    pairs = [(r, c) for r, c in zip(rows, cols) if c < m]
    return pairs, sorted(set(range(n)) - {r for r, _ in pairs}), sorted(set(range(m)) - {c for _, c in pairs})
