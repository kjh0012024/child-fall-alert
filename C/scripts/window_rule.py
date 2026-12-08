import numpy as np


def window_features(kp, sec):
    """kp (T,17,3) raw pixels spanning sec seconds -> (95th-percentile torso tilt deg, peak pelvis drop in torso lengths/s)."""
    seen = (kp[:, [5, 6, 11, 12], 2] > 0).all(1)
    if seen.sum() < 2: return 0.0, 0.0
    sh, hip = kp[:, 5:7, :2].mean(1), kp[:, 11:13, :2].mean(1)
    v = sh - hip
    tilt = np.degrees(np.arctan2(np.abs(v[seen, 0]), -v[seen, 1]))
    torso = max(np.median(np.linalg.norm(v[seen], axis=1)), 1e-6)
    t = np.arange(len(kp))[seen] * sec / len(kp)
    y = np.interp(np.arange(len(kp)) * sec / len(kp), t, hip[seen, 1])    # image y grows downwards
    lag = max(round(len(kp) * 0.5 / sec), 1)                              # drop measured over 0.5 s
    return float(np.percentile(tilt, 95)), float(max((y[lag:] - y[:-lag]).max() / torso / (lag * sec / len(kp)), 0))


def classify_window(feat, t_tilt, t_drop, both):
    tilt, drop = feat[:, 0] > t_tilt, feat[:, 1] > t_drop
    return np.eye(2, dtype=np.float32)[(tilt & drop if both else tilt | drop).astype(int)]


