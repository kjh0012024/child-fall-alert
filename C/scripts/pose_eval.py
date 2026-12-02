"""Per-condition joint error for any pose model (YOLO26-Pose, DualPose, ...) on the same test set.

  python scripts/pose_eval.py IMAGES GT_LABELS --pred yolo26n=PRED_DIR dualpose=PRED_DIR [--child-pattern child]

GT_LABELS / PRED_DIR hold one YOLO-pose txt per image:  cls cx cy w h (x y v)*17 [conf]  (all normalised).
  YOLO:     yolo pose predict model=best.pt source=IMAGES save_txt=True save_conf=True   -> .../labels
  DualPose: convert its output to the same txt format.
Conditions: multi-person = image has >=2 GT people; occluded = GT joints with v=1; child = file name
contains --child-pattern. NME = joint distance / sqrt(GT box area); PCK@0.2 = share of joints with NME < 0.2.
Unmatched GT people (box IoU < 0.5) are reported as miss rate and are not in the joint error.
"""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image


def read(f):
    if not f.exists() or not f.stat().st_size: return np.zeros((0, 56))
    return np.loadtxt(f, ndmin=2)[:, :56]


def iou(a, b):
    """a (G,4), b (P,4) as cx,cy,w,h -> (G,P)"""
    a1, a2, b1, b2 = a[:, None, :2] - a[:, None, 2:] / 2, a[:, None, :2] + a[:, None, 2:] / 2, b[None, :, :2] - b[None, :, 2:] / 2, b[None, :, :2] + b[None, :, 2:] / 2
    inter = np.clip(np.minimum(a2, b2) - np.maximum(a1, b1), 0, None).prod(-1)
    return inter / (a[:, None, 2:].prod(-1) + b[None, :, 2:].prod(-1) - inter + 1e-9)


def evaluate(images, gt_dir, pred_dir, child_pattern=None):
    """-> {condition: (n_joints, NME, PCK@0.2)}, n_people, miss_rate"""
    err = {k: [] for k in ("all", "single-person", "multi-person", "visible joints", "occluded joints", "adult", "child")}
    people = missed = 0
    sizes = {f.stem: f for f in Path(images).iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")}
    for g in sorted(Path(gt_dir).glob("*.txt")):
        gt, pr = read(g), read(Path(pred_dir) / g.name)
        if not len(gt): continue
        W, H = Image.open(sizes[g.stem]).size
        s4, s2 = np.array([W, H, W, H]), np.array([W, H])
        people += len(gt)
        m = iou(gt[:, 1:5] * s4, pr[:, 1:5] * s4) if len(pr) else np.zeros((len(gt), 0))
        used = set()
        for gi in np.argsort(-m.max(1)) if m.shape[1] else []:          # greedy: best-overlapping GT first
            order = [pi for pi in np.argsort(-m[gi]) if pi not in used and m[gi, pi] >= 0.5]
            if not order: continue
            used.add(order[0])
            gk, pk = gt[gi, 5:].reshape(17, 3), pr[order[0], 5:].reshape(17, 3)
            e = np.linalg.norm((gk[:, :2] - pk[:, :2]) * s2, axis=1) / np.sqrt(gt[gi, 3] * W * gt[gi, 4] * H)
            lab = gk[:, 2] > 0
            err["all"] += e[lab].tolist()
            err["multi-person" if len(gt) > 1 else "single-person"] += e[lab].tolist()
            err["visible joints"] += e[gk[:, 2] == 2].tolist()
            err["occluded joints"] += e[gk[:, 2] == 1].tolist()
            if child_pattern: err["child" if child_pattern in g.stem else "adult"] += e[lab].tolist()
        missed += len(gt) - len(used)
    return {k: (len(v), float(np.mean(v)), float(np.mean(np.array(v) < 0.2))) for k, v in err.items() if v}, people, missed / max(people, 1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("images"); p.add_argument("gt")
    p.add_argument("--pred", nargs="+", required=True, metavar="NAME=DIR")
    p.add_argument("--child-pattern")
    a = p.parse_args()
    print("| model | condition | joints | NME (lower = better) | PCK@0.2 | people | miss rate |\n|" + "---|" * 7)
    for spec in a.pred:
        name, d = spec.split("=", 1)
        res, people, miss = evaluate(a.images, a.gt, d, a.child_pattern)
        for cond, (n, nme, pck) in res.items():
            print(f"| {name} | {cond} | {n} | {nme:.4f} | {pck:.3f} | {people} | {miss:.3f} |")
