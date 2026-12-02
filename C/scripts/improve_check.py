"""Training-free ways to improve the deployed LSTC: seed ensemble, mirror averaging, threshold, k consecutive windows.
Settings are picked on val only; test / ext are printed for every candidate so over-picking is visible.

  python scripts/improve_check.py runs_yolo26/improve_check.md
"""
import csv, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
SWAP = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]            # COCO left <-> right


def mirror(X):
    """(N,3,T,17,1) hip-centred input mirrored left-right."""
    m = X[:, :, :, SWAP].copy(); m[:, 0] *= -1
    return m


def alarm(p, thr, k):
    """True per window that ends a run of k windows above thr (p = one clip, in time order)."""
    run, out = 0, []
    for v in p:
        run = run + 1 if v > thr else 0
        out.append(run >= k)
    return np.array(out)


def scores(y, p, clips, thr, k):
    """window macro-F1, window recall, missed fall clips, alarmed normal clips (k > 1 delays the window decision)."""
    pred = np.zeros(len(y), bool); miss = falls = fa = normals = 0
    for idx in clips:
        a = alarm(p[idx], thr, k); pred[idx] = a
        if y[idx].any():
            falls += 1; miss += not a[y[idx]].any()
        else:
            normals += 1; fa += a.any()
    f1 = [2 * np.sum((y == c) & (pred == c)) / max(np.sum(y == c) + np.sum(pred == c), 1) for c in (False, True)]
    return float(np.mean(f1)), float(np.sum(y & pred) / max(y.sum(), 1)), f"{miss}/{falls}", f"{fa}/{normals}"


def main(out):
    assert alarm(np.array([.9, .9, .1, .9]), .5, 2).tolist() == [False, True, False, False]
    x = np.random.default_rng(0).random((2, 3, 4, 17, 1)); assert np.array_equal(mirror(mirror(x)), x)
    import torch
    from skel import BINARY, load_windows, read_falls
    from train_cls import load, run_eval
    yolo = ROOT / "upfall_A09_yolo26"
    falls = read_falls([ROOT / "data/fall_times_a09.csv", *sorted((ROOT / "data/A_02/evidence").glob("*phase_QC.csv"))])
    train = {r["subject"] for r in csv.DictReader(open(yolo / "labels.csv", encoding="utf-8-sig")) if r["split"] == "train"}
    sets = {}
    for name, root, split in (("val", yolo, "val"), ("test", yolo, "test"), ("ext", ROOT / "data/A_02", None)):
        X, y, rows = load_windows(root, split, 3.0, 0.5, 64, falls, classes=BINARY)
        if split is None:
            keep = np.array([r["subject"] not in train for r in rows]); X, y, rows = X[keep], y[keep], [r for r, k in zip(rows, keep) if k]
        groups = defaultdict(list)
        for i, r in enumerate(rows): groups[r["src_clip"]].append((float(r["t0"]), i))
        sets[name] = (np.asarray(X, np.float32), y.astype(bool), [np.array([i for _, i in sorted(g)]) for g in groups.values()])
    probs = {}
    for s in range(3):
        model = load(ROOT / f"runs_yolo26/lstc_yolo_s{s}/best.pt")
        for name, (X, y, _) in sets.items():
            for tag, inp in (("", X), ("flip", mirror(X))):
                probs[s, name, tag] = np.asarray(run_eval(model, torch.from_numpy(inp.copy()), torch.from_numpy(y.astype(np.int64)), "cpu")[1])[:, 1]
        print("done seed", s, flush=True)
    cands = {"지금 (s0)": lambda n: probs[0, n, ""], "s0 + 반전": lambda n: (probs[0, n, ""] + probs[0, n, "flip"]) / 2,
             "3개 앙상블": lambda n: np.mean([probs[s, n, ""] for s in range(3)], 0),
             "3개 앙상블 + 반전": lambda n: np.mean([probs[s, n, t] for s in range(3) for t in ("", "flip")], 0)}
    md = ["# 학습 없이 해볼 수 있는 개선 (YOLO26 좌표)", "", "칸: 구간 macro-F1 / 낙상 재현율 / 놓친 낙상 클립 / 알림 울린 정상 클립", "",
          "## 1. 모델 묶기 (임계값 0.5, 연속 1)", "", "| 방법 | val | test | 외부 |", "|---|---|---|---|"]
    fmt = lambda v: f"{v[0]:.3f} / {v[1]:.3f} / {v[2]} / {v[3]}"
    for c, f in cands.items():
        md.append(f"| {c} | " + " | ".join(fmt(scores(sets[n][1], f(n), sets[n][2], 0.5, 1)) for n in sets) + " |")
    md += ["", "## 2. 임계값과 연속 구간 수", ""]
    for c in ("지금 (s0)", "3개 앙상블 + 반전"):
        grid = [(t, k) for k in (1, 2, 3) for t in (0.3, 0.5, 0.7, 0.8, 0.9)]
        val = {g: scores(sets["val"][1], cands[c]("val"), sets["val"][2], *g)[0] for g in grid}
        top = max(val.values()); tied = [g for g in grid if val[g] > top - 1e-9]
        md += [f"### {c}", f"val 최고 F1 {top:.3f}인 설정 {len(tied)}개: {tied}", "", "| 임계값 | 연속 | val | test | 외부 |", "|---|---|---|---|---|"]
        md += [f"| {t} | {k} | " + " | ".join(fmt(scores(sets[n][1], cands[c](n), sets[n][2], t, k)) for n in sets) + " |" for t, k in grid]
        md.append("")
    Path(out).write_text("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__":
    main(sys.argv[1])
