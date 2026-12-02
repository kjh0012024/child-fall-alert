"""MediaPipe vs YOLO26 training poses on the SAME clips, windows and labels.

  python scripts/yolo26_compare.py matched              # upfall_A09_mp_matched = MediaPipe poses of the YOLO26 clips
  python scripts/yolo26_compare.py eval runs_yolo26     # runs_yolo26/<mp|yolo>_<model>_s<seed> -> cross_eval.md
"""
import csv, re, shutil, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
YOLO, MP, SRC = ROOT / "upfall_A09_yolo26", ROOT / "upfall_A09_mp_matched", ROOT / "upfall_A09_child"


def matched():
    keep = [r["clip_id"] for r in csv.DictReader(open(YOLO / "labels.csv", encoding="utf-8-sig"))]
    rows = {r["clip_id"]: r for r in csv.DictReader(open(SRC / "labels.csv", encoding="utf-8-sig"))}
    (MP / "poses").mkdir(parents=True, exist_ok=True)
    for c in keep:
        a, b = np.load(SRC / "poses" / f"{c}.npz"), np.load(YOLO / "poses" / f"{c}.npz")
        assert len(a["keypoints"]) == len(b["keypoints"]) and float(a["fps"]) == float(b["fps"]), f"{c}: frames/fps differ"
        shutil.copy(SRC / "poses" / f"{c}.npz", MP / "poses" / f"{c}.npz")
    with open(MP / "labels.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[keep[0]])); w.writeheader(); w.writerows([rows[c] for c in keep])
    print(f"{MP.name}: {len(keep)} clips, same ids / frame counts / fps as {YOLO.name}")


def evaluate(runs):
    import torch
    sys.path.insert(0, str(ROOT / "scripts"))
    from skel import BINARY, load_windows, read_falls
    from train_cls import load, metrics, run_eval
    falls = read_falls([ROOT / "data/fall_times_a09.csv", *sorted((ROOT / "data/A_02/evidence").glob("*phase_QC.csv"))])
    sets = {}
    for name, root, split in (("test MediaPipe", MP, "test"), ("test YOLO26", YOLO, "test"), ("ext (YOLO26)", ROOT / "data/A_02", None)):
        X, y, rows = load_windows(root, split, 3.0, 0.5, 64, falls, classes=BINARY)
        if split is None:                                            # drop people the models trained on
            train = {r["subject"] for r in csv.DictReader(open(YOLO / "labels.csv", encoding="utf-8-sig")) if r["split"] == "train"}
            keep = np.array([r["subject"] not in train for r in rows]); X, y = X[keep], y[keep]
        sets[name] = (torch.from_numpy(X), y, [r["clip_id"] for r in rows] if split else None)
    assert sets["test MediaPipe"][2] == sets["test YOLO26"][2] and (sets["test MediaPipe"][1] == sets["test YOLO26"][1]).all(), "windows differ"
    res = {}
    for d in sorted(Path(runs).iterdir()):
        m = re.fullmatch(r"(mp|yolo)_(\w+?)_s\d+", d.name) or re.fullmatch(r"lstc_(mp|yolo)_s\d+", d.name)
        if not m or not (d / "ext_preds.csv").exists(): continue
        source, kind = (m[1], m[2]) if m.lastindex == 2 else (m[1], "lstc")
        model = load(d / "best.pt")
        for name, (X, y, _) in sets.items():
            _, p = run_eval(model, X, torch.from_numpy(y), "cpu")
            _, f1, rec = metrics(y, p)
            res.setdefault((kind, source), {}).setdefault(name, []).append((np.nanmean(f1), rec))
    md = ["macro-F1 / fall recall, mean over seeds (std of F1 in brackets). Same clips and windows for both training sources.", "",
          "| model | trained on | seeds | " + " | ".join(f"{n} ({len(v[1])} win, {int(v[1].sum())} fall)" for n, v in sets.items()) + " |", "|" + "---|" * 6]
    for (kind, source), v in sorted(res.items()):
        cells = []
        for name in sets:
            a = np.array(v[name]); cells.append(f"{a[:, 0].mean():.3f} / {a[:, 1].mean():.3f} (±{a[:, 0].std():.3f})")
        md.append(f"| {kind} | {'MediaPipe' if source == 'mp' else 'YOLO26n'} | {len(v['ext (YOLO26)'])} | " + " | ".join(cells) + " |")
    (Path(runs) / "cross_eval.md").write_text("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__":
    {"matched": matched, "eval": lambda: evaluate(sys.argv[2])}[sys.argv[1]]()
