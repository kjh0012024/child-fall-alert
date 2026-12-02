"""Pick the deployment classifier: every LSTC run on the SAME YOLO26 windows. Chosen by val only; test/ext are reported.

  python scripts/deploy_choice.py runs_yolo26/deploy_choice.md
"""
import csv, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
GROUPS = {"MediaPipe, 성인+아동 (전체)": "runs_a09/lstc_adult_child_s", "MediaPipe, 성인 (전체)": "runs_a09/lstc_adult_s",
          "MediaPipe, 성인 428클립": "runs_yolo26/lstc_mp_s", "YOLO26n, 성인 428클립": "runs_yolo26/lstc_yolo_s"}


def main(out):
    import torch
    from skel import BINARY, load_windows, read_falls
    from train_cls import load, metrics, run_eval
    yolo = ROOT / "upfall_A09_yolo26"
    falls = read_falls([ROOT / "data/fall_times_a09.csv", *sorted((ROOT / "data/A_02/evidence").glob("*phase_QC.csv"))])
    train = {r["subject"] for r in csv.DictReader(open(yolo / "labels.csv", encoding="utf-8-sig")) if r["split"] == "train"}
    sets = {}
    for name, root, split in (("val", yolo, "val"), ("test", yolo, "test"), ("ext", ROOT / "data/A_02", None)):
        X, y, rows = load_windows(root, split, 3.0, 0.5, 64, falls, classes=BINARY)
        if split is None:
            keep = np.array([r["subject"] not in train for r in rows]); X, y = X[keep], y[keep]
        sets[name] = (torch.from_numpy(X), torch.from_numpy(y), y)
    runs = []
    for group, prefix in GROUPS.items():
        for s in range(3):
            model = load(ROOT / f"{prefix}{s}/best.pt"); row = {"group": group, "run": f"{prefix}{s}"}
            for name, (X, t, y) in sets.items():
                p = run_eval(model, X, t, "cpu")[1]
                _, f1, rec = metrics(y, p); q = np.clip(np.asarray(p)[np.arange(len(y)), y], 1e-7, 1)
                row[name] = (float(np.nanmean(f1)), float(rec), float(-np.log(q).mean()))
            runs.append(row); print("done", row["run"], flush=True)
    best = max(runs, key=lambda r: (round(r["val"][0], 6), -r["val"][2]))       # val macro-F1, then val loss
    n = {k: (len(v[2]), int(v[2].sum())) for k, v in sets.items()}
    md = ["# 배포 분류기 선택: LSTC-MDA 전체 실행을 같은 YOLO26 좌표 구간에서 평가", "",
          "구간 수(낙상): " + ", ".join(f"{k} {a} ({b})" for k, (a, b) in n.items()) + ". 값은 macro-F1 / 낙상 재현율. **선택은 val만 사용**(동점이면 val 손실).", "",
          "## 학습 조건별 3회 평균", "", "| 학습 좌표, 데이터 | val | test | 외부 |", "|---|---|---|---|"]
    for group in GROUPS:
        a = [r for r in runs if r["group"] == group]
        md.append(f"| {group} | " + " | ".join(f"{np.mean([r[k][0] for r in a]):.3f} / {np.mean([r[k][1] for r in a]):.3f}" for k in sets) + " |")
    md += ["", "## 실행별", "", "| 실행 | val | val 손실 | test | 외부 |", "|---|---|---|---|---|"]
    md += [f"| {r['run']} | {r['val'][0]:.4f} / {r['val'][1]:.3f} | {r['val'][2]:.4f} | {r['test'][0]:.3f} / {r['test'][1]:.3f} | {r['ext'][0]:.3f} / {r['ext'][1]:.3f} |" for r in runs]
    md += ["", f"val 기준 선택: **{best['run']}**"]
    Path(out).write_text("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__":
    main(sys.argv[1])
