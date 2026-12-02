"""YOLO26-Pose transfer learning, model-size comparison. Run on Colab GPU (`pip install ultralytics`).

  python scripts/train_pose.py DATA.yaml --sizes n s m --epochs 100

DATA.yaml = Ultralytics pose dataset from Member A (images + labels, `kpt_shape: [17, 3]`, `flip_idx`).
Ultralytics itself saves weights (best.pt), hyper-parameters (args.yaml) and learning curves
(results.csv / results.png) per run; this script only adds the n/s/m comparison table.
"""
import argparse
from pathlib import Path
from ultralytics import YOLO

p = argparse.ArgumentParser()
p.add_argument("data")
p.add_argument("--sizes", nargs="+", default=["n", "s", "m"])
p.add_argument("--epochs", type=int, default=100)
p.add_argument("--imgsz", type=int, default=640)
p.add_argument("--batch", type=int, default=16)
p.add_argument("--split", default="val", help="split to report: val or test")
p.add_argument("--project", default="runs_pose")
a = p.parse_args()
a.project = str(Path(a.project).resolve())   # relative paths get nested under runs/pose/ by Ultralytics

lines = ["| model | params (M) | mAP50-95 (pose) | mAP50 (pose) | mAP50-95 (box) | inference ms/img | weights |", "|" + "---|" * 7]
def row(name, model, project_name):
    m = model.val(data=a.data, split=a.split, imgsz=a.imgsz, project=a.project, name=project_name, exist_ok=True)
    params = sum(x.numel() for x in model.model.parameters()) / 1e6
    return f"| {name} | {params:.1f} | {m.pose.map:.3f} | {m.pose.map50:.3f} | {m.box.map:.3f} | {m.speed['inference']:.1f} |"


for s in a.sizes:
    # baseline: COCO-pretrained weights before any fine-tuning, same data and split
    lines.append(row(f"yolo26{s}-pose (pretrained, no fine-tune)", YOLO(f"yolo26{s}-pose.pt"), f"yolo26{s}_pretrained_{a.split}") + " - |")
    model = YOLO(f"yolo26{s}-pose.pt")
    model.train(data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, seed=0,
                project=a.project, name=f"yolo26{s}", exist_ok=True)
    best = Path(model.trainer.best)
    lines.append(row(f"yolo26{s}-pose (fine-tuned)", YOLO(best), f"yolo26{s}_{a.split}") + f" {best} |")
    Path(a.project).mkdir(exist_ok=True)
    Path(a.project, "pose_results.md").write_text("\n".join(lines) + "\n")   # rewritten after every size, survives a Colab disconnect
print("\n".join(lines))
