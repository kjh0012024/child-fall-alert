"""Pretrained YOLO26-Pose n/s/m on COCO val2017: mAP and per-condition joint error. Re-run safe.

  python -I scripts/eval_coco.py WORK_DIR OUT_DIR        (downloads about 1 GB into WORK_DIR on first use)
"""
import os, subprocess, sys, zipfile
from pathlib import Path
from ultralytics import YOLO

work, out = (Path(p).resolve() for p in sys.argv[1:3])
here = Path(__file__).resolve().parent
work.mkdir(parents=True, exist_ok=True); out.mkdir(parents=True, exist_ok=True); os.chdir(work)   # weights download into cwd
D = work / "coco-pose"
for name, url, dest, probe in [
        ("labels.zip", "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco2017labels-pose.zip", work, D / "val2017.txt"),
        ("val2017.zip", "http://images.cocodataset.org/zips/val2017.zip", D / "images", D / "images/.complete")]:
    if probe.exists(): continue
    if not Path(name).exists():
        subprocess.run(["curl", "-sSfL", "--retry", "3", "-C", "-", "-o", name + ".part", url], check=True); os.replace(name + ".part", name)
    with zipfile.ZipFile(name) as z:
        z.extractall(dest, [m for m in z.namelist() if name == "val2017.zip" or "val2017" in m])
    if name == "val2017.zip": probe.touch()
(work / "val_abs.txt").write_text("".join(f"{D / l.strip()}\n" for l in open(D / "val2017.txt")))
(work / "coco_val.yaml").write_text(f"path: {D}\ntrain: val2017.txt\nval: val2017.txt\nkpt_shape: [17, 3]\n"
                                    "flip_idx: [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]\nnames:\n  0: person\n")


def add(path, header, rows):
    old = path.read_text() if path.exists() else header
    tmp = path.with_suffix(".tmp"); tmp.write_text(old + rows); tmp.replace(path)


has = lambda path, name: path.exists() and f"| {name} |" in path.read_text()
table, cond = out / "pose_results.md", out / "pose_conditions.md"
for s in "nsm":
    name = f"yolo26{s}-pose"
    if not has(table, name):
        m = YOLO(f"{name}.pt")
        params = sum(x.numel() for x in m.model.parameters()) / 1e6
        r = m.val(data=str(work / "coco_val.yaml"), imgsz=640, device="cpu", project=str(work / "runs"), name=f"val_{s}", exist_ok=True, verbose=False, plots=False)
        add(table, "| model (COCO pretrained) | params (M) | mAP50-95 pose | mAP50 pose | mAP50-95 box | CPU ms/img |\n" + "|---" * 6 + "|\n",
            f"| {name} | {params:.1f} | {r.pose.map:.3f} | {r.pose.map50:.3f} | {r.box.map:.3f} | {r.speed['inference']:.0f} |\n")
        print("mAP done", name, flush=True)
    if not has(cond, name):
        pred = work / "runs" / f"pred_{s}"
        subprocess.run(["rm", "-rf", str(pred)], check=True)      # label files are appended to, so start clean
        for _ in YOLO(f"{name}.pt").predict(str(work / "val_abs.txt"), stream=True, save_txt=True, save_conf=True, device="cpu",
                                           project=str(work / "runs"), name=f"pred_{s}", exist_ok=True, verbose=False): pass
        t = subprocess.run([sys.executable, "-I", str(here / "pose_eval.py"), str(D / "images/val2017"), str(D / "labels/val2017"),
                            "--pred", f"{name}={pred / 'labels'}"], capture_output=True, text=True, check=True).stdout.splitlines(True)
        add(cond, "".join(t[:2]), "".join(t[2:])); print("conditions done", name, flush=True)
print(table.read_text()); print(cond.read_text())
