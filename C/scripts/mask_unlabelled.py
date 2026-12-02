"""Kinetikids labels only some people; training would teach the rest as background. Grey those people out.

  python -I scripts/mask_unlabelled.py DATASET OUT_DIR TEACHER.pt      (dataset from prep_kinetikids.py; writes OUT_DIR.zip)

A person the teacher finds (conf >= 0.25) that matches no label (IoU < 0.3) is painted grey; pixels inside every
labelled box are put back. Val is masked too, so its mAP does not punish correct detections of unlabelled people.
shortcut: people the teacher misses stay visible, and its false boxes hide background; check COCO adult/child after training.
"""
import shutil, sys
from pathlib import Path
import numpy as np
from PIL import Image
from ultralytics import YOLO

src, out = map(Path, sys.argv[1:3])
teacher = YOLO(sys.argv[3])
out.mkdir(parents=True)
shutil.copy(src / "data.yaml", out / "data.yaml")
shutil.copytree(src / "labels", out / "labels", ignore=shutil.ignore_patterns("*.cache"))


def iou(a, b):
    i = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


for split in ("train", "val"):
    (out / "images" / split).mkdir(parents=True)
    people = images = 0
    for p in sorted((src / "images" / split).glob("*.jpg")):
        im = np.array(Image.open(p).convert("RGB")); H, W = im.shape[:2]
        gt = []
        for l in (src / "labels" / split / f"{p.stem}.txt").read_text().split("\n"):
            if l:
                cx, cy, w, h = map(float, l.split()[1:5])
                gt.append([(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H])
        found = teacher.predict(Image.fromarray(im), conf=0.25, device="cpu", verbose=False)[0].boxes.xyxy.cpu().numpy()
        hide = [b for b in found if all(iou(b, g) < 0.3 for g in gt)]
        if not hide:
            shutil.copy(p, out / "images" / split / p.name); continue
        new = im.copy()
        for x0, y0, x1, y1 in np.round(hide).astype(int): new[y0:y1, x0:x1] = 114
        keep = [(slice(max(int(y0), 0), int(np.ceil(y1))), slice(max(int(x0), 0), int(np.ceil(x1)))) for x0, y0, x1, y1 in gt]
        for k in keep: new[k] = im[k]
        assert all(np.array_equal(new[k], im[k]) for k in keep), f"{p.name}: a labelled person was painted over"
        Image.fromarray(new).save(out / "images" / split / p.name, quality=95)
        people += len(hide); images += 1
    print(split, "painted", people, "people in", images, "images")
print(shutil.make_archive(str(out), "zip", out))
