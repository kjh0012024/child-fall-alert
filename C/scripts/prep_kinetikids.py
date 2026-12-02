"""Kinetikids-pose (COCO json + jpg) -> Ultralytics pose dataset zip for scripts/train_pose.py on Colab.

  python -I scripts/prep_kinetikids.py ANN_DIR IMG_DIR OUT_DIR      (writes OUT_DIR.zip next to OUT_DIR)

IMG_DIR holds kinetikids_train/ and kinetikids_val/. The yaml expects the zip unpacked at /content/kinetikids_yolo.
"""
import json, shutil, sys
from pathlib import Path
from PIL import Image

ann_dir, img_dir, out = map(Path, sys.argv[1:4])
out.mkdir(parents=True)                                   # refuses to mix with an earlier run
seen = {}
for split in ("train", "val"):
    d = json.load(open(ann_dir / f"person_keypoints_kinetikids_{split}.json"))
    (out / "images" / split).mkdir(parents=True); (out / "labels" / split).mkdir(parents=True)
    lines = {i["id"]: [] for i in d["images"]}
    info = {i["id"]: i for i in d["images"]}
    for a in d["annotations"]:
        W, H = info[a["image_id"]]["width"], info[a["image_id"]]["height"]
        x, y, w, h = a["bbox"]
        x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
        assert x1 > x0 and y1 > y0 and not a.get("iscrowd"), f"bad box in annotation {a['id']}"
        row = [(x0 + x1) / 2 / W, (y0 + y1) / 2 / H, (x1 - x0) / W, (y1 - y0) / H]
        for kx, ky, v in zip(*[iter(a["keypoints"])] * 3):
            inside = v > 0 and 0 <= kx <= W and 0 <= ky <= H
            row += [kx / W, ky / H, v] if inside else [0, 0, 0]
        lines[a["image_id"]].append("0 " + " ".join(f"{v:.6f}" if isinstance(v, float) else str(v) for v in row))
    for i, im in info.items():
        src = img_dir / f"kinetikids_{split}" / Path(im["file_name"]).name
        if not src.exists(): src = src.with_name(f"{i:012d}.jpg")     # some files were saved under the image id
        name = src.name
        assert name not in seen, f"{name} is used by both {seen[name]} and {split}"
        seen[name] = split
        with Image.open(src) as f:
            assert max(abs(f.size[0] - im["width"]), abs(f.size[1] - im["height"])) <= 2, f"{name}: image {f.size} != annotation {(im['width'], im['height'])}"
        shutil.copy(src, out / "images" / split / name)
        (out / "labels" / split / f"{Path(name).stem}.txt").write_text("".join(l + "\n" for l in lines[i]))
    print(split, "images", len(info), "people", sum(map(len, lines.values())), "images without a person", sum(not v for v in lines.values()))
(out / "data.yaml").write_text("path: /content/kinetikids_yolo\ntrain: images/train\nval: images/val\nkpt_shape: [17, 3]\n"
                               "flip_idx: [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]\nnames:\n  0: person\n")
print(shutil.make_archive(str(out), "zip", out))
