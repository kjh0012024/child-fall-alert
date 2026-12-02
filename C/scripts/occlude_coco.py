"""Copies of the COCO child/adult images with the SAME grey occluders as the classifier tests, over each target person.

  python scripts/occlude_coco.py ANN_DIR COCO_POSE_DIR OUT_DIR lower|pillar      then run eval_child_pose.py on OUT_DIR

The box comes from the person's labelled keypoints (prep_ofsyn_child.occluder). Ground truth is unchanged.
"""
import json, sys
from pathlib import Path
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prep_ofsyn_child import occluder


def main(ann, coco, out, kind):
    ann, coco, out = Path(ann), Path(coco).resolve(), Path(out)
    boxes = {}
    for grp in ("child", "adult"):
        sub = json.load(open(ann / f"person_keypoints_coco_val2017.{grp}.json"))
        names = {i["id"]: i["file_name"] for i in sub["images"]}
        for i in names: boxes.setdefault(names[i], [])
        for a in sub["annotations"]:
            k = np.array(a["keypoints"], float).reshape(17, 3); k[:, 2] = k[:, 2] > 0
            boxes[names[a["image_id"]]].append(k)
    (out / "images/val2017").mkdir(parents=True)
    (out / "annotations").mkdir()
    (out / "annotations/person_keypoints_val2017.json").symlink_to(coco / "annotations/person_keypoints_val2017.json")
    drawn = 0
    for name, people in boxes.items():
        img = cv2.imread(str(coco / "images/val2017" / name)); assert img is not None, name
        before = img.copy()
        for k in people:
            b = occluder(k, kind, img.shape[:2])
            if b and b[2] > b[0] and b[3] > b[1]:
                cv2.rectangle(img, b[:2], (b[2] - 1, b[3] - 1), (128, 128, 128), -1); drawn += 1
                assert (img[b[1]:b[3], b[0]:b[2]] == 128).all() and img.shape == before.shape
        assert cv2.imwrite(str(out / "images/val2017" / name), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(f"{out}: {len(boxes)} images, {drawn} occluders ({kind})")


if __name__ == "__main__":
    main(*sys.argv[1:5])
