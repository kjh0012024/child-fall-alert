"""YOLO26-Pose on COCO Child vs COCO Adult (Brouwers' person subsets of val2017): keypoint mAP, joint error, miss rate.

  python scripts/eval_child_pose.py ANN_DIR COCO_POSE_DIR OUT_DIR --weights yolo26s=path/to.pt [more NAME=PATH]

ANN_DIR        person_keypoints_coco_val2017.{child,adult}.json
COCO_POSE_DIR  images/val2017 and annotations/person_keypoints_val2017.json (official)
The subset files label only the target people, so mAP uses the OFFICIAL annotations of the same images and
marks everyone else "ignore": detecting an unlabelled-by-the-subset person is neither a hit nor a false alarm.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
from faster_coco_eval import COCO, COCOeval_faster

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pose_eval import evaluate

GROUPS = ("child", "adult")
key = lambda a: (a["image_id"], tuple(a["bbox"]))   # subset files renumber annotation ids; image + box is identical


def ground_truth(subset, official):
    ids = {i["id"] for i in subset["images"]}
    targets = {key(a) for a in subset["annotations"]}
    anns = [dict(a) for a in official["annotations"] if a["image_id"] in ids]
    assert sum(key(a) in targets for a in anns) == len(targets), "subset people not found in the official annotations"
    for a in anns:
        if key(a) not in targets: a["num_keypoints"] = 0      # COCOeval ignores these for keypoints
    return {"images": [i for i in official["images"] if i["id"] in ids], "annotations": anns, "categories": official["categories"]}, targets


def coco_ap(gt, dets):
    ids = {i["id"] for i in gt["images"]}
    g = COCO(json.loads(json.dumps(gt)))                       # the library edits what it is given
    e = COCOeval_faster(g, g.loadRes([dict(d) for d in dets if d["image_id"] in ids]), "keypoints", print_function=lambda *a: None)
    e.evaluate(); e.accumulate(); e.summarize()
    return float(e.stats[0]), float(e.stats[1])                # AP50-95, AP50


def self_check(gt, targets):
    """Perfect detections, with the ignored people scored ABOVE the targets, must still give AP 1.0."""
    dets = [{"image_id": a["image_id"], "category_id": 1, "keypoints": list(a["keypoints"]), "score": 0.5 if key(a) in targets else 0.9}
            for a in gt["annotations"] if any(a["keypoints"])]
    ap, ap50 = coco_ap(gt, dets)
    # not exactly 1: COCO matching lets a nearby ignored person's detection claim an overlapping target
    assert ap50 > 0.99 and ap > 0.99, f"ignore handling is wrong: perfect detections give AP {ap:.3f} / AP50 {ap50:.3f}"


def kp_box(kp, pad=0.1):
    """(17,>=2) pixel keypoints -> (cx, cy, w, h) of their extent, widened by `pad` on each side."""
    lo, hi = kp[:, :2].min(0), kp[:, :2].max(0)
    return np.r_[(lo + hi) / 2, (hi - lo) * (1 + 2 * pad)]


def line(f, box, kp, conf=None):
    return " ".join(["0"] + [f"{v:.6f}" for v in box] + [f"{v:.6f}" for v in kp] + ([] if conf is None else [f"{conf:.6f}"])) + "\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ann"); p.add_argument("coco"); p.add_argument("out")
    p.add_argument("--weights", nargs="+", required=True, metavar="NAME=PATH")
    p.add_argument("--device", default="cpu")
    p.add_argument("--kp-box", action="store_true", help="person box = keypoint extent for every model (fair to models without boxes)")
    a = p.parse_args()
    assert np.allclose(kp_box(np.array([[0, 0], [10, 20]])), [5, 10, 12, 24])
    from ultralytics import YOLO
    coco, out = Path(a.coco).resolve(), Path(a.out)
    images = coco / "images/val2017"
    official = json.load(open(coco / "annotations/person_keypoints_val2017.json"))
    size = {i["id"]: (i["width"], i["height"]) for i in official["images"]}
    name_of = {i["id"]: i["file_name"] for i in official["images"]}

    data = {}
    for grp in GROUPS:
        subset = json.load(open(Path(a.ann) / f"person_keypoints_coco_val2017.{grp}.json"))
        gt, targets = ground_truth(subset, official)
        self_check(gt, targets)
        folder = out / "gt" / grp; folder.mkdir(parents=True, exist_ok=True)
        per = {i["id"]: "" for i in gt["images"]}
        for ann in subset["annotations"]:
            W, H = size[ann["image_id"]]; x, y, w, h = ann["bbox"]
            k = np.array(ann["keypoints"], float).reshape(17, 3) / [W, H, 1]
            per[ann["image_id"]] += line(None, [(x + w / 2) / W, (y + h / 2) / H, w / W, h / H], k.ravel())
        for i, text in per.items(): (folder / f"{Path(name_of[i]).stem}.txt").write_text(text)
        data[grp] = (gt, folder, len(subset["annotations"]))
        # multi-person = the OFFICIAL annotations have >= 2 people in the image, not just the subset's targets
        count = {i["id"]: 0 for i in gt["images"]}
        for ann in gt["annotations"]: count[ann["image_id"]] += not ann.get("iscrowd")
        for cond, want in (("single", lambda n: n == 1), ("multi", lambda n: n >= 2)):
            keep = {i for i, n in count.items() if want(n)}
            part = out / "gt" / f"{grp}_{cond}"; part.mkdir(parents=True, exist_ok=True)
            for i in keep: (part / f"{Path(name_of[i]).stem}.txt").write_text(per[i])
            sub_gt = {**gt, "images": [i for i in gt["images"] if i["id"] in keep], "annotations": [x for x in gt["annotations"] if x["image_id"] in keep]}
            data[f"{grp}_{cond}"] = (sub_gt, part, sum(x["image_id"] in keep for x in subset["annotations"]))
    ids =sorted({i["id"] for gt, _, _ in data.values() for i in gt["images"]})

    cache = out / "results.json"
    results = json.loads(cache.read_text()) if cache.exists() else {}
    for spec in a.weights:
        name, path = spec.split("=", 1)
        pred = out / "pred" / name; pred.mkdir(parents=True, exist_ok=True)
        dets = []
        saved = json.load(open(path)) if path.endswith(".json") else None   # predictions made elsewhere (mp_predict.py)
        assert saved is None or a.kp_box, "saved predictions have no person box: use --kp-box"
        model = None if saved else YOLO(path)
        for i in ids:
            if saved:
                found = lambda s: [(None, d["score"], np.array(d["kp"])) for d in saved[s][name_of[i]]]
                for_ap, operating = found("low"), found("default")
            else:
                r = model.predict(str(images / name_of[i]), conf=0.001, iou=0.7, max_det=300, imgsz=640, device=a.device, verbose=False)[0]
                for_ap = [] if r.boxes is None else list(zip(r.boxes.xywhn.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.keypoints.data.cpu().numpy()))
                operating = [x for x in for_ap if x[1] >= 0.25]          # same operating point as runs_pose_coco
            for _, conf, k in for_ap:
                dets.append({"image_id": i, "category_id": 1, "score": float(conf),
                             "keypoints": np.c_[k[:, :2], np.ones(17)].ravel().round(2).tolist()})
            text = ""
            for box, conf, k in operating:
                if a.kp_box: box = kp_box(k) / [*size[i], *size[i]]
                text += line(None, box, (k / [*size[i], 1]).ravel(), conf)
            (pred / f"{Path(name_of[i]).stem}.txt").write_text(text)
        results[name] = {}
        for grp, (gt, folder, n) in data.items():
            ap, ap50 = coco_ap(gt, dets)
            joints, people, miss = evaluate(images, folder, pred)
            assert people == n
            results[name][grp] = {"images": len(gt["images"]), "people": n, "ap": ap, "ap50": ap50, "miss": miss,
                                  # a group can have no matched joint of a kind when almost nobody is found (heavy occlusion)
                                  **{c: joints.get(c, (0, float("nan"), float("nan")))[1:] for c in ("all", "visible joints", "occluded joints")}}
        cache.write_text(json.dumps(results, indent=1))
        print("done", name, flush=True)

    head = ["| model | group | images | people | AP50-95 | AP50 | miss rate | NME all | NME visible | NME occluded | PCK@0.2 |", "|" + "---|" * 11]
    md = []
    for title, pick in (("All images", lambda g: "_" not in g), ("By people in the image (single = 1, multi = 2 or more)", lambda g: "_" in g)):
        md += [f"## {title}", ""] + head
        for name, r in results.items():
            for grp, v in r.items():
                if not pick(grp): continue
                md.append(f"| {name} | {grp} | {v['images']} | {v['people']} | {v['ap']:.3f} | {v['ap50']:.3f} | {v['miss']:.3f} | "
                          f"{v['all'][0]:.4f} | {v['visible joints'][0]:.4f} | {v['occluded joints'][0]:.4f} | {v['all'][1]:.3f} |")
        md.append("")
    md += [ "AP: other people in the same image are ignored. Miss rate: no box with IoU >= 0.5 at confidence >= 0.25.",
           "NME = joint distance / sqrt(box area), matched people only (lower is better)."]
    (out / "results.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
