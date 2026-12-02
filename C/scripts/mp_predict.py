"""MediaPipe Pose Landmarker on the COCO child/adult images, saved as COCO-17 predictions for eval_child_pose.py.

  ~/.cache/cv-train/venv-mp/bin/python scripts/mp_predict.py ANN_DIR COCO_POSE_DIR MODEL.task OUT.json

IMAGE mode, up to 10 people. Two settings, fixed before looking at results: "low" (thresholds 0.1) for AP, which
needs low-scoring candidates like the YOLO run's conf=0.001, and "default" (MediaPipe's 0.5) for the miss rate and
joint error. MediaPipe gives no person score: the mean visibility of the 17 joints is used.
"""
import json, sys, time
from pathlib import Path
import numpy as np

COCO = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]        # same mapping as the data team


def convert(landmarks, W, H):
    """33 normalised landmarks -> dict(kp [[x, y, visibility]*17] in pixels, score)."""
    kp = [[landmarks[i].x * W, landmarks[i].y * H, landmarks[i].visibility] for i in COCO]
    return {"kp": kp, "score": float(np.mean([k[2] for k in kp]))}


def main(ann, coco, model, out):
    from types import SimpleNamespace as N
    got = convert([N(x=i / 33, y=0.5, visibility=1.0) for i in range(33)], 330, 100)
    assert len(got["kp"]) == 17 and got["kp"][5][:2] == [110.0, 50.0] and got["score"] == 1.0
    import cv2, mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
    names = sorted({i["file_name"] for g in ("child", "adult") for i in json.load(open(Path(ann) / f"person_keypoints_coco_val2017.{g}.json"))["images"]})
    result = {"low": {}, "default": {}}; times = []
    for setting, thr in (("low", 0.1), ("default", 0.5)):
        options = vision.PoseLandmarkerOptions(base_options=python.BaseOptions(model_asset_path=model), running_mode=vision.RunningMode.IMAGE,
                                               num_poses=10, min_pose_detection_confidence=thr, min_pose_presence_confidence=thr)
        with vision.PoseLandmarker.create_from_options(options) as det:
            for n in names:
                bgr = cv2.imread(str(Path(coco) / "images/val2017" / n)); assert bgr is not None, n   # 3 channels also for grey photos
                img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                t0 = time.perf_counter(); r = det.detect(img)
                if setting == "default": times.append(time.perf_counter() - t0)
                result[setting][n] = [convert(p, img.width, img.height) for p in r.pose_landmarks]
    result["ms_per_image_median"] = float(1000 * np.median(times))
    Path(out).parent.mkdir(parents=True, exist_ok=True); Path(out).write_text(json.dumps(result))
    print(f"{out}: {len(names)} images, {sum(map(len, result['default'].values()))} people (default), "
          f"{sum(map(len, result['low'].values()))} (low), {result['ms_per_image_median']:.0f} ms/image")


if __name__ == "__main__":
    main(*sys.argv[1:5])
