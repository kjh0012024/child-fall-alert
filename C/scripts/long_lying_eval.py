"""The 5-second judgement on UP-Fall originals that stay down: poses from the camera ZIPs, then every detector.

  python -I scripts/long_lying_eval.py ZIP_DIR TIMES_CSV OUT_DIR

ZIP_DIR holds <event>_C<camera>.zip (timestamp-named PNGs, read in memory, never unpacked). TIMES_CSV is Member A's
heldout_lying_5s_originals.csv (recorded lying interval, seconds from the first frame). Under the team rule (lying
5 s from the moment the person is down) every one of these is a 낙상. Poses are cached in OUT_DIR/poses.
"""
import csv, datetime as dt, io, json, re, sys, zipfile
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
STAMP = re.compile(r"^(\d{4}-\d\d-\d\dT\d\d[_:]\d\d[_:]\d\d\.\d+)\.png$")


def stamp(name):
    return dt.datetime.fromisoformat(STAMP.match(name)[1].replace("_", ":"))


def extract(path, model):
    """-> keypoints (T,17,3), time_s. The person is the detection nearest the last chosen hips (first: most confident)."""
    from PIL import Image
    with zipfile.ZipFile(path) as z:
        names = sorted((n for n in z.namelist() if STAMP.match(n)), key=stamp)
        assert len(names) == len(z.namelist()) and names, f"unexpected entries in {path.name}"
        images = [Image.open(io.BytesIO(z.read(n))).convert("RGB") for n in names]
    t = np.array([(stamp(n) - stamp(names[0])).total_seconds() for n in names])
    kp = np.zeros((len(images), 17, 3), np.float32); last = None
    for start in range(0, len(images), 16):
        for i, r in enumerate(model.predict(images[start:start + 16], imgsz=640, conf=0.18, device="cpu", verbose=False), start):
            if r.boxes is None or not len(r.boxes): continue
            k = r.keypoints.data.cpu().numpy()
            pick = int(r.boxes.conf.argmax()) if last is None else int(np.linalg.norm(k[:, 11:13, :2].mean(1) - last, axis=1).argmin())
            if last is not None and np.linalg.norm(k[pick, 11:13, :2].mean(0) - last) > 150: continue   # someone else
            kp[i], last = k[pick], k[pick, 11:13, :2].mean(0)
    return kp, t


def main(zips, times, out):
    assert (stamp("2018-07-06T12_45_55.5.png") - stamp("2018-07-06T12_45_54.0.png")).total_seconds() == 1.5
    from judge import DEPLOY, LyingWatch, clip_label, judge, make_detector, posture
    out = Path(out); (out / "poses").mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(times, encoding="utf-8-sig"))); model = None
    setups = {"deployed (3 models + rule, 0.2)": (make_detector([ROOT / w for w in DEPLOY["weights"]], or_rule=ROOT / DEPLOY["or_rule"]), DEPLOY["thr"]),
              "previous model (0.5)": (make_detector([ROOT / "runs_yolo26/lstc_yolo_s0/best.pt"]), 0.5),
              "rule only": (make_detector(rule=ROOT / DEPLOY["or_rule"]), 0.5)}
    md = ["# Five-second judgement on UP-Fall originals that stay down (expected 낙상 for all)", "",
          "| event | split | recorded lying | seen as lying in it | " + " | ".join(setups) + " | lying safety net |", "|" + "---|" * (5 + len(setups))]
    splits = {"7": "test", "13": "test", "16": "val", "17": "val"}
    detail = []
    for r in rows:
        event = r["event_id"]; f = out / "poses" / f"{event}.npz"
        if not f.exists():
            if model is None:
                from ultralytics import YOLO
                model = YOLO(str(ROOT / "yolo26s-pose.pt"))
            kp, t = extract(Path(zips) / f"{event}_C{r['camera']}.zip", model)
            np.savez(f, keypoints=kp, time_s=t, fps=(len(t) - 1) / t[-1])
        d = np.load(f); kp, t = d["keypoints"], d["time_s"]
        a, b = float(r["verified_lying_start_s"]), float(r["verified_lying_end_s"])
        inside = (t >= a) & (t <= b)
        cells = []
        for name, ((win, det), thr) in setups.items():
            events = judge(kp, t, det, win, thr=thr); label = clip_label(events)
            first = next((e for e in events if e["label"] == label), None)
            cells.append(label + (f" (down at {first['lying_s']:.1f}s)" if first and first["lying_s"] is not None else ""))
            detail.append((event, name, events))
        w = LyingWatch(); alarm = next((e for e in (w.add(ti, k) for ti, k in zip(t, kp)) if e), None)
        md.append(f"| {event} | {splits[re.match(r'S(\d+)A', event)[1]]} | {a:.2f}-{b:.2f}s (clip {t[-1]:.2f}s) | {(posture(kp[inside]) == 1).mean():.0%} | "
                  + " | ".join(cells) + " | " + (f"alarm at {alarm['detected_s']:.1f}s (down at {alarm['lying_s']:.1f}s)" if alarm else "none") + " |")
        print(md[-1], flush=True)
    (out / "results.md").write_text("\n".join(md) + "\n")
    (out / "events.json").write_text(json.dumps(detail, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:4])
