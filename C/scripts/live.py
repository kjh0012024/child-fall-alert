"""Camera -> YOLO26s-Pose + ByteTrack -> fall classifier -> 5-second check -> 정상 / 경미한 낙상 / 낙상 per person.

  python scripts/live.py --source 0 --show                    # Mac camera (allow camera access for the terminal), q quits
  python scripts/live.py --source clip.mp4 --out events.jsonl
  python scripts/live.py --weights old/best.pt --thr 0.5 --or-rule ""      # another classifier instead of judge.DEPLOY

Every line printed and appended to --out is one JSON object, which is what the app should read:
  {"time": "...", "video_s": 12.4, "track_id": 1, "level": "caution", "label": "fall_suspected", "score": 0.34, ...}
level: caution (주의: show it, someone checks) / emergency (비상: sound and push, after 5 s lying) / info (기록).
label: fall_suspected (at once, score >= --thr or the rule) / dangerous_fall (lay 5 s,
emergency) / long_lying (--lying-alarm, emergency) / down_after_fall (--down-alarm: not seen upright 5 s after a suspected fall,
emergency) / check (could not see the person, caution) /
light_fall (rose within 5 s, info) / not_lying (suspected but never seen lying, info). No line = 정상.
Repeats are held back per person (see judge.Alarms).
With --three-labels only two kinds of line exist, label light_fall (경미한 낙상, level info) and dangerous_fall (낙상,
level emergency); no line = 정상. Nothing is said before the judgement is made (see judge.ThreeLabels).
shortcut: a new ByteTrack id (person re-found after being lost) starts from scratch, so a fall across an id change is
missed or reported as check; link ids by position if that shows up in recordings.
"""
import argparse, datetime as dt, json, os, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
os.environ.setdefault("LSTC_MDA_DIR", str(Path.home() / ".cache/cv-train/LSTC-MDA"))
from judge import DEPLOY, Alarms, DownWatch, LiveJudge, LyingWatch, ThreeLabels, make_detector

KO = {"normal": "정상", "light_fall": "경미한 낙상", "dangerous_fall": "낙상", "check": "확인 필요", "long_lying": "5초 이상 누움",
      "fall_suspected": "낙상 의심", "not_lying": "누움 없음", "down_after_fall": "낙상 후 5초 미확인"}
LEVEL_KO = {"caution": "주의", "emergency": "비상", "info": "기록"}
LOST_SEC = 10.0                                                 # a person unseen this long is closed


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", default="0", help="camera number or video file")
    p.add_argument("--weights", nargs="+", default=[str(ROOT / w) for w in DEPLOY["weights"]], help="--binary classifier(s), averaged")
    p.add_argument("--thr", type=float, default=DEPLOY["thr"], help="alarm threshold")
    p.add_argument("--or-rule", default=str(ROOT / DEPLOY["or_rule"]), help='rule args.json that also alarms ("" = none)')
    p.add_argument("--pose", default=str(ROOT / "yolo26s-pose.pt"))
    p.add_argument("--device", default="mps", help="pose model device (the classifier runs on the CPU)")
    p.add_argument("--out", default="events.jsonl"); p.add_argument("--show", action="store_true")
    p.add_argument("--lying-alarm", action="store_true", help="also alarm on 5 s of lying, with or without a detected fall")
    p.add_argument("--three-labels", action="store_true", help="write only final 경미한 낙상 / 낙상 lines (no line = 정상)")
    p.add_argument("--down-alarm", action="store_true", help="emergency when, after a suspected fall, the person is not seen upright for 5 s")
    p.add_argument("--emergency", type=float, default=DEPLOY["emergency"], help="also raise an emergency at once for this classifier score (default: emergency only after 5 s lying)")
    p.add_argument("--cooldown", type=float, default=DEPLOY["cooldown"], help="seconds before the same person's alarm repeats")
    p.add_argument("--log-poses", help="npz to save every tracked person's joints (no video) for replaying a run")
    a = p.parse_args()
    import cv2
    from ultralytics import YOLO
    win, detector = make_detector(a.weights, or_rule=a.or_rule)
    assert Path(a.pose).exists(), f"pose weights not found: {a.pose}"
    pose = YOLO(a.pose)
    camera = a.source.isdigit()
    cap = cv2.VideoCapture(int(a.source) if camera else a.source)
    assert cap.isOpened(), f"cannot open {a.source} (camera: allow access in System Settings > Privacy)"
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    people, status, start, n, now = {}, {}, time.monotonic(), 0, 0.0          # id -> [LiveJudge, last seen]

    log = []                                                          # (time, track id, found, joints) for --log-poses

    def emit(tid, alarms):
        for e in filter(None, alarms):
            line = {"time": dt.datetime.now().isoformat(timespec="seconds"), "video_s": round(now, 2), "track_id": tid,
                    "level": e["level"], "level_ko": LEVEL_KO[e["level"]], "label": e["label"], "label_ko": KO[e["label"]],
                    "score": e.get("score"), **{k: e[k] for k in ("detected_s", "lying_s", "rise_s")}}
            if e["level"] != "info": status[tid] = e["level"]
            text = json.dumps(line, ensure_ascii=False)
            print(text, flush=True)
            with open(a.out, "a", encoding="utf-8") as f: f.write(text + "\n")

    def judged(person, events):
        if a.three_labels:
            return [x and dict(x, level="emergency" if x["label"] == "dangerous_fall" else "info") for x in map(person[5].add, events)]
        return [person[3].judged(e) for e in events]

    try:
        while True:
            ok, frame = cap.read()
            if not ok: break
            now = time.monotonic() - start if camera else n / fps
            n += 1
            r = pose.track(frame, persist=True, tracker="bytetrack.yaml", device=a.device, verbose=False)[0]
            seen = {}
            if r.boxes is not None and r.boxes.id is not None:
                seen = dict(zip(r.boxes.id.int().tolist(), r.keypoints.data.cpu().numpy()))
            for tid in seen:
                if tid not in people:
                    people[tid] = [LiveJudge(detector, win, thr=a.thr), now, LyingWatch(), Alarms(a.emergency, a.cooldown), DownWatch(), ThreeLabels(a.cooldown)]
            for tid, person in list(people.items()):
                if tid in seen: person[1] = now
                kp = seen.get(tid, np.zeros((17, 3), np.float32))
                if a.log_poses: log.append((now, tid, tid in seen, kp))
                events = person[0].add(now, kp)
                down = person[4].add(now, kp, [s[0] for s in person[0].suspects])
                if not a.three_labels: emit(tid, [person[3].suspect(*s) for s in person[0].suspects])
                person[0].suspects.clear()
                if a.down_alarm and down: emit(tid, judged(person, [down]))
                emit(tid, judged(person, events))
                lying = person[2].add(now, kp)
                if a.lying_alarm and lying: emit(tid, judged(person, [lying]))
                if now - person[1] > LOST_SEC:
                    emit(tid, judged(person, person[0].close())); del people[tid]; status.pop(tid, None)
            if a.show:
                view = r.plot()
                for i, tid in enumerate(sorted(seen)):          # OpenCV cannot draw Korean text
                    cv2.putText(view, f"id {tid}: {status.get(tid, 'normal')}", (10, 30 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                cv2.imshow("fall detection (q to quit)", view)
                if cv2.waitKey(1) & 0xFF == ord("q"): break
    finally:
        for tid, person in people.items(): emit(tid, judged(person, person[0].close()))
        if a.log_poses and log:
            t, ids, found, joints = zip(*log)
            np.savez_compressed(a.log_poses, time_s=np.array(t), track_id=np.array(ids), found=np.array(found), keypoints=np.stack(joints))
            print(f"joints of {len(set(ids))} track(s) saved to {a.log_poses}")
        cap.release(); cv2.destroyAllWindows()
        print(f"{n} frames, {n / max(time.monotonic() - start, 1e-6):.1f} frames/s processed")


if __name__ == "__main__":
    main()
