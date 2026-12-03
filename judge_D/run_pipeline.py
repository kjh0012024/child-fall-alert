"""
통합 실행 파일 (팀원 D)
영상/카메라 -> YOLO26-Pose + ByteTrack -> 낙상 분류기(LSTC-MDA) -> 5초 규칙 -> 사람별 상태

사공탁님 handoff_D(11/30 배포 설정)의 judge.DEPLOY / make_detector / LiveJudge 를 그대로 사용.
  - 분류기: LSTC-MDA 3개(deploy/vocc_occ_s0~2.pt) 확률 평균, 또는 규칙(deploy/rule_args.json)이 낙상이면 감지
  - 기준값 0.2 / 5초 안에 일어나면 경미한 낙상, 5초 넘게 누우면 낙상, 판단 불가면 확인 요청
이 파일이 추가하는 것:
  1) 앱용 프레임별 출력 (frames.jsonl): 매 프레임 사람별 ID + 관절(0~1 좌표) + 현재 상태 + 알림 방식 + 점수
  2) 낙상 이벤트 기록 (events.jsonl): judge.Alarms 를 거친 결과 (반복 알림은 걸러짐)
     상태/라벨은 사공탁님 앱 처리 표(12/1) 기준:
       normal 정상 / fall_suspected 확인 표시(화면) / light_fall 경미한 낙상(기록)
       dangerous_fall 낙상(소리) / not_lying 의심 기록(기록) / check 확인 요청(화면)
  3) 단계별 처리 시간 (timing.csv): 포즈+추적 / 판정 / 전체 (다령님 측정용)

사용 예
  python run_pipeline.py --source test.mp4 --handoff /content/drive/MyDrive/deliverables/handoff_D --out results/test
  python run_pipeline.py --source 0 ...        # 카메라 (로컬 PC에서만)
"""
import argparse, csv, datetime as dt, json, os, sys, time
from pathlib import Path
import numpy as np

# 앱 처리 기준 (사공탁님 표, 12/1): 앱이 받는 값 -> 화면 표시 / 알림 방식
KO = {"normal": "정상", "fall_suspected": "확인 표시", "light_fall": "경미한 낙상",
      "dangerous_fall": "낙상", "not_lying": "의심 기록", "check": "확인 요청"}
ALERT = {"normal": None, "fall_suspected": "화면", "light_fall": "기록",
         "dangerous_fall": "소리", "not_lying": "기록", "check": "화면"}
SHOW_SUSPECT = 3.0   # 낙상 의심(확인 표시)을 화면에 유지할 시간(초)

# ID 끊김 처리 (팀원 D)
TRACK_BUFFER_SEC = 3.0   # ByteTrack 이 사람을 놓쳐도 같은 ID 를 기억하는 시간 (기본 약 1초 -> 3초)
LINK_SEC = 3.0           # 사라진 사람이 이 시간 안에
LINK_DIST = 1.0          #   (마지막 박스 높이 × 이 값) 거리 안에서 새 ID 로 나타나면 같은 사람으로 이어 붙임
LOST_SEC = 10.0      # 이 시간 동안 안 보이면 그 사람 추적 종료
SHOW_LIGHT = 5.0     # 경미한 낙상 표시를 유지할 시간(초)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True, help="영상 파일 경로 또는 카메라 번호(0)")
    p.add_argument("--handoff", required=True, help="handoff_D 폴더 경로")
    p.add_argument("--weights", nargs="+", default=None, help="분류기 가중치 (기본: judge.DEPLOY 의 3개)")
    p.add_argument("--or_rule", default=None, help="규칙 설정 json (기본: judge.DEPLOY), 끄려면 none")
    p.add_argument("--pose", default="yolo26s-pose.pt", help="포즈 모델 (이름만 쓰면 자동 다운로드)")
    p.add_argument("--thr", type=float, default=None, help="낙상 확률 기준값 (기본: judge.DEPLOY = 0.2)")
    p.add_argument("--device", default=None, help="cuda / cpu / mps (기본: 자동)")
    p.add_argument("--target_fps", type=float, default=None, help="이 fps로 프레임을 건너뛰어 처리 (예: 15)")
    p.add_argument("--no_link", action="store_true", help="ID 이어 붙이기 끄기 (비교 실험용)")
    p.add_argument("--out", default="results/run")
    a = p.parse_args()

    hd = Path(a.handoff).resolve()
    sys.path.insert(0, str(hd / "scripts"))
    os.environ.setdefault("LSTC_MDA_DIR", "/content/LSTC-MDA")
    import cv2
    from ultralytics import YOLO
    from judge import DEPLOY, LiveJudge, make_detector, Alarms

    weights = [str(hd / w) for w in (a.weights or DEPLOY["weights"])]
    rule = a.or_rule if a.or_rule is not None else DEPLOY["or_rule"]
    rule = None if str(rule).lower() in ("", "none") else str(hd / rule)
    thr = a.thr if a.thr is not None else DEPLOY["thr"]
    win, detector = make_detector(weights, or_rule=rule)
    print(f"분류기 {len(weights)}개 평균 / 규칙 {'사용' if rule else '안 씀'} / 기준값 {thr} / 창 {win}초")
    pose = YOLO(a.pose)

    # ByteTrack 설정: track_buffer 를 영상 fps 기준 TRACK_BUFFER_SEC 로 늘림
    import yaml
    from ultralytics.utils import ROOT as UL_ROOT

    camera = a.source.isdigit()
    cap = cv2.VideoCapture(int(a.source) if camera else a.source)
    assert cap.isOpened(), f"열 수 없음: {a.source}"
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    step = max(1, round(src_fps / a.target_fps)) if a.target_fps else 1
    tcfg = yaml.safe_load(open(UL_ROOT / "cfg/trackers/bytetrack.yaml"))
    tcfg["track_buffer"] = int(round(TRACK_BUFFER_SEC * src_fps / step))
    tracker_yaml = str(Path(a.out) / "bytetrack_d.yaml")
    Path(a.out).mkdir(parents=True, exist_ok=True)
    yaml.safe_dump(tcfg, open(tracker_yaml, "w"))
    alias, n_linked = {}, 0      # ByteTrack 새 ID -> 이어 붙인 원래 ID

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    f_frames = open(out / "frames.jsonl", "w", encoding="utf-8")
    f_events = open(out / "events.jsonl", "w", encoding="utf-8")
    f_time = open(out / "timing.csv", "w", newline="")
    tw = csv.writer(f_time); tw.writerow(["frame", "people", "pose_track_ms", "judge_ms", "total_ms"])

    people = {}   # id -> dict(judge, last_seen, state, state_until)
    n, start = -1, time.monotonic()

    def write_event(tid, e, now):
        label = e["label"]
        line = {"time": dt.datetime.now().isoformat(timespec="seconds"), "video_s": round(now, 2),
                "track_id": tid, "label": label, "label_ko": KO.get(label, label), "alert": ALERT.get(label),
                "level": e.get("level"), "score": e.get("score"),
                **{k: e.get(k) for k in ("detected_s", "lying_s", "rise_s")}}
        f_events.write(json.dumps(line, ensure_ascii=False) + "\n"); f_events.flush()
        print(json.dumps(line, ensure_ascii=False), flush=True)

    def apply_suspects(tid, now):
        """LiveJudge 가 새로 낙상 의심으로 본 구간 -> Alarms.suspect -> fall_suspected (반복은 Alarms 가 걸러냄)"""
        person = people[tid]; j = person["judge"]
        for t_end, p, gone in j.suspects[person["n_suspects"]:]:
            ev = person["alarms"].suspect(t_end, p, gone)
            if ev:
                write_event(tid, ev, now)
                if person["state"] == "normal":
                    person["state"], person["state_until"] = "fall_suspected", now + SHOW_SUSPECT
        person["n_suspects"] = len(j.suspects)

    def apply_events(tid, events, now):
        """5초 판정 결과 -> Alarms.judged (낙상/확인 요청/경미/의심 기록 구분, 같은 누움 반복 방지)"""
        for e in events:
            e = people[tid]["alarms"].judged(e)
            write_event(tid, e, now)
            if e.get("level") == "info" and e["label"] == "dangerous_fall":
                continue                                   # 같은 누움 사건의 반복: 상태는 그대로
            person = people[tid]
            person["state"] = e["label"]
            person["event_time"] = now
            person["state_until"] = now + SHOW_LIGHT if e["label"] in ("light_fall", "not_lying") else float("inf")

    def current_state(person, now):
        j = person["judge"]
        st = person["state"]
        if st in ("dangerous_fall", "check"):
            # 낙상/확인 요청은 다시 일어설 때까지 유지
            if j.down is None and j.pending is None and now > person.get("event_time", now) + SHOW_LIGHT:
                st = person["state"] = "normal"
        elif st in ("light_fall", "not_lying", "fall_suspected") and now > person["state_until"]:
            st = person["state"] = "normal"
        if st == "normal" and j.pending is not None:
            return "fall_suspected"      # 분류기가 낙상을 의심했고 5초 규칙으로 지켜보는 중
        return st

    try:
        while True:
            ok, frame = cap.read()
            if not ok: break
            n += 1
            if n % step: continue
            now = time.monotonic() - start if camera else n / src_fps
            t0 = time.perf_counter()
            r = pose.track(frame, persist=True, tracker=tracker_yaml, device=a.device, verbose=False)[0]
            t1 = time.perf_counter()

            seen, boxes = {}, {}
            if r.boxes is not None and r.boxes.id is not None:
                for raw, kp, bx in zip(r.boxes.id.int().tolist(), r.keypoints.data.cpu().numpy(),
                                       r.boxes.xywh.cpu().numpy()):
                    if raw not in alias and raw not in people and not a.no_link:
                        # 새 ID: 최근에 사라진 사람이 가까운 곳에 있었으면 같은 사람으로 이어 붙임
                        cands = [(np.linalg.norm(bx[:2] - pp["box"][:2]), oid) for oid, pp in people.items()
                                 if "box" in pp and pp["last_seen"] < now and now - pp["last_seen"] <= LINK_SEC
                                 and oid not in boxes]
                        cands = [c for c in cands if c[0] <= LINK_DIST * people[c[1]]["box"][3]]
                        if cands:
                            alias[raw] = min(cands)[1]; n_linked += 1
                            print(f"[ID 이어 붙임] {raw} -> {alias[raw]} ({now:.2f}초)", flush=True)
                    tid = alias.get(raw, raw)
                    if tid in seen: continue               # 같은 사람이 두 번 잡히면 첫 번째만 사용
                    seen[tid], boxes[tid] = kp, bx
            for tid in seen:
                if tid not in people:
                    people[tid] = dict(judge=LiveJudge(detector, win, thr=thr),
                                       alarms=Alarms(DEPLOY.get("emergency"), DEPLOY.get("cooldown", 10.0)),
                                       last_seen=now, state="normal", state_until=0.0, score=0.0, n_suspects=0)
            for tid, person in list(people.items()):
                if tid in seen: person["last_seen"], person["box"] = now, boxes[tid]
                n_scored = person["judge"].scored
                events = person["judge"].add(now, seen.get(tid, np.zeros((17, 3), np.float32)))
                if person["judge"].scored > n_scored:      # 이번 프레임에 이 사람의 3초 구간 점수가 새로 나옴
                    person["score"] = float(getattr(detector, "model_p", 0.0))
                apply_suspects(tid, now)
                apply_events(tid, events, now)
                if now - person["last_seen"] > LOST_SEC:
                    apply_events(tid, person["judge"].close(), now); del people[tid]
            t2 = time.perf_counter()

            persons = []
            for tid, kp in seen.items():
                kp01 = kp.copy(); kp01[:, 0] /= W; kp01[:, 1] /= H
                st = current_state(people[tid], now) if tid in people else "normal"
                score = round(people[tid]["score"], 3) if tid in people else 0.0
                persons.append({"id": tid, "keypoints": np.round(kp01, 4).tolist(),
                                "state": st, "state_ko": KO[st], "alert": ALERT[st], "score": score})
            f_frames.write(json.dumps({"video_s": round(now, 3), "frame": n, "persons": persons},
                                      ensure_ascii=False) + "\n")
            t3 = time.perf_counter()
            tw.writerow([n, len(seen), round((t1 - t0) * 1000, 2), round((t2 - t1) * 1000, 2),
                         round((t3 - t0) * 1000, 2)])
    finally:
        for tid, person in list(people.items()): apply_events(tid, person["judge"].close(), n / src_fps)
        cap.release(); f_frames.close(); f_events.close(); f_time.close()

    import pandas as pd
    tm = pd.read_csv(out / "timing.csv")
    if len(tm):
        summary = tm[["pose_track_ms", "judge_ms", "total_ms"]].mean().round(2)
        print("\n[평균 처리 시간 ms]"); print(summary.to_string())
        print(f"처리 가능 속도: {1000 / summary['total_ms']:.1f} fps  (처리한 프레임 {len(tm)}개)")
    print(f"ID 이어 붙인 횟수: {n_linked}" + ("  (이어 붙이기 꺼짐)" if a.no_link else ""))
    print(f"결과 저장: {out}/frames.jsonl, events.jsonl, timing.csv")


if __name__ == "__main__":
    main()
