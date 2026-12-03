# 판정 · 통합 파트 (팀원 D: 진유민)

영상(또는 카메라) → 포즈 추정 → 사람별 추적 → 낙상 분류기 → 5초 판정 → 앱 출력까지 이어 주는 통합 코드입니다.
분류기와 판정 로직(`judge.py`)은 사공탁님(팀원 C) `handoff_D`를 그대로 불러와 씁니다.

## 파일
| 파일 | 내용 |
|---|---|
| `run_pipeline.py` | 통합 실행 파일. 영상/카메라 → YOLO26s-Pose + ByteTrack → 판정 → 앱용 출력 + 처리 시간 기록 |
| `skeleton_utils.py` | 관절 정규화(첫 프레임 골반 기준, 뼈 길이 합으로 키 계산)·가려진 관절 보간·키 추적(`HeightTracker`) |
| `notebooks/01_pose_preprocess.ipynb` | 영웅님 02번 관절 데이터 보간·정규화, 형식 확인 |
| `notebooks/02_run_pipeline_colab.ipynb` | Colab에서 통합 실행 (테스트 영상 생성 포함) |

## 판정 기준 (팀 확정)
- 분류기: LSTC-MDA 3개 확률 평균 **또는** 규칙 기반이 낙상이면 감지, 기준값 0.2
- 넘어진 뒤 누운 순간부터 **5초 안에 일어나면 경미한 낙상**, **5초 넘게 누워 있으면 낙상**, 판단할 수 없으면 확인 요청

## 실행
```bash
pip install -U ultralytics timm lap
git clone https://github.com/xiaobaoxia/LSTC-MDA && git -C LSTC-MDA checkout 67beac6
export LSTC_MDA_DIR=$PWD/LSTC-MDA

python run_pipeline.py --source 영상.mp4 --handoff handoff_D --target_fps 15 --out results/test
python run_pipeline.py --source 0 --handoff handoff_D --device mps --out results/live   # 맥 카메라
```
`handoff_D`(모델 가중치·사공탁님 코드)는 용량·담당 문제로 이 저장소에 넣지 않았습니다. 팀 드라이브의 `handoff_D_share.zip`을 풀어서 쓰세요.

주요 옵션: `--thr`(기준값, 기본 0.2) / `--weights`, `--or_rule`(모델·규칙 교체) / `--no_link`(ID 이어 붙이기 끄기, 비교용)

## 출력 (앱 처리 기준: 사공탁님 표 12/1)
- `frames.jsonl` — 프레임마다 한 줄
  ```json
  {"video_s": 12.4, "frame": 240, "persons": [{"id": 1, "keypoints": [[x, y, conf], ...17개], "state": "dangerous_fall", "state_ko": "낙상", "alert": "소리", "score": 0.83}]}
  ```
  좌표 x, y는 0~1. `state` / `alert`:

  | state | 화면 | alert |
  |---|---|---|
  | normal | 정상 | – |
  | fall_suspected | 확인 표시 | 화면 |
  | light_fall | 경미한 낙상 | 기록 |
  | dangerous_fall | 낙상 | 소리 |
  | not_lying | 의심 기록 | 기록 |
  | check | 확인 요청 | 화면 |
- `events.jsonl` — 알림이 생길 때만 한 줄 (같은 사건의 반복은 `judge.Alarms`가 걸러냄)
- `timing.csv` — 프레임별 포즈+추적 / 판정 / 전체 처리 시간(ms), 끝에 평균과 처리 가능 fps 출력

## ID 끊김 처리
- ByteTrack이 사람을 놓쳐도 같은 ID를 3초 동안 유지 (`TRACK_BUFFER_SEC`)
- 그래도 새 ID가 생기면, 3초 안에 사라진 사람이 박스 높이 1배 거리 안에 있었으면 같은 사람으로 이어 붙임 (`LINK_SEC`, `LINK_DIST`)
- UP-Fall S5A5T1 테스트: 1.54초에 끊긴 ID 3 → 2로 연결

## 테스트 결과 및 한계
- 영웅님 02번 15개(정상 9, 경미한 낙상 6): 이전 단일 모델로 12/15. 틀린 3개 중 2개(edf_s1, s5)는 6.2초/6.0초 누웠다 일어나 팀 기준(5초)으로 낙상이 맞음
- UP-Fall S5A5T1(뒤로 누웠다 1초 만에 앉음): 확인 표시 → 의심 기록. **카메라 쪽으로 눕는 자세는 몸통이 기울어 보이지 않아 "누움"을 알아보지 못함** (judge.posture의 알려진 한계)
- Colab CPU 기준 처리 속도는 약 2fps (포즈 추정이 대부분). 목표 15fps는 GPU/Jetson 기준으로 측정 예정
- 실시간 앱 연동은 현재 파일 출력 방식. 실시간은 같은 형식을 WebSocket으로 보내도록 확장 예정
