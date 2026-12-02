# 유치원 아동 낙상 감지: 스켈레톤 분류기 학습·평가

대상은 7세 이하 아동이고, 고정 카메라 1대를 가정합니다.
파이프라인은 **YOLO26s-Pose → ByteTrack → 스켈레톤 분류기(LSTC-MDA 3개 평균) + 규칙 → 주의/비상 알람**입니다.
이 저장소에는 모델 학습·평가 코드가 들어 있습니다. **교사의 관찰을 대신하지 않는 보조 알림 시제품**이고, 실제 아동의 낙상은 검증하지 못했습니다.

## 결과 요약 (고정한 test 세트, 1회 평가)
- 낙상 놓침: 402건 중 **16건** (이전 모델 43건)
- 대가: 실제 아동의 정상 동작에서 알람 비율이 5.1% → 17.1%로 늘었습니다.
- 자세한 조건과 한계: [`docs/REPORT_C.md`](docs/REPORT_C.md), [`docs/test_results.md`](docs/test_results.md)
- 채택 기준(실험 전에 작성): [`docs/criteria.md`](docs/criteria.md)

## 알람 기준
| 단계 | 조건 |
|---|---|
| 주의(화면 표시) | 낙상 점수 0.2 초과 또는 규칙이 낙상으로 판단, 감지 즉시 |
| 비상(소리) | 낙상 감지 후 누운 순간부터 5초 경과 |
| 경미한 낙상(기록) | 누운 뒤 5초 안에 일어남 |
| 정상 | 기록 없음 |

---

# Mac에서 실행하기 (처음부터)

Apple Silicon Mac(M1 이상) 기준입니다. 아래는 터미널에서 순서대로 실행합니다.

## 1. 준비물 설치
**Homebrew** (이미 있으면 건너뜀):
```bash
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
```
**Python 3.12와 git:**
```bash
brew install python@3.12 git
python3.12 --version        # Python 3.12.x 가 나오면 됩니다
```
> Mac에는 `python` 명령이 없고 `python3`만 있는 경우가 많습니다. 아래에서는 가상환경 안의 `python`을 씁니다.

## 2. 저장소 받기
```bash
git clone <이 저장소 주소> CV
cd CV
```

## 3. 가상환경 만들고 라이브러리 설치
```bash
python3.12 -m venv .venv
source .venv/bin/activate          # 프롬프트 앞에 (.venv)가 보이면 성공
pip install --upgrade pip
pip install -r requirements.txt
```
- 터미널을 새로 열 때마다 `cd CV && source .venv/bin/activate`를 다시 실행합니다.
- `ModuleNotFoundError: No module named 'cv2'`가 나오면 가상환경을 켜지 않은 것입니다.
- PyTorch가 Apple GPU(MPS)를 자동으로 씁니다. 별도 설치는 필요 없습니다.

## 4. LSTC-MDA 분류기 코드 받기
분류기 구조 코드는 이 저장소에 없고 별도 저장소를 받아야 합니다. 개발에 쓴 버전은 commit `67beac6`입니다.
```bash
git clone https://github.com/xiaobaoxia/LSTC-MDA ~/LSTC-MDA
git -C ~/LSTC-MDA checkout 67beac6
export LSTC_MDA_DIR=$HOME/LSTC-MDA
```
`export`는 터미널을 새로 열면 사라집니다. 계속 쓰려면 아래 한 줄을 `~/.zshrc`에 추가하세요.
```bash
echo 'export LSTC_MDA_DIR=$HOME/LSTC-MDA' >> ~/.zshrc
```

## 5. 설치 확인 (데이터 없이 실행됨)
```bash
python scripts/test_all.py
```
오류 없이 끝나면 설치가 된 것입니다.

## 6. 모델 파일 놓기
저장소에는 가중치가 없습니다(용량, 라이선스). 팀에서 받아 아래 위치에 두세요.
| 파일 | 위치 |
|---|---|
| 분류기 3개 | `deploy/vocc_occ_s0.pt`, `deploy/vocc_occ_s1.pt`, `deploy/vocc_occ_s2.pt` |
| 포즈 모델 | `yolo26s-pose.pt` (저장소 최상위) |

## 7. 카메라 또는 영상으로 실행
```bash
# Mac 카메라 (처음 한 번 터미널의 카메라 접근을 허용해야 합니다)
python scripts/live.py --source 0 --show

# 영상 파일
python scripts/live.py --source 영상.mp4 --out events.jsonl --show
```
- `q`를 누르면 종료합니다.
- 아이폰 연속성 카메라는 번호가 `1`이나 `2`일 수 있습니다: `--source 1`
- 휴대폰을 IP 카메라 앱으로 쓸 때: `--source "http://폰주소:8080/video"` (앱에 표시된 주소 그대로)
- 카메라 권한: 시스템 설정 → 개인정보 보호 및 보안 → 카메라 → 터미널 켜기

화면에는 스켈레톤과 사람 번호가 그려지고, 알람은 `events.jsonl`에 한 줄씩 기록됩니다.
```json
{"time": "...", "video_s": 46.1, "track_id": 1, "level": "caution", "level_ko": "주의", "label": "fall_suspected", "score": 0.904}
```
`level`은 `caution`(주의) / `emergency`(비상) / `info`(기록)이고, 줄이 없으면 정상입니다.

### 자주 나는 오류
| 증상 | 해결 |
|---|---|
| `zsh: command not found: python` | 가상환경을 켜세요(`source .venv/bin/activate`) |
| `No module named 'cv2'` | 가상환경을 켜고 `pip install -r requirements.txt` |
| `cannot open ... camera` | 카메라 권한 허용, `--source` 번호를 0, 1, 2로 바꿔 보기 |
| LSTC 관련 import 오류 | 4단계의 `LSTC_MDA_DIR`이 설정됐는지 `echo $LSTC_MDA_DIR`로 확인 |

---

# 학습과 평가

데이터는 저장소에 없습니다. 형식과 출처는 [`DATA_AND_LICENSES.md`](DATA_AND_LICENSES.md)를 보세요.
스크립트는 원래 폴더 구조(저장소 최상위 기준 상대 경로)를 전제로 하므로 데이터 폴더를 같은 이름으로 만들어야 합니다.

```bash
python scripts/check_sample.py DATA                                         # 데이터 형식 검사
python scripts/train_cls.py DATA --model lstc --binary --win 3 --out runs/lstc_example
python scripts/rule_baseline.py DATA --out runs/rule                        # 규칙 기준선
python scripts/results.py runs                                              # 결과표
```
- **LSTC-MDA 학습은 Mac GPU(MPS)에서 되지 않습니다**(역전파 오류). CUDA GPU(서버, Colab)나 CPU에서 하세요. 추론은 Mac에서 됩니다.
- 최종 test 평가: `python scripts/test_eval.py` (test 묶음과 학습된 가중치 필요, 한 번만 실행하도록 설계)
- Colab: `colab_example.ipynb`, `notebooks/*.ipynb`

## 폴더 구성
| 위치 | 내용 |
|---|---|
| `scripts/train_cls.py`, `skel.py`, `models.py` | 분류기 학습, 입력 형식, 모델 |
| `scripts/judge.py`, `live.py` | 배포 설정(`DEPLOY`), 알람, 카메라 실행 |
| `scripts/rule_baseline.py` | 규칙(몸통 기울기 + 골반 하강) |
| `scripts/eval_all.py`, `test_eval.py`, `final_pick.py` 등 | 평가 |
| `scripts/prep_*.py`, `build_mix.py`, `reextract_yolo.py` | 데이터 준비 |
| `deploy/rule_args.json` | 규칙 임계값 |
| `docs/` | 보고서, 평가 결과, 채택 기준 |

## 라이선스와 데이터
성인 낙상(UP-Fall), 합성 아동 낙상(OmniFall, **비상업용 CC BY-NC**), 실제 아동(GigaDB, 정상 동작만)을 썼습니다.
저장소에는 데이터와 가중치가 없습니다. 자세한 내용은 [`DATA_AND_LICENSES.md`](DATA_AND_LICENSES.md).
