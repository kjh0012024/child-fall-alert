# Wide5 발표용 GPU 연결

같은 소스 버전에서 빌드한 디버그 APK와 pc_server/server.py를 사용한다. 기존 설치 폴더를 재사용할 때도 서버 파일을 갱신한다. 학교 GPU에서 원래 포즈 모델과 낙상 분류기 3개를 실행한다. 앱의 카메라, 경보음, 기록, 관리자 확인은 기존 방식대로 동작한다. 아래 대문자 자리표시자는 학교에서 받은 실제 값으로 바꾼다.

## 1. 학교 계정과 공유 저장소 준비

안내서 7~9쪽의 로그인 절차, 18~20쪽의 NAS 전송 절차를 사용한다. 7쪽의 포트 본문과 예시, 7쪽과 27쪽의 로그인 IP 표기가 서로 달라 최신 접속 주소와 포트는 학교 안내를 따른다. 현재 계정이 읽고 쓸 수 있고 GPU 노드에도 마운트된 공유 폴더를 사용한다. 노드의 로컬 임시 디스크에는 모델을 설치할 필요가 없다.

저장소 루트에서 현재 서버 코드와 모델을 묶는다. 아래 파일은 발표용 서버에 필요한 입력이다.

```powershell
tar.exe -a -cf wide5-school-gpu.zip pc_server/server.py pc_server/requirements-cuda.txt android/app/src/main/assets/models android/app/src/main/python C/scripts/skel.py C/scripts/judge.py C/scripts/window_rule.py C/deploy/rule_args.json
```

로컬 PC에서 ZIP을 전송한다. 아래의 NAS_PORT는 숫자, SHARED_DIR은 계정의 실제 공유 경로다.

```bash
scp -P NAS_PORT wide5-school-gpu.zip USER@NAS_HOST:SHARED_DIR/
ssh -p LOGIN_PORT USER@LOGIN_HOST
```

## 2. GPU 한 개 할당

안내서 8~9쪽과 14~15쪽 기준으로 파티션과 작업 현황을 확인한다. p02는 안내서의 예시이므로 실제 권한이 있는 파티션으로 바꾼다.

```bash
sinfo
squeue -u "$USER"
sacctmgr show assoc format=User,Partition where user="$USER"
srun --gres=gpu:1 -p p02 --job-name=wide5-demo --pty bash
hostname
echo "$SLURM_JOB_ID"
nvidia-smi
```

할당된 노드 이름과 작업 번호를 기록한다. 아래 명령은 할당받은 셸에서 실행한다. 학교가 제공하는 Python 3.10 환경 및 NVIDIA 드라이버와 호환되는 CUDA 12.x, cuDNN 9.x 라이브러리를 사용한다. 모듈 이름은 학교 환경에서 확인한다. nvidia-smi의 CUDA 표시는 드라이버가 지원하는 버전이며 cuDNN 설치 여부는 별도로 확인한다.

## 3. 서버 설치와 GPU 실행 확인

```bash
cd SHARED_DIR
unzip wide5-school-gpu.zip -d wide5-gpu-demo
cd wide5-gpu-demo
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r pc_server/requirements-cuda.txt
python pc_server/server.py --device cuda --check
```

압축 해제와 패키지 설치는 최초 한 번이면 된다. 노드의 인터넷 사용이 제한된 경우 학교에서 제공하는 패키지 미러나 동일 Linux/Python 환경용 오프라인 wheel 저장소를 사용한다. GPU 전용 가상환경에는 CPU용 requirements.txt를 함께 설치하지 않는다.

포즈 모델 1줄과 분류 모델 3줄에 각각 **CUDA 실행 확인**이 나오고 **모델 4개 준비 완료 (cuda) · 분류 기준값 통과**가 나오는지 확인한다. 각 세션은 CPU 대체 실행을 금지하고 워밍업에서 관측한 모델 커널 전부가 CUDA에서 실행됐는지 검사한다. CUDA 초기화나 검증 실패 시 GPU 모드는 시작을 중단한다.

## 4. 학교에서 허용하는 경로로 Wide5 연결

**교내 Wi-Fi 또는 학교 VPN에서 GPU 노드로 직접 연결할 때**에는 노드에 할당되어 있고 휴대폰에서 접근할 수 있는 IPv4 주소와 학교가 허용한 포트를 사용한다. 예시는 TCP 8765이다.

```bash
python pc_server/server.py --device cuda --host NODE_IPV4 --port 8765
```

**휴대폰에서 해당 GPU 노드로 SSH 로컬 포워딩이 허용될 때**에는 서버를 루프백 주소로 실행한다.

```bash
python pc_server/server.py --device cuda --host 127.0.0.1 --port 8765
```

Wide5의 SSH 클라이언트에서 할당 노드로 SSH 세션을 열고 로컬 포워딩을 설정한다. 휴대폰의 로컬 주소와 포트는 127.0.0.1:8765, SSH 연결 대상은 GPU 노드, 원격 목적지도 127.0.0.1:8765이다. SSH 접속 포트는 학교 지정값이다. OpenSSH를 지원하는 휴대폰 환경에서는 다음과 같다.

```bash
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:8765:127.0.0.1:8765 -p SSH_PORT USER@GPU_NODE
```

이 SSH 세션은 Wide5에서 유지한다. 로그인 서버까지만 연결하면 원격 127.0.0.1은 로그인 서버를 가리킨다. 학교가 점프 호스트를 지정했다면 승인된 경로로 최종 SSH 목적지를 할당 노드로 설정한다. 직접 접속과 포워딩 모두 확인되지 않았다면 먼저 학교 담당자에게 허용 경로를 문의한다.

## 5. 노트북 SSH로 무선 디버깅 없이 촬영

Wide5와 노트북을 같은 Wi-Fi에 둔다. 노트북에서 학교 로그인 노드로 SSH를 열고, 할당된 GPU 노드의 서버 포트를 노트북 루프백에 포워딩한다. 아래의 대문자 자리표시자는 해당 시점의 값으로 바꾼다.

```powershell
ssh -NT -o ExitOnForwardFailure=yes -o ServerAliveInterval=20 -o ServerAliveCountMax=3 -L 127.0.0.1:18766:GPU_NODE:GPU_PORT -p LOGIN_PORT USER@LOGIN_HOST
```

다른 노트북 터미널에서 저장소 루트를 기준으로 실행한다.

```powershell
python pc_server/wide5_relay.py --listen NOTEBOOK_WIFI_IP --phone WIDE5_WIFI_IP --port 18767 --tunnel-port 18766
```

앱에 저장할 연결 문자열의 첫 슬래시 앞부분을 `NOTEBOOK_WIFI_IP:18767`로 바꾼다. 지문과 토큰은 GPU 서버에서 받은 값을 유지한다. 중계기는 지정한 단말 IP에서 온 연결만 노트북의 SSH 터널로 전달한다. TLS는 앱과 GPU 서버 사이에서 유지된다.

최초 페어링 값을 저장한 뒤 무선 디버깅을 끌 수 있다. 촬영 중에는 노트북이 깨어 있고 두 터미널과 GPU 서버가 실행 중이어야 한다. Wi-Fi 주소가 바뀌면 중계기 인자를 갱신하고, 노트북 주소까지 바뀌었을 때는 앱 연결 주소도 갱신한다.

## 6. Wide5 검증과 종료

1. 디버그 APK를 설치한 Wide5를 ADB에 연결한다. Windows에서 프로젝트의 `android` 폴더로 이동해 `.\configure-gpu.ps1`을 실행한다. ADB가 PATH에 없으면 `-Adb 'C:\경로\platform-tools\adb.exe'`를 지정한다. 마스킹된 프롬프트에 현재 서버의 연결 문자열을 입력한다. 터널을 쓰면 호스트와 포트만 휴대폰에서 접근 가능한 터널 입구로 바꾼다. 앱 전용 저장소에 저장되며 서버가 재시작되어 지문과 토큰이 바뀌면 다시 설정한다.
2. 카메라 탭에서 촬영을 시작한다. 권한을 처음 허용한 경우 촬영 시작을 한 번 더 누른다. ‘분석 중’ 표시와 움직임에 따른 관절 갱신을 확인한다.
3. 기록 탭에서 20초 이상 머문 뒤 카메라로 돌아온다. 이 과정을 세 번 반복해 재연결 없이 관절이 갱신되는지 확인한다. 경보가 발생하면 기록의 시각과 확인 상태도 점검한다.
4. 검수가 끝나면 촬영을 종료한다. 학교 GPU 사용을 마친 경우 운영자가 서버와 터널을 종료하고 자신의 할당을 반환한다.
