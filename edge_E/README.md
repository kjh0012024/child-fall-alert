# 앱 연동용 추론 모델과 T4 측정 자료

팀원 E의 2026-12-04 인계 자료다. NVIDIA GPU에서 포즈는 YOLO26s-Pose TensorRT FP16, 분류기는 LSTC 3개 TensorRT FP32를 사용했다. 스마트폰에서 실행할 위치와 전송 방식은 [앱 연동 명세](../docs/integration.md)에 따라 기기 시험 후 결정한다.

## 모델 준비

팀 Drive에서 세 파일을 내려받아 아래 SHA-256과 대조한다. 파일당 크기는 23,580,900바이트다. 모델 한 개는 사람 한 명의 정규화된 관절 구간을 float32 배열 `[1, 3, 64, 17, 1]`로 받아 두 클래스의 logits를 출력한다. 각 모델 출력에 softmax를 적용한 뒤 클래스 1의 확률을 평균한다. 통합 판정은 이 값과 규칙 판정을 함께 사용한다.

| 파일 | SHA-256 |
| --- | --- |
| [lstc_vocc_occ_s0_fixed.onnx](https://drive.google.com/file/d/1Wfs4r1TPRLQC_wCRwNn1DcvJnJfCklsN/view) | `b1ab6a1ebc47a8a53f2ebe4208816b58d53f8179748345553c11fe9d200ef792` |
| [lstc_vocc_occ_s1_fixed.onnx](https://drive.google.com/file/d/1kz37eb2_yP6asXzWEJ6PSV8zFebC-iyZ/view) | `481d98d7a7b9f2f020e93d3c17b93537fa20fbfe4f11ab67113b650805a51c6f` |
| [lstc_vocc_occ_s2_fixed.onnx](https://drive.google.com/file/d/1_BLZy_g-ZvHXytr-xACuSiPrwmX2gG2l/view) | `4863bb6bf85e01d01d0cbd5c65be2f127c03db24326f1d4597617da4a7811ac4` |

## 실행과 비교

포즈 모델부터 비교하려면 [포즈 양자화 노트북](notebooks/yolo26_pose_양자화측정_v2.ipynb)과 [n/s/m 측정 결과](results/실험_결과_v2.csv)를 사용한다. YOLO26s의 TensorRT FP16은 T4에서 평균 5.55ms, 원본 검출과의 매칭률 100%, 평균 관절 위치 차이 0.14px였다. INT8에서는 각각 4.67ms, 99.6%, 1.21px였다. 이 비교는 원본 모델 출력에 대한 일치도를 측정한다. 재실행에는 노트북 첫 셀에 명시한 UP-Fall 보정·시험 ZIP 6개를 별도로 준비해야 한다.

1. [분류기 측정 노트북](notebooks/분류기_변환_측정.ipynb)을 Colab T4에서 연다. 설치 셀 실행 후 세션을 다시 시작한다. ONNX 3개와 인계 폴더의 `real_windows.npy`를 올리면 실제 입력 비교를 수행한다. 별도 `sample_input.npy`와 `expected_*.npy`가 있어야 기대 출력 비교도 수행한다. [팀 인계 폴더](https://drive.google.com/drive/folders/1QRtI6wgfR5h4SXBH1AkZkCJFWpZDRHKg)
2. [통합 측정 노트북](notebooks/통합파이프라인_측정.ipynb)은 [run_pipeline.py](../judge_D/run_pipeline.py), 팀 D의 `handoff_D_share.zip`, ONNX 3개와 시험 영상을 입력받는다. T4에서 원본과 TensorRT 구성을 차례로 실행하고 프레임 처리시간과 이벤트를 비교한다. 앱에서 소비하는 출력은 [팀 D의 설명](../judge_D/README.md)을 따른다.
3. [분류기별 결과](results/분류기_결과_1202.csv)와 [앙상블 결과](results/배포설정_결과.csv)를 대조한다. 실제 335구간에서 평균 확률이 0.2를 넘은 구간은 ONNX FP32와 TensorRT FP32가 동일한 58개였다. FP16은 45개였고 일부 모델 출력에서 NaN 또는 inf가 발생했다. 이 집계는 규칙 판정을 제외하며 겹치는 입력 구간을 센다.

## 앱 성능 시험에서 사용할 기준

| 개발 작업 | 사용할 자료와 확인할 값 |
| --- | --- |
| 분류기 입력 대조 | [실제 입력 배열](https://drive.google.com/file/d/1A-LHvWqUlRsgYmASTeBfDuXt1b1MpJAL/view)과 [클립·시작 시각 목록](https://drive.google.com/file/d/1mdqIyt3rVBvAJ1UvtSy_blT3ziPliNw8/view)의 같은 행을 연결한다. 15클립에서 3초씩 0.5초 간격으로 추출한 335구간이다. |
| 통합 이벤트 비교 | [시험 영상](https://drive.google.com/file/d/1ZBgtFWowMSxew6Kty5Vv4JiBViJJvVn2/view)으로 통합 노트북을 실행한 뒤 전체 처리시간과 ID별 이벤트를 통합 결과 CSV와 대조한다. |
| 앱의 프레임·이벤트 입력부 시험 | [팀 D의 run_test](https://drive.google.com/drive/folders/1cYTnV35KtRebitimMMS7zf3LmVaj0qmy)에 있는 `frames.jsonl`과 `events.jsonl`을 함께 사용한다. 이 폴더는 별도 실행의 출력이며 위 T4 시험 영상과의 대응은 확인되지 않았다. |

세 노트북은 서로 독립된 실험이다. 포즈 재측정에 필요한 ZIP 6개, 분류기 기대값 대조용 배열, 통합 실행용 `handoff_D_share.zip`은 E 폴더 밖의 준비물이다. 통합 경로는 TensorRT를 사용할 때도 팀 D 패키지의 체크포인트에서 정규화 설정을 읽는다. 모델 갱신 시에는 [팀 E 원본 README](https://docs.google.com/document/d/1G5Gv6cXRd7C0O3ETGXinPTUOt0MH5y84/edit)의 ONNX 연산 변환 절차를 참고한다.

[통합 결과](results/통합파이프라인_결과.csv)에서 첫 10개 처리 프레임을 제외한 70개의 전체 처리시간 p95는 601.85ms에서 39.74ms로 줄었다. 최종 구성의 최대값은 85.43ms로 15fps 예산인 66.67ms를 넘었다. 비교에는 분류기를 CPU에서 GPU로 옮긴 효과도 포함된다. 이 값의 측정 장치는 Colab T4이며 스마트폰과 Jetson에서는 별도 측정이 필요하다.

시험 영상에는 같은 사람의 깊이 영상과 컬러 영상이 나란히 들어 있다. 두 추적 ID의 이벤트가 원본과 최종 구성에서 일치했다. 실제 다인 추적은 서로 다른 두 사람이 등장하는 영상으로 검증하고, 앱에서는 프레임 처리시간과 사용자에게 알림이 도달하는 시간도 각각 측정한다.
