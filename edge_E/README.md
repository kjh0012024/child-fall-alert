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

1. [분류기 측정 노트북](notebooks/분류기_변환_측정.ipynb)을 Colab T4에서 연다. 설치 셀 실행 후 세션을 다시 시작한다. ONNX 3개와 인계 폴더의 `real_windows.npy`를 올리면 실제 입력 비교를 수행한다. 별도 `sample_input.npy`와 `expected_*.npy`가 있어야 기대 출력 비교도 수행한다. [팀 인계 폴더](https://drive.google.com/drive/folders/1QRtI6wgfR5h4SXBH1AkZkCJFWpZDRHKg)
2. [통합 측정 노트북](notebooks/통합파이프라인_측정.ipynb)은 [run_pipeline.py](../judge_D/run_pipeline.py), 팀 D의 `handoff_D_share.zip`, ONNX 3개와 시험 영상을 입력받는다. T4에서 원본과 TensorRT 구성을 차례로 실행하고 프레임 처리시간과 이벤트를 비교한다. 앱에서 소비하는 출력은 [팀 D의 설명](../judge_D/README.md)을 따른다.
3. [분류기별 결과](results/분류기_결과_1202.csv)와 [앙상블 결과](results/배포설정_결과.csv)를 대조한다. 실제 335구간에서 평균 확률이 0.2를 넘은 구간은 ONNX FP32와 TensorRT FP32가 동일한 58개였다. FP16은 45개였고 일부 모델 출력에서 NaN 또는 inf가 발생했다. 이 집계는 규칙 판정을 제외하며 겹치는 입력 구간을 센다.

## 앱 성능 시험에서 사용할 기준

[통합 결과](results/통합파이프라인_결과.csv)에서 첫 10개 처리 프레임을 제외한 70개의 전체 처리시간 p95는 601.85ms에서 39.74ms로 줄었다. 최종 구성의 최대값은 85.43ms로 15fps 예산인 66.67ms를 넘었다. 비교에는 분류기를 CPU에서 GPU로 옮긴 효과도 포함된다. 이 값의 측정 장치는 Colab T4이며 스마트폰과 Jetson에서는 별도 측정이 필요하다.

시험 영상에는 같은 사람의 깊이 영상과 컬러 영상이 나란히 들어 있다. 두 추적 ID의 이벤트가 원본과 최종 구성에서 일치했다. 실제 다인 추적은 서로 다른 두 사람이 등장하는 영상으로 검증하고, 앱에서는 프레임 처리시간과 사용자에게 알림이 도달하는 시간도 각각 측정한다.
