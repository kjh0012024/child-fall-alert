| model | parameters (M) | ONNX size (MB) | ms, 1 thread | ms, 4 threads | ONNX vs PyTorch |
|---|---|---|---|---|---|
| lstc_yolo_s0 | 4.34 | 23.61 | 61.6 | 24.5 | max logit diff 8.3e-07 on 15 clips |
| lstc_vocc_occ_s2 | 4.34 | 23.61 | 61.6 | 25.2 | max logit diff 9.5e-07 on 15 clips |

CPU: arm64 (Darwin), onnxruntime 1.31.1, median of 100 runs, input (1,3,64,17,1).
Normalisation (skel.to_input) runs outside the ONNX file and is not timed.
