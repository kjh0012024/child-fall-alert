# Zero missed falls on validation

| model | threshold | clean | legs hidden | strip hidden | mean false alarm |
|---|---|---|---|---|---|
| lstc_mix_s0 + rule | 0.0696 | 55/147 (37%) | 180/318 (57%) | 193/318 (61%) | 52% |
| lstc_mix_occ_s2 | 0.0722 | 67/147 (46%) | 208/318 (65%) | 186/318 (58%) | 56% |
| lstc_mix_occ_s2 + rule | 0.0722 | 68/147 (46%) | 208/318 (65%) | 190/318 (60%) | 57% |
| lstc_mix ensemble + rule | 0.0593 | 76/147 (52%) | 251/318 (79%) | 235/318 (74%) | 68% |
| lstc_vocc_occ_s1 + rule | 0.0639 | 81/147 (55%) | 243/318 (76%) | 236/318 (74%) | 69% |
| lstc_yolo_s0 + rule | 0.0862 | 81/147 (55%) | 262/318 (82%) | 242/318 (76%) | 71% |
| lstc_adult_occ_s2 | 0.0557 | 80/147 (54%) | 280/318 (88%) | 228/318 (72%) | 71% |
| lstc_adult_occ_s2 + rule | 0.0599 | 80/147 (54%) | 280/318 (88%) | 233/318 (73%) | 72% |
| current model | 0.0715 | 99/147 (67%) | 288/318 (91%) | 283/318 (89%) | 82% |

## Carry-over: threshold set on half of the fall videos, tested on the other half (1000 splits)

| model | misses on the unseen half (mean) | splits with at least one miss |
|---|---|---|
| lstc_mix_s0 + rule | 1.21 of about 133 | 48% |
| lstc_mix_occ_s2 | 1.39 of about 133 | 49% |
| lstc_mix_occ_s2 + rule | 1.22 of about 133 | 49% |
| lstc_mix ensemble + rule | 1.50 of about 133 | 49% |

## Hardest falls for `lstc_mix_s0 + rule`

| set | video | highest probability | joints detected in its fall windows |
|---|---|---|---|
| val | ofsyn_fallen_ch_090 | 0.0696 | 100% |
| val_child_legs_hidden | ofsyn_fall_ch_001 | 0.0716 | 100% |
| val | ofsyn_lie_down_to_042 | 0.0838 | 100% |
| val_child_legs_hidden | ofsyn_lie_down_to_042 | 0.1021 | 100% |
| val | ofsyn_fall_ch_117 | 0.2207 | 100% |
| val_child_legs_hidden | ofsyn_fall_ch_117 | 0.3148 | 100% |
