# False-alarm options for lstc_mix_occ (validation only)

one model (mean of the 3 seeds' results) or the 3-seed ensemble; alarm threshold; alarm only after k
consecutive windows (0.5 s apart; a clip with fewer windows needs all of them).
Rule fixed before looking: lowest mean false-alarm rate among options that lose at most 2 points of mean fall
detection against the baseline (one model, threshold 0.8, k = 1).

Cell: normal clips alarmed (falls caught).

| models | threshold | k | clean | legs hidden | strip hidden | mean alarm | mean detection |
|---|---|---|---|---|---|---|---|
| one | 0.5 | 1 | 8.2% (110.0/114) | 21.3% (72.0/76) | 26.9% (69.0/76) | 18.8% | 94.0% |
| one | 0.5 | 2 | 4.1% (105.3/114) | 15.2% (69.0/76) | 16.8% (60.3/76) | 12.0% | 87.5% |
| one | 0.5 | 3 | 2.3% (100.0/114) | 10.7% (65.7/76) | 9.7% (54.7/76) | 7.6% | 82.0% |
| **one** | 0.8 | 1 | 4.3% (102.3/114) | 12.9% (69.3/76) | 15.1% (59.7/76) | 10.8% | 86.5% |
| one | 0.8 | 2 | 2.3% (96.0/114) | 9.0% (61.0/76) | 7.8% (46.3/76) | 6.3% | 75.1% |
| one | 0.8 | 3 | 0.9% (85.0/114) | 5.0% (52.0/76) | 4.3% (36.3/76) | 3.4% | 63.6% |
| one | 0.9 | 1 | 2.5% (94.7/114) | 7.7% (64.0/76) | 8.3% (48.7/76) | 6.1% | 77.1% |
| one | 0.9 | 2 | 1.1% (81.0/114) | 3.8% (49.3/76) | 4.3% (31.3/76) | 3.1% | 59.1% |
| one | 0.9 | 3 | 0.2% (67.0/114) | 2.1% (39.7/76) | 1.8% (20.3/76) | 1.4% | 45.9% |
| one | 0.95 | 1 | 0.9% (70.3/114) | 3.1% (42.3/76) | 3.2% (30.0/76) | 2.4% | 52.3% |
| one | 0.95 | 2 | 0.2% (43.3/114) | 0.6% (28.7/76) | 1.2% (15.7/76) | 0.7% | 32.1% |
| one | 0.95 | 3 | 0.0% (30.7/114) | 0.1% (20.0/76) | 0.4% (8.3/76) | 0.2% | 21.4% |
| ensemble | 0.5 | 1 | 6.8% (110.0/114) | 18.2% (71.0/76) | 24.8% (72.0/76) | 16.6% | 94.9% |
| ensemble | 0.5 | 2 | 4.1% (105.0/114) | 13.8% (69.0/76) | 16.0% (65.0/76) | 11.3% | 89.5% |
| ensemble | 0.5 | 3 | 2.0% (99.0/114) | 10.4% (66.0/76) | 10.1% (58.0/76) | 7.5% | 83.3% |
| ensemble | 0.8 | 1 | 4.1% (104.0/114) | 11.0% (69.0/76) | 11.6% (52.0/76) | 8.9% | 83.5% |
| ensemble | 0.8 | 2 | 2.0% (99.0/114) | 7.5% (60.0/76) | 6.6% (43.0/76) | 5.4% | 74.1% |
| ensemble | 0.8 | 3 | 2.0% (85.0/114) | 3.5% (51.0/76) | 3.8% (34.0/76) | 3.1% | 62.1% |
| ensemble | 0.9 | 1 | 2.7% (87.0/114) | 4.7% (63.0/76) | 5.3% (41.0/76) | 4.3% | 71.1% |
| ensemble | 0.9 | 2 | 0.7% (78.0/114) | 2.2% (45.0/76) | 2.2% (22.0/76) | 1.7% | 52.2% |
| ensemble | 0.9 | 3 | 0.0% (67.0/114) | 0.6% (34.0/76) | 0.9% (16.0/76) | 0.5% | 41.5% |
| ensemble | 0.95 | 1 | 0.7% (63.0/114) | 1.3% (36.0/76) | 0.9% (22.0/76) | 1.0% | 43.9% |
| ensemble | 0.95 | 2 | 0.0% (36.0/114) | 0.0% (23.0/76) | 0.0% (10.0/76) | 0.0% | 25.0% |
| ensemble | 0.95 | 3 | 0.0% (19.0/114) | 0.0% (14.0/76) | 0.0% (6.0/76) | 0.0% | 14.3% |

Chosen by the rule: one model, threshold 0.8, k=1

## Where the baseline's false alarms come from (clean val, normal windows, mean of 3 runs)

| who | activity (main one in the window) | windows | clips | alarmed windows | share of all false alarms |
|---|---|---|---|---|---|
| child | crawl | 5 | 1 | 73.3% | 28% |
| child | other | 57 | 13 | 6.4% | 27% |
| child | lie_down | 46 | 15 | 6.5% | 23% |
| child | lying | 130 | 28 | 1.8% | 18% |
| child | sit_down | 53 | 16 | 0.6% | 2% |
| child | stand_up | 42 | 12 | 0.8% | 2% |
| adult | walking | 5 | 1 | 0.0% | 0% |
| adult | standing | 35 | 6 | 0.0% | 0% |
| adult | sitting | 39 | 7 | 0.0% | 0% |
| adult | picking up | 43 | 7 | 0.0% | 0% |
| adult | jumping | 28 | 5 | 0.0% | 0% |
| adult | laying | 39 | 7 | 0.0% | 0% |
| child | walk | 39 | 10 | 0.0% | 0% |
| child | sitting | 138 | 31 | 0.0% | 0% |
| child | standing | 43 | 14 | 0.0% | 0% |
| child | kneeling | 9 | 3 | 0.0% | 0% |
| child | squat_down | 5 | 1 | 0.0% | 0% |
| child | jump | 4 | 1 | 0.0% | 0% |
