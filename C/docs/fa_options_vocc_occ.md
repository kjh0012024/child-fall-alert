# False-alarm options for lstc_vocc_occ (validation only)

one model (mean of the 3 seeds' results) or the 3-seed ensemble; alarm threshold; alarm only after k
consecutive windows (0.5 s apart; a clip with fewer windows needs all of them).
Rule fixed before looking: lowest mean false-alarm rate among options that lose at most 2 points of mean fall
detection against the baseline (one model, threshold 0.8, k = 1).

Cell: normal clips alarmed (falls caught).

| models | threshold | k | clean | legs hidden | strip hidden | mean alarm | mean detection |
|---|---|---|---|---|---|---|---|
| one | 0.5 | 1 | 8.6% (110.0/114) | 21.2% (72.0/76) | 22.3% (71.0/76) | 17.4% | 94.9% |
| one | 0.5 | 2 | 5.0% (107.0/114) | 15.6% (68.7/76) | 14.5% (62.3/76) | 11.7% | 88.7% |
| one | 0.5 | 3 | 2.7% (102.0/114) | 11.3% (64.3/76) | 8.4% (54.3/76) | 7.5% | 81.9% |
| one | 0.8 | 1 | 3.6% (107.0/114) | 11.5% (68.3/76) | 12.7% (61.7/76) | 9.3% | 88.3% |
| one | 0.8 | 2 | 2.3% (99.0/114) | 7.9% (60.0/76) | 7.4% (49.3/76) | 5.9% | 76.9% |
| one | 0.8 | 3 | 1.6% (88.7/114) | 5.6% (53.3/76) | 3.7% (39.7/76) | 3.6% | 66.7% |
| one | 0.9 | 1 | 2.9% (98.0/114) | 7.9% (63.0/76) | 8.2% (48.3/76) | 6.3% | 77.5% |
| one | 0.9 | 2 | 1.6% (83.7/114) | 4.7% (47.0/76) | 4.3% (33.0/76) | 3.5% | 59.6% |
| one | 0.9 | 3 | 0.9% (67.3/114) | 2.6% (38.7/76) | 1.6% (22.7/76) | 1.7% | 46.6% |
| one | 0.95 | 1 | 1.4% (78.3/114) | 4.3% (43.3/76) | 4.2% (28.0/76) | 3.3% | 54.2% |
| one | 0.95 | 2 | 0.5% (52.0/114) | 1.7% (25.3/76) | 1.6% (12.3/76) | 1.2% | 31.7% |
| one | 0.95 | 3 | 0.2% (34.0/114) | 0.4% (19.7/76) | 0.4% (6.3/76) | 0.4% | 21.3% |
| ensemble | 0.5 | 1 | 8.8% (111.0/114) | 18.6% (71.0/76) | 20.1% (72.0/76) | 15.8% | 95.2% |
| ensemble | 0.5 | 2 | 4.1% (106.0/114) | 13.2% (69.0/76) | 12.3% (65.0/76) | 9.9% | 89.8% |
| ensemble | 0.5 | 3 | 2.0% (102.0/114) | 9.7% (65.0/76) | 6.6% (57.0/76) | 6.1% | 83.3% |
| **ensemble** | 0.8 | 1 | 3.4% (107.0/114) | 9.1% (68.0/76) | 8.2% (60.0/76) | 6.9% | 87.4% |
| ensemble | 0.8 | 2 | 2.0% (100.0/114) | 6.3% (60.0/76) | 4.7% (44.0/76) | 4.3% | 74.9% |
| ensemble | 0.8 | 3 | 1.4% (86.0/114) | 4.7% (53.0/76) | 2.2% (35.0/76) | 2.8% | 63.7% |
| ensemble | 0.9 | 1 | 2.0% (97.0/114) | 5.3% (61.0/76) | 6.0% (42.0/76) | 4.5% | 73.5% |
| ensemble | 0.9 | 2 | 1.4% (83.0/114) | 3.1% (43.0/76) | 2.5% (25.0/76) | 2.3% | 54.1% |
| ensemble | 0.9 | 3 | 0.7% (69.0/114) | 1.6% (33.0/76) | 1.3% (18.0/76) | 1.2% | 42.5% |
| ensemble | 0.95 | 1 | 0.7% (72.0/114) | 1.9% (34.0/76) | 1.3% (21.0/76) | 1.3% | 45.2% |
| ensemble | 0.95 | 2 | 0.0% (54.0/114) | 0.3% (20.0/76) | 0.0% (8.0/76) | 0.1% | 28.1% |
| ensemble | 0.95 | 3 | 0.0% (29.0/114) | 0.0% (16.0/76) | 0.0% (3.0/76) | 0.0% | 16.8% |

Chosen by the rule: ensemble, threshold 0.8, k=1

## Where the baseline's false alarms come from (clean val, normal windows, mean of 3 runs)

| who | activity (main one in the window) | windows | clips | alarmed windows | share of all false alarms |
|---|---|---|---|---|---|
| child | other | 57 | 13 | 8.8% | 36% |
| child | crawl | 5 | 1 | 66.7% | 24% |
| child | lying | 130 | 28 | 2.6% | 24% |
| child | lie_down | 46 | 15 | 3.6% | 12% |
| child | stand_up | 42 | 12 | 1.6% | 5% |
| adult | walking | 5 | 1 | 0.0% | 0% |
| adult | standing | 35 | 6 | 0.0% | 0% |
| adult | sitting | 39 | 7 | 0.0% | 0% |
| adult | picking up | 43 | 7 | 0.0% | 0% |
| adult | jumping | 28 | 5 | 0.0% | 0% |
| adult | laying | 39 | 7 | 0.0% | 0% |
| child | walk | 39 | 10 | 0.0% | 0% |
| child | sit_down | 53 | 16 | 0.0% | 0% |
| child | sitting | 138 | 31 | 0.0% | 0% |
| child | standing | 43 | 14 | 0.0% | 0% |
| child | kneeling | 9 | 3 | 0.0% | 0% |
| child | squat_down | 5 | 1 | 0.0% | 0% |
| child | jump | 4 | 1 | 0.0% | 0% |
