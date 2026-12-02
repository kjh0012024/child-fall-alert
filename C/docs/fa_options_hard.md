# False-alarm options for lstc_hard_occ (validation only)

one model (mean of the 3 seeds' results) or the 3-seed ensemble; alarm threshold; alarm only after k
consecutive windows (0.5 s apart; a clip with fewer windows needs all of them).
Rule fixed before looking: lowest mean false-alarm rate among options that lose at most 2 points of mean fall
detection against the baseline (one model, threshold 0.8, k = 1).

Cell: normal clips alarmed (falls caught).

| models | threshold | k | clean | legs hidden | strip hidden | mean alarm | mean detection |
|---|---|---|---|---|---|---|---|
| one | 0.5 | 1 | 5.7% (107.3/114) | 17.4% (70.7/76) | 19.3% (67.7/76) | 14.1% | 92.1% |
| one | 0.5 | 2 | 2.5% (102.3/114) | 12.3% (68.0/76) | 12.3% (57.0/76) | 9.0% | 84.7% |
| one | 0.5 | 3 | 1.8% (94.3/114) | 8.5% (63.0/76) | 7.0% (48.7/76) | 5.8% | 76.6% |
| one | 0.8 | 1 | 4.1% (100.7/114) | 11.5% (69.0/76) | 11.3% (56.7/76) | 9.0% | 84.6% |
| one | 0.8 | 2 | 1.6% (89.3/114) | 6.4% (60.3/76) | 6.4% (43.7/76) | 4.8% | 71.7% |
| one | 0.8 | 3 | 0.9% (80.3/114) | 4.3% (51.3/76) | 2.8% (35.0/76) | 2.7% | 61.4% |
| one | 0.9 | 1 | 2.3% (91.3/114) | 7.2% (61.3/76) | 6.3% (42.7/76) | 5.3% | 72.3% |
| one | 0.9 | 2 | 0.9% (75.0/114) | 3.1% (43.7/76) | 2.3% (26.7/76) | 2.1% | 52.8% |
| one | 0.9 | 3 | 0.5% (62.0/114) | 2.0% (34.0/76) | 1.0% (18.0/76) | 1.2% | 40.9% |
| one | 0.95 | 1 | 0.7% (65.7/114) | 3.1% (43.3/76) | 1.6% (19.7/76) | 1.8% | 46.8% |
| one | 0.95 | 2 | 0.2% (40.7/114) | 0.8% (24.3/76) | 0.6% (10.0/76) | 0.6% | 26.9% |
| one | 0.95 | 3 | 0.2% (24.0/114) | 0.2% (17.0/76) | 0.3% (6.0/76) | 0.3% | 17.1% |
| ensemble | 0.5 | 1 | 4.8% (107.0/114) | 15.7% (70.0/76) | 18.9% (70.0/76) | 13.1% | 92.7% |
| **ensemble** | 0.5 | 2 | 3.4% (103.0/114) | 11.0% (68.0/76) | 11.0% (61.0/76) | 8.5% | 86.7% |
| ensemble | 0.5 | 3 | 2.0% (97.0/114) | 7.2% (62.0/76) | 5.7% (54.0/76) | 5.0% | 79.2% |
| ensemble | 0.8 | 1 | 2.7% (100.0/114) | 8.2% (68.0/76) | 8.2% (51.0/76) | 6.4% | 81.4% |
| ensemble | 0.8 | 2 | 1.4% (88.0/114) | 6.3% (61.0/76) | 5.7% (41.0/76) | 4.4% | 70.5% |
| ensemble | 0.8 | 3 | 0.7% (77.0/114) | 3.8% (49.0/76) | 1.6% (32.0/76) | 2.0% | 58.0% |
| ensemble | 0.9 | 1 | 2.7% (89.0/114) | 4.4% (63.0/76) | 3.8% (34.0/76) | 3.6% | 68.6% |
| ensemble | 0.9 | 2 | 0.7% (73.0/114) | 2.5% (44.0/76) | 1.6% (18.0/76) | 1.6% | 48.5% |
| ensemble | 0.9 | 3 | 0.0% (62.0/114) | 0.9% (31.0/76) | 0.3% (12.0/76) | 0.4% | 37.0% |
| ensemble | 0.95 | 1 | 0.0% (57.0/114) | 1.3% (38.0/76) | 0.6% (14.0/76) | 0.6% | 39.5% |
| ensemble | 0.95 | 2 | 0.0% (35.0/114) | 0.0% (21.0/76) | 0.3% (5.0/76) | 0.1% | 21.6% |
| ensemble | 0.95 | 3 | 0.0% (21.0/114) | 0.0% (15.0/76) | 0.3% (4.0/76) | 0.1% | 14.5% |

Chosen by the rule: ensemble, threshold 0.5, k=2

## Where the baseline's false alarms come from (clean val, normal windows, mean of 3 runs)

| who | activity (main one in the window) | windows | clips | alarmed windows | share of all false alarms |
|---|---|---|---|---|---|
| child | other | 57 | 13 | 7.6% | 35% |
| child | lie_down | 46 | 15 | 5.8% | 22% |
| child | lying | 130 | 28 | 1.8% | 19% |
| child | crawl | 5 | 1 | 46.7% | 19% |
| child | sitting | 138 | 31 | 0.2% | 3% |
| child | stand_up | 42 | 12 | 0.8% | 3% |
| adult | walking | 5 | 1 | 0.0% | 0% |
| adult | standing | 35 | 6 | 0.0% | 0% |
| adult | sitting | 39 | 7 | 0.0% | 0% |
| adult | picking up | 43 | 7 | 0.0% | 0% |
| adult | jumping | 28 | 5 | 0.0% | 0% |
| adult | laying | 39 | 7 | 0.0% | 0% |
| child | walk | 39 | 10 | 0.0% | 0% |
| child | sit_down | 53 | 16 | 0.0% | 0% |
| child | standing | 43 | 14 | 0.0% | 0% |
| child | kneeling | 9 | 3 | 0.0% | 0% |
| child | squat_down | 5 | 1 | 0.0% | 0% |
| child | jump | 4 | 1 | 0.0% | 0% |
