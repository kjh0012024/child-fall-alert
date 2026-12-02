# All candidates on the same windows (YOLO26 unless noted). Mean over runs.

Cell: falls caught / normal clips alarmed (clips) · window macro-F1, fall recall, false-alarm rate.

## val: 1143 windows, 261 clips

| model | threshold | falls caught | normal alarmed | macro-F1 | recall | false alarm |
|---|---|---|---|---|---|---|
| current lstc_yolo_s0 (1) | 0.5 | 103.0/114 | 38.0/147 (25.9%) | 0.792 | 0.859 | 0.225 |
| current lstc_yolo_s0 (1) | 0.8 | 91.0/114 | 31.0/147 (21.1%) | 0.785 | 0.726 | 0.151 |
| rule | - | 82/114 | 13/147 (8.8%) | 0.783 | 0.585 | 0.057 |

## adult test: 338 windows, 72 clips

| model | threshold | falls caught | normal alarmed | macro-F1 | recall | false alarm |
|---|---|---|---|---|---|---|
| current lstc_yolo_s0 (1) | 0.5 | 30.0/36 | 5.0/36 (13.9%) | 0.900 | 0.858 | 0.063 |
| current lstc_yolo_s0 (1) | 0.8 | 30.0/36 | 1.0/36 (2.8%) | 0.912 | 0.845 | 0.032 |
| rule | - | 28/36 | 0/36 (0.0%) | 0.868 | 0.716 | 0.000 |

## external: 219 windows, 13 clips

| model | threshold | falls caught | normal alarmed | macro-F1 | recall | false alarm |
|---|---|---|---|---|---|---|
| current lstc_yolo_s0 (1) | 0.5 | 6.0/6 | 1.0/7 (14.3%) | 0.973 | 0.969 | 0.011 |
| current lstc_yolo_s0 (1) | 0.8 | 6.0/6 | 1.0/7 (14.3%) | 0.954 | 0.906 | 0.011 |
| rule | - | 6/6 | 0/7 (0.0%) | 0.971 | 0.906 | 0.000 |

## adult test, legs missing: 338 windows, 72 clips

| model | threshold | falls caught | normal alarmed | macro-F1 | recall | false alarm |
|---|---|---|---|---|---|---|
| current lstc_yolo_s0 (1) | 0.5 | 36.0/36 | 32.0/36 (88.9%) | 0.431 | 0.980 | 0.868 |
| current lstc_yolo_s0 (1) | 0.8 | 36.0/36 | 31.0/36 (86.1%) | 0.453 | 0.959 | 0.837 |
| rule | - | 28/36 | 0/36 (0.0%) | 0.868 | 0.716 | 0.000 |

## adult test, one side missing: 338 windows, 72 clips

| model | threshold | falls caught | normal alarmed | macro-F1 | recall | false alarm |
|---|---|---|---|---|---|---|
| current lstc_yolo_s0 (1) | 0.5 | 33.0/36 | 8.0/36 (22.2%) | 0.886 | 0.885 | 0.111 |
| current lstc_yolo_s0 (1) | 0.8 | 29.0/36 | 1.0/36 (2.8%) | 0.858 | 0.709 | 0.011 |
| rule | - | 0/36 | 0/36 (0.0%) | 0.360 | 0.000 | 0.000 |

## child synthetic test: 3758 windows, 798 clips

| model | threshold | falls caught | normal alarmed | macro-F1 | recall | false alarm |
|---|---|---|---|---|---|---|
| current lstc_yolo_s0 (1) | 0.5 | 104.0/120 | 193.0/678 (28.5%) | 0.633 | 0.782 | 0.226 |
| current lstc_yolo_s0 (1) | 0.8 | 89.0/120 | 116.0/678 (17.1%) | 0.692 | 0.632 | 0.117 |
| rule | - | 56/120 | 46/678 (6.8%) | 0.671 | 0.351 | 0.044 |

## child synthetic test, lower box: 3758 windows, 798 clips

| model | threshold | falls caught | normal alarmed | macro-F1 | recall | false alarm |
|---|---|---|---|---|---|---|
| current lstc_yolo_s0 (1) | 0.5 | 112.0/120 | 340.0/678 (50.1%) | 0.532 | 0.918 | 0.407 |
| current lstc_yolo_s0 (1) | 0.8 | 109.0/120 | 222.0/678 (32.7%) | 0.642 | 0.847 | 0.232 |
| rule | - | 63/120 | 52/678 (7.7%) | 0.675 | 0.390 | 0.055 |

## child synthetic test, pillar box: 3758 windows, 798 clips

| model | threshold | falls caught | normal alarmed | macro-F1 | recall | false alarm |
|---|---|---|---|---|---|---|
| current lstc_yolo_s0 (1) | 0.5 | 107.0/120 | 337.0/678 (49.7%) | 0.533 | 0.820 | 0.379 |
| current lstc_yolo_s0 (1) | 0.8 | 92.0/120 | 260.0/678 (38.3%) | 0.582 | 0.640 | 0.249 |
| rule | - | 49/120 | 74/678 (10.9%) | 0.633 | 0.330 | 0.069 |

## real children 36-71 months (unseen): 26972 windows, 5337 clips

| model | threshold | falls caught | normal alarmed | macro-F1 | recall | false alarm |
|---|---|---|---|---|---|---|
| current lstc_yolo_s0 (1) | 0.5 | 0.0/0 | 270.0/5337 (5.1%) | 0.987 | nan | 0.025 |
| current lstc_yolo_s0 (1) | 0.8 | 0.0/0 | 118.0/5337 (2.2%) | 0.994 | nan | 0.012 |
| rule | - | 0/0 | 267/5337 (5.0%) | 0.986 | nan | 0.027 |

## real children 20-35 months: 17323 windows, 2756 clips

| model | threshold | falls caught | normal alarmed | macro-F1 | recall | false alarm |
|---|---|---|---|---|---|---|
| current lstc_yolo_s0 (1) | 0.5 | 0.0/0 | 225.0/2756 (8.2%) | 0.978 | nan | 0.044 |
| current lstc_yolo_s0 (1) | 0.8 | 0.0/0 | 98.0/2756 (3.6%) | 0.991 | nan | 0.017 |
| rule | - | 0/0 | 139/2756 (5.0%) | 0.986 | nan | 0.027 |
