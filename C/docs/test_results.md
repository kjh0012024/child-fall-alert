# Test evaluation (frozen settings)

falls caught / normal clips alarmed (per clip), window macro-F1.

## adult test: 338 windows, 72 clips

| setting | falls caught | normal alarmed | macro-F1 |
|---|---|---|---|
| PRIMARY vocc_occ x3 + rule @0.2 | 31/36 | 4/36 (11.1%) | 0.927 |
| vocc_occ x3 @0.7 (second level) | 30/36 | 0/36 (0.0%) | 0.926 |
| vocc_occ s2 + rule @0.2 | 30/36 | 5/36 (13.9%) | 0.924 |
| win_occ x3 + rule @0.2 | 34/36 | 1/36 (2.8%) | 0.954 |
| previous lstc_yolo_s0 @0.5 | 30/36 | 5/36 (13.9%) | 0.900 |
| rule only | 28/36 | 0/36 (0.0%) | 0.868 |

## external: 219 windows, 13 clips

| setting | falls caught | normal alarmed | macro-F1 |
|---|---|---|---|
| PRIMARY vocc_occ x3 + rule @0.2 | 6/6 | 0/7 (0.0%) | 1.000 |
| vocc_occ x3 @0.7 (second level) | 4/6 | 0/7 (0.0%) | 0.882 |
| vocc_occ s2 + rule @0.2 | 6/6 | 2/7 (28.6%) | 0.957 |
| win_occ x3 + rule @0.2 | 6/6 | 0/7 (0.0%) | 1.000 |
| previous lstc_yolo_s0 @0.5 | 6/6 | 1/7 (14.3%) | 0.973 |
| rule only | 6/6 | 0/7 (0.0%) | 0.971 |

## adult test, legs missing: 338 windows, 72 clips

| setting | falls caught | normal alarmed | macro-F1 |
|---|---|---|---|
| PRIMARY vocc_occ x3 + rule @0.2 | 32/36 | 7/36 (19.4%) | 0.836 |
| vocc_occ x3 @0.7 (second level) | 25/36 | 0/36 (0.0%) | 0.748 |
| vocc_occ s2 + rule @0.2 | 30/36 | 7/36 (19.4%) | 0.808 |
| win_occ x3 + rule @0.2 | 33/36 | 9/36 (25.0%) | 0.857 |
| previous lstc_yolo_s0 @0.5 | 36/36 | 32/36 (88.9%) | 0.431 |
| rule only | 28/36 | 0/36 (0.0%) | 0.868 |

## adult test, one side missing: 338 windows, 72 clips

| setting | falls caught | normal alarmed | macro-F1 |
|---|---|---|---|
| PRIMARY vocc_occ x3 + rule @0.2 | 31/36 | 5/36 (13.9%) | 0.913 |
| vocc_occ x3 @0.7 (second level) | 27/36 | 0/36 (0.0%) | 0.861 |
| vocc_occ s2 + rule @0.2 | 30/36 | 7/36 (19.4%) | 0.880 |
| win_occ x3 + rule @0.2 | 34/36 | 4/36 (11.1%) | 0.931 |
| previous lstc_yolo_s0 @0.5 | 33/36 | 8/36 (22.2%) | 0.886 |
| rule only | 0/36 | 0/36 (0.0%) | 0.360 |

## child synthetic test: 3758 windows, 798 clips

| setting | falls caught | normal alarmed | macro-F1 |
|---|---|---|---|
| PRIMARY vocc_occ x3 + rule @0.2 | 117/120 | 132/678 (19.5%) | 0.766 |
| vocc_occ x3 @0.7 (second level) | 103/120 | 37/678 (5.5%) | 0.851 |
| vocc_occ s2 + rule @0.2 | 117/120 | 156/678 (23.0%) | 0.739 |
| win_occ x3 + rule @0.2 | 116/120 | 112/678 (16.5%) | 0.777 |
| previous lstc_yolo_s0 @0.5 | 104/120 | 193/678 (28.5%) | 0.632 |
| rule only | 56/120 | 46/678 (6.8%) | 0.671 |

## child synthetic test, lower box: 3758 windows, 798 clips

| setting | falls caught | normal alarmed | macro-F1 |
|---|---|---|---|
| PRIMARY vocc_occ x3 + rule @0.2 | 117/120 | 227/678 (33.5%) | 0.669 |
| vocc_occ x3 @0.7 (second level) | 103/120 | 87/678 (12.8%) | 0.795 |
| vocc_occ s2 + rule @0.2 | 118/120 | 254/678 (37.5%) | 0.644 |
| win_occ x3 + rule @0.2 | 117/120 | 214/678 (31.6%) | 0.678 |
| previous lstc_yolo_s0 @0.5 | 112/120 | 340/678 (50.1%) | 0.532 |
| rule only | 63/120 | 52/678 (7.7%) | 0.675 |

## child synthetic test, pillar box: 3758 windows, 798 clips

| setting | falls caught | normal alarmed | macro-F1 |
|---|---|---|---|
| PRIMARY vocc_occ x3 + rule @0.2 | 115/120 | 258/678 (38.1%) | 0.622 |
| vocc_occ x3 @0.7 (second level) | 86/120 | 94/678 (13.9%) | 0.723 |
| vocc_occ s2 + rule @0.2 | 115/120 | 296/678 (43.7%) | 0.596 |
| win_occ x3 + rule @0.2 | 113/120 | 209/678 (30.8%) | 0.674 |
| previous lstc_yolo_s0 @0.5 | 107/120 | 337/678 (49.7%) | 0.533 |
| rule only | 49/120 | 74/678 (10.9%) | 0.633 |

## real children 36-71 months (unseen): 26972 windows, 5337 clips

| setting | falls caught | normal alarmed | macro-F1 |
|---|---|---|---|
| PRIMARY vocc_occ x3 + rule @0.2 | - | 914/5337 (17.1%) | 0.956 |
| vocc_occ x3 @0.7 (second level) | - | 271/5337 (5.1%) | 0.990 |
| vocc_occ s2 + rule @0.2 | - | 1087/5337 (20.4%) | 0.946 |
| win_occ x3 + rule @0.2 | - | 856/5337 (16.0%) | 0.963 |
| previous lstc_yolo_s0 @0.5 | - | 270/5337 (5.1%) | 0.987 |
| rule only | - | 267/5337 (5.0%) | 0.986 |

## real children 20-35 months: 17323 windows, 2756 clips

| setting | falls caught | normal alarmed | macro-F1 |
|---|---|---|---|
| PRIMARY vocc_occ x3 + rule @0.2 | - | 471/2756 (17.1%) | 0.939 |
| vocc_occ x3 @0.7 (second level) | - | 188/2756 (6.8%) | 0.986 |
| vocc_occ s2 + rule @0.2 | - | 531/2756 (19.3%) | 0.931 |
| win_occ x3 + rule @0.2 | - | 1115/2756 (40.5%) | 0.905 |
| previous lstc_yolo_s0 @0.5 | - | 225/2756 (8.2%) | 0.978 |
| rule only | - | 139/2756 (5.0%) | 0.986 |

## Adoption conditions of criteria.md (written for threshold choice by F1; reported as they are)

| setting | condition | result | value |
|---|---|---|---|
| PRIMARY vocc_occ x3 + rule @0.2 | adult test: falls >= 30, normals alarmed <= 5 | pass | 31/36, 4/36 |
| PRIMARY vocc_occ x3 + rule @0.2 | external: falls 6/6, normals alarmed <= 1 | pass | 6/6, 0/7 |
| PRIMARY vocc_occ x3 + rule @0.2 | real children 36-71 mo: alarm rate <= rule | FAIL | 17.1% vs rule 5.0% |
| PRIMARY vocc_occ x3 + rule @0.2 | child synthetic test: more falls than current | pass | 117 vs 104 of 120 |
| PRIMARY vocc_occ x3 + rule @0.2 | child synthetic test, lower box: more falls than current | pass | 117 vs 112 of 120 |
| PRIMARY vocc_occ x3 + rule @0.2 | child synthetic test, pillar box: more falls than current | pass | 115 vs 107 of 120 |
| vocc_occ s2 + rule @0.2 | adult test: falls >= 30, normals alarmed <= 5 | pass | 30/36, 5/36 |
| vocc_occ s2 + rule @0.2 | external: falls 6/6, normals alarmed <= 1 | FAIL | 6/6, 2/7 |
| vocc_occ s2 + rule @0.2 | real children 36-71 mo: alarm rate <= rule | FAIL | 20.4% vs rule 5.0% |
| vocc_occ s2 + rule @0.2 | child synthetic test: more falls than current | pass | 117 vs 104 of 120 |
| vocc_occ s2 + rule @0.2 | child synthetic test, lower box: more falls than current | pass | 118 vs 112 of 120 |
| vocc_occ s2 + rule @0.2 | child synthetic test, pillar box: more falls than current | pass | 115 vs 107 of 120 |
| win_occ x3 + rule @0.2 | adult test: falls >= 30, normals alarmed <= 5 | pass | 34/36, 1/36 |
| win_occ x3 + rule @0.2 | external: falls 6/6, normals alarmed <= 1 | pass | 6/6, 0/7 |
| win_occ x3 + rule @0.2 | real children 36-71 mo: alarm rate <= rule | FAIL | 16.0% vs rule 5.0% |
| win_occ x3 + rule @0.2 | child synthetic test: more falls than current | pass | 116 vs 104 of 120 |
| win_occ x3 + rule @0.2 | child synthetic test, lower box: more falls than current | pass | 117 vs 112 of 120 |
| win_occ x3 + rule @0.2 | child synthetic test, pillar box: more falls than current | pass | 113 vs 107 of 120 |
