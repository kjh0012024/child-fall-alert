# Clip scores on validation: 266 falls, 783 normal clips (3 sets)

Score of a clip = highest 3-run average among its windows (falls: fall-labelled windows). Validation only.

| score | falls | normals |
|---|---|---|
| 0.0-0.1 | 2 (0.8%) | 369 (47.1%) |
| 0.1-0.2 | 2 (0.8%) | 157 (20.1%) |
| 0.2-0.3 | 3 (1.1%) | 47 (6.0%) |
| 0.3-0.5 | 5 (1.9%) | 74 (9.5%) |
| 0.5-0.7 | 13 (4.9%) | 54 (6.9%) |
| 0.7-0.9 | 41 (15.4%) | 43 (5.5%) |
| 0.9-1.0 | 200 (75.2%) | 39 (5.0%) |

Fall score: median 0.947, 10th percentile 0.738, 5th 0.541, lowest 0.039. Normal score: median 0.108, 90th percentile 0.716.

| allowed misses | threshold | falls missed | normal clips alarmed |
|---|---|---|---|
| <= 0.5% (1) | 0.168 | 1 | 37.5% |
| <= 1.0% (2) | 0.208 | 2 | 33.5% |
| <= 2.0% (5) | 0.405 | 5 | 25.2% |
| <= 5.0% (13) | 0.576 | 13 | 19.8% |

Deployed 0.2: missed 2/266 (0.75%), normal clips alarmed 33.7% (pooled over the three sets).
