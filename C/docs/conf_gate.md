# Low-confidence joints treated as missing (no retraining). Mean over runs.

raw (as now); mask@t = joints with conf < t become missing; fill@t = the same, then interpolated
(skel.fill_missing). Fixed before looking at results: variant and alarm threshold are chosen per model by the mean
window macro-F1 of THREE VALIDATION sets (clean adult+child, child with legs hidden, child with a strip hidden).
Test sets are only reported, for raw and for the chosen setting.

## ShiftGCN mix+occ

Validation macro-F1 (chosen row in bold):

| variant | alarm threshold | val clean | val child legs hidden | val child strip hidden | mean |
|---|---|---|---|---|---|
| raw | 0.5 | 0.904 | 0.749 | 0.710 | 0.788 |
| **raw** | 0.8 | 0.870 | 0.799 | 0.723 | 0.797 |
| mask@0.05 | 0.5 | 0.889 | 0.748 | 0.630 | 0.756 |
| mask@0.05 | 0.8 | 0.854 | 0.724 | 0.643 | 0.740 |
| mask@0.2 | 0.5 | 0.884 | 0.723 | 0.613 | 0.740 |
| mask@0.2 | 0.8 | 0.833 | 0.679 | 0.596 | 0.703 |
| mask@0.5 | 0.5 | 0.871 | 0.701 | 0.581 | 0.717 |
| mask@0.5 | 0.8 | 0.806 | 0.648 | 0.566 | 0.673 |
| fill@0.05 | 0.5 | 0.899 | 0.733 | 0.660 | 0.764 |
| fill@0.05 | 0.8 | 0.866 | 0.752 | 0.608 | 0.742 |
| fill@0.2 | 0.5 | 0.892 | 0.707 | 0.636 | 0.745 |
| fill@0.2 | 0.8 | 0.846 | 0.732 | 0.578 | 0.718 |
| fill@0.5 | 0.5 | 0.878 | 0.698 | 0.588 | 0.721 |
| fill@0.5 | 0.8 | 0.827 | 0.725 | 0.547 | 0.700 |

Test (chosen: raw, threshold 0.8):

| set | setting | falls caught | normal alarmed | macro-F1 |
|---|---|---|---|---|
| adult test | raw @ 0.5 | 30.3/36 | 0.7/36 (1.9%) | 0.940 |
| adult test | raw @ 0.8 | 29.3/36 | 0.0/36 (0.0%) | 0.916 |
| external | raw @ 0.5 | 5.7/6 | 0.0/7 (0.0%) | 0.943 |
| external | raw @ 0.8 | 4.3/6 | 0.0/7 (0.0%) | 0.855 |
| child synthetic test | raw @ 0.5 | 105.0/120 | 82.3/678 (12.1%) | 0.796 |
| child synthetic test | raw @ 0.8 | 89.3/120 | 42.7/678 (6.3%) | 0.808 |
| child test, legs hidden | raw @ 0.5 | 110.7/120 | 173.7/678 (25.6%) | 0.710 |
| child test, legs hidden | raw @ 0.8 | 101.0/120 | 100.0/678 (14.7%) | 0.766 |
| child test, strip hidden | raw @ 0.5 | 102.0/120 | 212.7/678 (31.4%) | 0.649 |
| child test, strip hidden | raw @ 0.8 | 79.7/120 | 135.7/678 (20.0%) | 0.657 |
| real children 36-71 mo (OpenPose) | raw @ 0.5 | - | 352.0/5337 (6.6%) | 0.986 |
| real children 36-71 mo (OpenPose) | raw @ 0.8 | - | 124.0/5337 (2.3%) | 0.995 |

## TCN mix+occ

Validation macro-F1 (chosen row in bold):

| variant | alarm threshold | val clean | val child legs hidden | val child strip hidden | mean |
|---|---|---|---|---|---|
| **raw** | 0.5 | 0.898 | 0.751 | 0.708 | 0.786 |
| raw | 0.8 | 0.834 | 0.779 | 0.714 | 0.776 |
| mask@0.05 | 0.5 | 0.870 | 0.724 | 0.664 | 0.753 |
| mask@0.05 | 0.8 | 0.828 | 0.632 | 0.599 | 0.686 |
| mask@0.2 | 0.5 | 0.856 | 0.698 | 0.619 | 0.724 |
| mask@0.2 | 0.8 | 0.824 | 0.601 | 0.525 | 0.650 |
| mask@0.5 | 0.5 | 0.852 | 0.695 | 0.575 | 0.708 |
| mask@0.5 | 0.8 | 0.777 | 0.581 | 0.512 | 0.623 |
| fill@0.05 | 0.5 | 0.883 | 0.718 | 0.597 | 0.732 |
| fill@0.05 | 0.8 | 0.800 | 0.720 | 0.596 | 0.706 |
| fill@0.2 | 0.5 | 0.866 | 0.692 | 0.581 | 0.713 |
| fill@0.2 | 0.8 | 0.797 | 0.690 | 0.557 | 0.681 |
| fill@0.5 | 0.5 | 0.845 | 0.631 | 0.517 | 0.665 |
| fill@0.5 | 0.8 | 0.777 | 0.666 | 0.538 | 0.660 |

Test (chosen: raw, threshold 0.5):

| set | setting | falls caught | normal alarmed | macro-F1 |
|---|---|---|---|---|
| adult test | raw @ 0.5 | 30.0/36 | 0.0/36 (0.0%) | 0.932 |
| external | raw @ 0.5 | 5.7/6 | 0.0/7 (0.0%) | 0.922 |
| child synthetic test | raw @ 0.5 | 101.7/120 | 63.3/678 (9.3%) | 0.808 |
| child test, legs hidden | raw @ 0.5 | 108.3/120 | 127.3/678 (18.8%) | 0.740 |
| child test, strip hidden | raw @ 0.5 | 91.7/120 | 147.3/678 (21.7%) | 0.686 |
| real children 36-71 mo (OpenPose) | raw @ 0.5 | - | 238.7/5337 (4.5%) | 0.989 |

## ShiftGCN adult, no occlusion training (control)

Validation macro-F1 (chosen row in bold):

| variant | alarm threshold | val clean | val child legs hidden | val child strip hidden | mean |
|---|---|---|---|---|---|
| raw | 0.5 | 0.744 | 0.611 | 0.564 | 0.640 |
| **raw** | 0.8 | 0.746 | 0.654 | 0.584 | 0.661 |
| mask@0.05 | 0.5 | 0.644 | 0.303 | 0.391 | 0.446 |
| mask@0.05 | 0.8 | 0.680 | 0.442 | 0.499 | 0.540 |
| mask@0.2 | 0.5 | 0.618 | 0.279 | 0.474 | 0.457 |
| mask@0.2 | 0.8 | 0.629 | 0.435 | 0.519 | 0.528 |
| mask@0.5 | 0.5 | 0.570 | 0.311 | 0.517 | 0.466 |
| mask@0.5 | 0.8 | 0.575 | 0.436 | 0.521 | 0.511 |
| fill@0.05 | 0.5 | 0.741 | 0.535 | 0.532 | 0.602 |
| fill@0.05 | 0.8 | 0.721 | 0.575 | 0.530 | 0.609 |
| fill@0.2 | 0.5 | 0.744 | 0.530 | 0.450 | 0.574 |
| fill@0.2 | 0.8 | 0.712 | 0.567 | 0.501 | 0.593 |
| fill@0.5 | 0.5 | 0.731 | 0.553 | 0.412 | 0.566 |
| fill@0.5 | 0.8 | 0.675 | 0.554 | 0.454 | 0.561 |

Test (chosen: raw, threshold 0.8):

| set | setting | falls caught | normal alarmed | macro-F1 |
|---|---|---|---|---|
| adult test | raw @ 0.5 | 35.0/36 | 3.3/36 (9.3%) | 0.953 |
| adult test | raw @ 0.8 | 31.0/36 | 0.0/36 (0.0%) | 0.909 |
| external | raw @ 0.5 | 2.7/6 | 1.0/7 (14.3%) | 0.628 |
| external | raw @ 0.8 | 0.0/6 | 0.3/7 (4.8%) | 0.460 |
| child synthetic test | raw @ 0.5 | 65.3/120 | 138.7/678 (20.5%) | 0.601 |
| child synthetic test | raw @ 0.8 | 46.3/120 | 71.7/678 (10.6%) | 0.608 |
| child test, legs hidden | raw @ 0.5 | 90.7/120 | 210.3/678 (31.0%) | 0.595 |
| child test, legs hidden | raw @ 0.8 | 72.0/120 | 122.3/678 (18.0%) | 0.626 |
| child test, strip hidden | raw @ 0.5 | 90.7/120 | 314.0/678 (46.3%) | 0.524 |
| child test, strip hidden | raw @ 0.8 | 69.7/120 | 229.7/678 (33.9%) | 0.550 |
| real children 36-71 mo (OpenPose) | raw @ 0.5 | - | 577.3/5337 (10.8%) | 0.973 |
| real children 36-71 mo (OpenPose) | raw @ 0.8 | - | 116.7/5337 (2.2%) | 0.996 |

## current lstc_yolo_s0

Validation macro-F1 (chosen row in bold):

| variant | alarm threshold | val clean | val child legs hidden | val child strip hidden | mean |
|---|---|---|---|---|---|
| raw | 0.5 | 0.792 | 0.572 | 0.581 | 0.648 |
| **raw** | 0.8 | 0.785 | 0.663 | 0.648 | 0.699 |
| mask@0.05 | 0.5 | 0.753 | 0.385 | 0.432 | 0.523 |
| mask@0.05 | 0.8 | 0.754 | 0.488 | 0.527 | 0.590 |
| mask@0.2 | 0.5 | 0.751 | 0.371 | 0.410 | 0.511 |
| mask@0.2 | 0.8 | 0.758 | 0.478 | 0.514 | 0.583 |
| mask@0.5 | 0.5 | 0.728 | 0.358 | 0.398 | 0.495 |
| mask@0.5 | 0.8 | 0.747 | 0.468 | 0.509 | 0.575 |
| fill@0.05 | 0.5 | 0.753 | 0.405 | 0.562 | 0.573 |
| fill@0.05 | 0.8 | 0.755 | 0.464 | 0.590 | 0.603 |
| fill@0.2 | 0.5 | 0.737 | 0.363 | 0.510 | 0.536 |
| fill@0.2 | 0.8 | 0.743 | 0.427 | 0.518 | 0.563 |
| fill@0.5 | 0.5 | 0.729 | 0.318 | 0.525 | 0.524 |
| fill@0.5 | 0.8 | 0.731 | 0.415 | 0.541 | 0.563 |

Test (chosen: raw, threshold 0.8):

| set | setting | falls caught | normal alarmed | macro-F1 |
|---|---|---|---|---|
| adult test | raw @ 0.5 | 30.0/36 | 5.0/36 (13.9%) | 0.900 |
| adult test | raw @ 0.8 | 30.0/36 | 1.0/36 (2.8%) | 0.912 |
| external | raw @ 0.5 | 6.0/6 | 1.0/7 (14.3%) | 0.973 |
| external | raw @ 0.8 | 6.0/6 | 1.0/7 (14.3%) | 0.954 |
| child synthetic test | raw @ 0.5 | 104.0/120 | 193.0/678 (28.5%) | 0.633 |
| child synthetic test | raw @ 0.8 | 89.0/120 | 116.0/678 (17.1%) | 0.692 |
| child test, legs hidden | raw @ 0.5 | 112.0/120 | 340.0/678 (50.1%) | 0.532 |
| child test, legs hidden | raw @ 0.8 | 109.0/120 | 222.0/678 (32.7%) | 0.642 |
| child test, strip hidden | raw @ 0.5 | 107.0/120 | 337.0/678 (49.7%) | 0.533 |
| child test, strip hidden | raw @ 0.8 | 92.0/120 | 260.0/678 (38.3%) | 0.582 |
| real children 36-71 mo (OpenPose) | raw @ 0.5 | - | 270.0/5337 (5.1%) | 0.987 |
| real children 36-71 mo (OpenPose) | raw @ 0.8 | - | 118.0/5337 (2.2%) | 0.994 |
