# Candidate selection (validation) and adoption check

## Validation macro-F1, mean over runs

| model (runs) | threshold | val | val child legs hidden | val child strip hidden | mean of 3 |
|---|---|---|---|---|---|
| current lstc_yolo_s0 (1) | 0.5 | 0.792 | 0.572 | 0.581 | 0.648 |
| current lstc_yolo_s0 (1) | 0.8 | 0.785 | 0.663 | 0.648 | 0.699 |
| LSTC adult+aug (3) | 0.5 | 0.826 | 0.587 | 0.599 | 0.671 |
| LSTC adult+aug (3) | 0.8 | 0.832 | 0.708 | 0.624 | 0.721 |
| LSTC adult+child (3) | 0.5 | 0.930 | 0.752 | 0.677 | 0.786 |
| LSTC adult+child (3) | 0.8 | 0.908 | 0.787 | 0.692 | 0.795 |
| LSTC adult+child+aug (3) | 0.5 | 0.937 | 0.781 | 0.749 | 0.822 |
| LSTC adult+child+aug (3) | 0.8 | 0.906 | 0.810 | 0.760 | 0.825 |
| LSTC adult+child+videoocc (3) | 0.5 | 0.923 | 0.737 | 0.737 | 0.799 |
| LSTC adult+child+videoocc (3) | 0.8 | 0.908 | 0.764 | 0.757 | 0.810 |
| LSTC adult+child+videoocc+aug (3) | 0.5 | 0.940 | 0.778 | 0.776 | 0.831 |
| LSTC adult+child+videoocc+aug (3) | 0.8 | 0.919 | 0.812 | 0.778 | 0.836 |
| LSTC adult+child+videoocc+aug+hard (3) | 0.5 | 0.931 | 0.801 | 0.769 | 0.834 |
| LSTC adult+child+videoocc+aug+hard (3) | 0.8 | 0.887 | 0.823 | 0.763 | 0.824 |
| LSTC win (3) | 0.5 | 0.937 | 0.788 | 0.801 | 0.842 |
| LSTC win (3) | 0.8 | 0.917 | 0.803 | 0.781 | 0.834 |
| LSTC clean (3) | 0.5 | 0.931 | 0.791 | 0.789 | 0.837 |
| LSTC clean (3) | 0.8 | 0.902 | 0.800 | 0.779 | 0.827 |
| LSTC winclean (3) | 0.5 | 0.934 | 0.793 | 0.800 | 0.842 |
| LSTC winclean (3) | 0.8 | 0.914 | 0.799 | 0.769 | 0.827 |
