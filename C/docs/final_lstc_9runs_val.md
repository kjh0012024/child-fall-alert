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
