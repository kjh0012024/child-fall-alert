# Data, weights and licenses

Not included in this repository: datasets, extracted skeletons, trained weights, videos.

| Item | Source | Note |
|---|---|---|
| Adult falls | UP-Fall | see the dataset's own license |
| Synthetic child falls | OmniFall | CC BY-NC (non-commercial) |
| Real children (normal motions only) | GigaDB, OpenPose keypoints | normal motions only, used for false-alarm checks |
| Pose model | Ultralytics YOLO26-Pose | check the Ultralytics license before commercial use |
| Classifier code | [LSTC-MDA](https://github.com/xiaobaoxia/LSTC-MDA) | not copied here; clone it and set `LSTC_MDA_DIR` |

Trained weights (`deploy/vocc_occ_s{0,1,2}.pt`, 22 MB each) are not tracked; publish them as release files if needed.
Scripts expect the original folder layout (paths are relative to the repository root), so the data folders
must be recreated before they run.
