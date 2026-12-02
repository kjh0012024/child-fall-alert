#!/bin/bash
# After scripts/reextract_yolo.py: TCN and ShiftGCN-style, 3 seeds, on MediaPipe vs YOLO26 poses of the same clips.
# Waits for a running extraction. Re-run to continue: finished runs are skipped, partial ones resume.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=$HOME/.cache/cv-train/venv/bin/python
export LSTC_MDA_DIR=$HOME/.cache/cv-train/LSTC-MDA
while pgrep -f "reextract_yolo.py --model" > /dev/null; do sleep 60; done
n=$(find upfall_A09_yolo26/poses -name '*.npz' ! -name '*.tmp.npz' | wc -l | tr -d ' ')
[[ $n == 428 && -f upfall_A09_yolo26/labels.csv ]] || { echo "extraction incomplete: $n/428 clips. Re-run reextract_yolo.py first."; exit 1; }
$PY -W ignore scripts/yolo26_compare.py matched
for model in tcn shiftgcn; do
  for s in 0 1 2; do
    for src in yolo mp; do
      data=upfall_A09_yolo26; [[ $src == mp ]] && data=upfall_A09_mp_matched
      out=runs_yolo26/${src}_${model}_s$s
      if [[ -f $out/ext_preds.csv && ! -f $out/last.pt ]]; then echo "skip $out"; continue; fi
      mkdir -p $out; echo "start $out $(date '+%H:%M')"
      $PY -u -W ignore scripts/train_cls.py $data --model $model --binary --win 3 --stride 0.5 --epochs 30 --bs 64 --seed $s --out $out \
        --falls data/fall_times_a09.csv 'data/A_02/evidence/*phase_QC.csv' --ext data/A_02 >> $out/train.log 2>&1
    done
  done
  $PY -W ignore scripts/yolo26_compare.py eval runs_yolo26      # partial table as soon as a model is done
done
$PY -W ignore scripts/results.py runs_yolo26 > /dev/null
echo "all done $(date '+%H:%M')"
