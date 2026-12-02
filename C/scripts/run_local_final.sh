#!/bin/bash
# Mac-sized check of the new training conditions with TCN and ShiftGCN-style (LSTC runs on Colab). Re-run to continue.
# Baseline "adult, no augmentation" is runs_yolo26/yolo_{tcn,shiftgcn}_s*.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=$HOME/.cache/cv-train/venv/bin/python
for model in tcn shiftgcn; do
  for s in 0 1 2; do
    for cond in adult_occ mix mix_occ; do
      data=upfall_A09_yolo26; [[ $cond == mix* ]] && data=train_mix_child
      occ=0; [[ $cond == *occ ]] && occ=0.5
      falls=(data/fall_times_a09.csv 'data/A_02/evidence/*phase_QC.csv'); [[ $data == train_mix_child ]] && falls+=(train_mix_child/fall_times_child.csv)
      out=runs_final/local/${cond}_${model}_s$s
      if [[ -f $out/ext_preds.csv && ! -f $out/last.pt ]]; then echo "skip $out"; continue; fi
      mkdir -p $out; echo "start $out $(date '+%H:%M')"
      caffeinate -i $PY -u -W ignore scripts/train_cls.py $data --model $model --binary --win 3 --stride 0.5 --epochs 30 --bs 64 --seed $s \
        --occ $occ --out $out --falls "${falls[@]}" --ext data/A_02 >> $out/train.log 2>&1
    done
  done
done
echo "all done $(date '+%H:%M')"
