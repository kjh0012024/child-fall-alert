#!/bin/bash
# Waits for the confidence experiment, then: occluded child TRAIN videos -> train_mix_vocc -> pilot training.
# Re-run to continue.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=$HOME/.cache/cv-train/venv/bin/python
TAR=$HOME/.cache/cv-train/datasets/omnifall_syn/omnifall-synthetic_av1.tar
export LSTC_MDA_DIR=$HOME/.cache/cv-train/LSTC-MDA
while pgrep -f "run_conf_gate.sh" > /dev/null; do sleep 120; done
d=ofsyn_child_vocc; mkdir -p $d
caffeinate -i $PY -I -u -B -W ignore scripts/prep_ofsyn_child.py "$TAR" data/omnifall_child_tables/clips_4000.csv \
  data/omnifall_child_tables/intervals_6590.csv $d --model yolo26s-pose.pt --occlude random --split train \
  --keep train_mix_child/labels.csv --clean ofsyn_child_yolo26s >> $d/run.log 2>&1
[[ -f train_mix_vocc/fall_times_child.csv ]] || { rm -rf train_mix_vocc; $PY -I -B scripts/add_video_occ.py train_mix_child $d ofsyn_child_yolo26s train_mix_vocc; }
for model in tcn shiftgcn; do
  for s in 0 1 2; do
    for cond in vocc vocc_occ; do
      [[ $model == shiftgcn && $cond == vocc ]] && continue        # ShiftGCN is slow here: only the full condition
      occ=0; [[ $cond == vocc_occ ]] && occ=0.5
      out=runs_final/local/${cond}_${model}_s$s
      if [[ -f $out/ext_preds.csv && ! -f $out/last.pt ]]; then echo "skip $out"; continue; fi
      mkdir -p $out; echo "start $out $(date '+%H:%M')"
      caffeinate -i $PY -u -W ignore scripts/train_cls.py train_mix_vocc --model $model --binary --win 3 --stride 0.5 --epochs 30 --bs 64 --seed $s \
        --occ $occ --out $out --falls data/fall_times_a09.csv 'data/A_02/evidence/*phase_QC.csv' train_mix_vocc/fall_times_child.csv --ext data/A_02 >> $out/train.log 2>&1
    done
  done
done
echo "video occlusion done $(date '+%H:%M')"
