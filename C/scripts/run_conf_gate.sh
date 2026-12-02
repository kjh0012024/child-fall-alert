#!/bin/bash
# 1) occluded copies of the synthetic child VAL videos  2) the low-confidence-joint experiment. Re-run to continue.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=$HOME/.cache/cv-train/venv/bin/python
TAR=$HOME/.cache/cv-train/datasets/omnifall_syn/omnifall-synthetic_av1.tar
export LSTC_MDA_DIR=$HOME/.cache/cv-train/LSTC-MDA
for kind in lower pillar; do
  d=ofsyn_child_occ_${kind}_val; mkdir -p $d
  caffeinate -i $PY -I -u -B -W ignore scripts/prep_ofsyn_child.py "$TAR" data/omnifall_child_tables/clips_4000.csv \
    data/omnifall_child_tables/intervals_6590.csv $d --model yolo26s-pose.pt --occlude $kind --split val --clean ofsyn_child_yolo26s >> $d/run.log 2>&1
  tail -n 1 $d/run.log
done
caffeinate -i $PY -I -u -B -W ignore scripts/conf_gate.py runs_final/conf_gate.md
echo "conf gate done $(date '+%H:%M')"
