#!/bin/bash
# Re-extract the synthetic child TEST videos twice, with a grey box over the legs / a vertical strip. Re-run to continue.
set -euo pipefail
cd "$(dirname "$0")/.."
TAR=$HOME/.cache/cv-train/datasets/omnifall_syn/omnifall-synthetic_av1.tar
for kind in lower pillar; do
  mkdir -p ofsyn_child_occ_$kind
  caffeinate -i ~/.cache/cv-train/venv/bin/python -I -u -B -W ignore scripts/prep_ofsyn_child.py "$TAR" \
    data/omnifall_child_tables/clips_4000.csv data/omnifall_child_tables/intervals_6590.csv ofsyn_child_occ_$kind \
    --model yolo26s-pose.pt --occlude $kind --clean ofsyn_child_yolo26s >> ofsyn_child_occ_$kind/run.log 2>&1
done
echo "occluded extraction done $(date '+%H:%M')"
