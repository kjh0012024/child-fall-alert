#!/bin/bash
# Mac experiment runner. Safe to run again after a shutdown: finished runs are skipped and an
# interrupted one continues from its last epoch.     bash scripts/run_local.sh setup | lstc | cpu
set -e
cd "$(dirname "$0")/.."
W="$HOME/.cache/cv-train"; PY="$W/venv/bin/python"       # outside /tmp so it survives a reboot
export PYTHONUNBUFFERED=1 LSTC_MDA_DIR="$W/LSTC-MDA"

train() {  # run_name model [extra options]
  local out=runs_a09/$1 model=$2; shift 2
  [ -f $out/ext_preds.csv ] && [ ! -f $out/last.pt ] && return 0
  mkdir -p $out; echo "$(date +%H:%M) start $out"
  $PY scripts/train_cls.py upfall_A09_child --binary --win 3 --falls data/fall_times_a09.csv "data/A_02/evidence/*phase_QC.csv" \
    --ext data/A_02 --bs 64 --epochs 30 --model $model --out $out "$@" >> $out/train.log 2>&1
  echo "$(date +%H:%M) done  $out"
}

case "$1" in
setup)
  mkdir -p "$W"
  [ -x "$PY" ] || python3.12 -m venv "$W/venv"
  "$W/venv/bin/pip" install -q torch==2.15.0 ultralytics==8.4.216 timm==1.0.31 onnxruntime==1.31.1 onnx onnxscript matplotlib
  [ -d "$LSTC_MDA_DIR" ] || git clone -q --depth 1 https://github.com/xiaobaoxia/LSTC-MDA "$LSTC_MDA_DIR"
  $PY scripts/test_all.py ;;
lstc)
  train lstc_adult_child_s0 lstc --lr 3e-4 --device cpu --seed 0     # slow (hours): Colab is faster
  train lstc_adult_s0       lstc --lr 3e-4 --device cpu --seed 0 --no-child
  echo "lstc finished" ;;
cpu)
  for seed in 0 1 2; do
    train tcn_adult_child_s$seed      tcn      --seed $seed
    train tcn_adult_s$seed            tcn      --seed $seed --no-child
    train tcnwin_adult_child_s$seed   tcn      --seed $seed --center window
    train shift_adult_child_s$seed    shiftgcn --seed $seed
    train shift_adult_s$seed          shiftgcn --seed $seed --no-child
    train shiftwin_adult_child_s$seed shiftgcn --seed $seed --center window
  done
  $PY -I scripts/eval_coco.py "$W/coco" runs_pose_coco
  echo "cpu finished" ;;
*) echo "usage: bash scripts/run_local.sh setup|lstc|cpu"; exit 1 ;;
esac
