#!/bin/bash
# Corrected v2 experiment: train and evaluate Direct/Steps/Copy on the clean
# permutation dataset.  Must be launched inside the interactive L40S allocation
# with srun --jobid=<id> --overlap.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$ROOT/project/configs/env.sh"
cd "$ROOT" || exit 1

SEED=${1:?usage: run_seed_v2.sh SEED}
METHODS=${2:-"direct steps copy"}
DATA_DIR="$ROOT/project/data/clean-permutation-v2"
EXP_DIR="$ROOT/project/experiments/v2_clean"
CKPT_DIR="$ROOT/project/checkpoints/v2_clean"
mkdir -p "$EXP_DIR"/{metrics,logs} "$CKPT_DIR"

if [ ! -f "$DATA_DIR/manifest.json" ]; then
  .venv/bin/python project/scripts/generate_data_v2.py
fi

for method in $METHODS; do
  echo "===== [$(date -Is)] v2 train $method seed=$SEED ====="
  .venv/bin/python project/scripts/train.py \
      --config "$EXP_DIR/configs/train_${method}.json" \
      --method "$method" --seed "$SEED" \
      --data-dir "$DATA_DIR" \
      --output-dir "$CKPT_DIR/${method}_seed${SEED}" \
      --dataset-version clean-permutation-v2 \
      > "$EXP_DIR/logs/train_${method}_seed${SEED}.log" 2>&1
  rc=$?
  if [ $rc -ne 0 ]; then echo "TRAIN_FAILED $method seed=$SEED rc=$rc"; exit $rc; fi

  echo "===== [$(date -Is)] v2 evaluate $method seed=$SEED ====="
  .venv/bin/python project/scripts/evaluate.py \
      --method "$method" --seed "$SEED" \
      --data-dir "$DATA_DIR" --metrics-dir "$EXP_DIR/metrics" \
      --checkpoint-dir "$CKPT_DIR" \
      --splits seen_test unseen_test primitive_test \
      --ops-version v2 \
      --batch-size 32 --max-new-tokens 32 \
      > "$EXP_DIR/logs/eval_${method}_seed${SEED}.log" 2>&1
  rc=$?
  if [ $rc -ne 0 ]; then echo "EVAL_FAILED $method seed=$SEED rc=$rc"; exit $rc; fi

  echo "===== [$(date -Is)] v2 intervene $method seed=$SEED ====="
  .venv/bin/python project/scripts/intervene_v2.py \
      --method "$method" --seed "$SEED" \
      --data-dir "$DATA_DIR" --metrics-dir "$EXP_DIR/metrics" \
      --checkpoint-dir "$CKPT_DIR" \
      --batch-size 32 --max-new-tokens 24 \
      > "$EXP_DIR/logs/intervention_${method}_seed${SEED}.log" 2>&1
  rc=$?
  if [ $rc -ne 0 ]; then echo "INTERVENTION_FAILED $method seed=$SEED rc=$rc"; exit $rc; fi
done
echo "ALL_DONE_v2 seed=$SEED"
