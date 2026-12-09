#!/bin/bash
# Train and evaluate all three supervision methods for one paired seed.
# Must be executed inside the allocated L40S interactive job.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$ROOT/project/configs/env.sh"
cd "$ROOT" || exit 1
mkdir -p project/outputs/logs project/outputs/metrics

SEED=${1:?usage: run_seed.sh SEED}
METHODS=${2:-"direct steps copy"}

.venv/bin/python project/scripts/generate_diagnostic.py >/dev/null

for method in $METHODS; do
  echo "===== [$(date -Is)] train $method seed=$SEED ====="
  .venv/bin/python project/scripts/train.py \
      --config "project/configs/train_${method}.json" \
      --method "$method" --seed "$SEED" \
      >> "project/outputs/logs/train_${method}_seed${SEED}.log" 2>&1
  rc=$?
  if [ $rc -ne 0 ]; then echo "TRAIN_FAILED $method seed=$SEED rc=$rc"; exit $rc; fi

  echo "===== [$(date -Is)] evaluate $method seed=$SEED ====="
  .venv/bin/python project/scripts/evaluate.py \
      --method "$method" --seed "$SEED" \
      --batch-size 32 --max-new-tokens 32 \
      > "project/outputs/logs/eval_${method}_seed${SEED}.log" 2>&1
  rc=$?
  if [ $rc -ne 0 ]; then echo "EVAL_FAILED $method seed=$SEED rc=$rc"; exit $rc; fi

  echo "===== [$(date -Is)] diagnostic $method seed=$SEED ====="
  .venv/bin/python project/scripts/evaluate.py \
      --method "$method" --seed "$SEED" --splits diagnostic \
      --batch-size 32 --max-new-tokens 32 \
      >> "project/outputs/logs/eval_${method}_seed${SEED}.log" 2>&1
  rc=$?
  if [ $rc -ne 0 ]; then echo "DIAGNOSTIC_FAILED $method seed=$SEED rc=$rc"; exit $rc; fi

  echo "===== [$(date -Is)] intervene $method seed=$SEED ====="
  .venv/bin/python project/scripts/intervene.py \
      --method "$method" --seed "$SEED" \
      --batch-size 32 --max-new-tokens 32 \
      > "project/outputs/logs/intervention_${method}_seed${SEED}.log" 2>&1
  rc=$?
  if [ $rc -ne 0 ]; then echo "INTERVENTION_FAILED $method seed=$SEED rc=$rc"; exit $rc; fi
done
echo "ALL_DONE seed=$SEED"
