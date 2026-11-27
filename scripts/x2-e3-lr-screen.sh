#!/bin/bash
# X2-E3 learning-rate screen. Sequential arm, tune set only.
# Does not read confirm.json. Pre-registration: docs/HP_X2_EXPERIMENTS.md X2-E3.
# Pick the highest final T2 top-1, then the lower T2 CE. Do not use train loss.
set -euo pipefail
cd "C:/Users/Caitl/Desktop/Code Projects/Recur64"
source scripts/hp-cuda-env.sh
R=target-dev/release/recur64.exe
test -f "$R" || { echo "missing $R" >&2; exit 1; }
mkdir -p runs/x2/e3/lr
for lr in 3e-5 1e-4 3e-4; do
  tag=${lr}
  echo "screen lr=$lr"
  "$R" x2 train \
    --config configs/x2_e3_sequential_cuda.toml \
    --train runs/x2/data/train.json \
    --tune runs/x2/data/tune.json \
    --out "runs/x2/e3/lr/seq-lr$tag" \
    --budget fixed_2 \
    --updates 300 \
    --lr "$lr" \
    --seed 1 \
    --eval-every 100 \
    --warmup 30 \
    --value-weight 0.1 \
    --batch-positions 128 \
    --micro-batch 32 \
    > "runs/x2/e3/lr/seq-lr$tag.log" 2>&1
  test -f "runs/x2/e3/lr/seq-lr$tag/tune-summary.json"
done
echo DONE > runs/x2/e3/lr/done.txt
echo "screen finished; pick LR from tune-summary.json T2 before any confirm eval"
