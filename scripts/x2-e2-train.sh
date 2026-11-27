#!/bin/bash
# X2-E2 six trainings. Tune eval only. Does not read confirm.json.
# Usage: scripts/x2-e2-train.sh <lr>
# The learning rate is the one chosen by the X2-E2 tune rule.
set -euo pipefail
cd "C:/Users/Caitl/Desktop/Code Projects/Recur64"
source scripts/hp-cuda-env.sh
LR=${1:?pass the learning rate chosen on the tune screen}
R=target-dev/release/recur64.exe
test -f "$R" || { echo "missing $R" >&2; exit 1; }
test -f runs/x2/e2/lr/done.txt || { echo "LR screen is not done" >&2; exit 1; }
mkdir -p runs/x2/e2/main
echo "$LR" > runs/x2/e2/main/chosen-lr.txt

train_one() {
  local name=$1 budget=$2 seed=$3
  echo "train $name seed=$seed budget=$budget lr=$LR"
  "$R" x2 train \
    --config "configs/x2_${name}_cuda.toml" \
    --train runs/x2/data/train.json \
    --tune runs/x2/data/tune.json \
    --out "runs/x2/e2/main/${name}-s${seed}" \
    --budget "$budget" \
    --updates 300 \
    --lr "$LR" \
    --seed "$seed" \
    --eval-every 100 \
    --warmup 30 \
    --value-weight 0.1 \
    --batch-positions 128 \
    --micro-batch 32 \
    > "runs/x2/e2/main/${name}-s${seed}.log" 2>&1
  test -f "runs/x2/e2/main/${name}-s${seed}/tune-summary.json"
}

for seed in 1 2; do
  train_one rootonly fixed_1 "$seed"
  train_one allinfo fixed_1 "$seed"
  train_one progressive uniform_1_4_v1 "$seed"
done
echo DONE > runs/x2/e2/main/done.txt
echo "trainings finished; confirm is a separate script"
