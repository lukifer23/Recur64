#!/bin/bash
# X2-E3 six trainings. Tune eval only. Does not read confirm.json.
# Usage: scripts/x2-e3-train.sh <lr>
# The learning rate must be the one written to runs/x2/e3/lr/chosen-lr.txt
# by the tune rule (highest sequential T2 top-1, then lower T2 CE).
set -euo pipefail
cd "C:/Users/Caitl/Desktop/Code Projects/Recur64"
source scripts/hp-cuda-env.sh
LR=${1:?pass the learning rate chosen on the tune screen}
R=target-dev/release/recur64.exe
test -f "$R" || { echo "missing $R" >&2; exit 1; }
test -f runs/x2/e3/lr/done.txt || { echo "LR screen is not done" >&2; exit 1; }
test -f runs/x2/e3/lr/chosen-lr.txt || { echo "chosen-lr.txt is missing" >&2; exit 1; }
CHOSEN=$(tr -d '[:space:]' < runs/x2/e3/lr/chosen-lr.txt)
test "$LR" = "$CHOSEN" || { echo "argument $LR does not match chosen-lr.txt ($CHOSEN)" >&2; exit 1; }
mkdir -p runs/x2/e3/main

train_one() {
  local name=$1 seed=$2
  echo "train $name seed=$seed budget=fixed_2 lr=$LR"
  "$R" x2 train \
    --config "configs/x2_e3_${name}_cuda.toml" \
    --train runs/x2/data/train.json \
    --tune runs/x2/data/tune.json \
    --out "runs/x2/e3/main/${name}-s${seed}" \
    --budget fixed_2 \
    --updates 300 \
    --lr "$LR" \
    --seed "$seed" \
    --eval-every 100 \
    --warmup 30 \
    --value-weight 0.1 \
    --batch-positions 128 \
    --micro-batch 32 \
    > "runs/x2/e3/main/${name}-s${seed}.log" 2>&1
  test -f "runs/x2/e3/main/${name}-s${seed}/tune-summary.json"
}

for seed in 1 2; do
  train_one root "$seed"
  train_one blind "$seed"
  train_one sequential "$seed"
done
echo DONE > runs/x2/e3/main/done.txt
echo "trainings finished; confirm is a separate script"
