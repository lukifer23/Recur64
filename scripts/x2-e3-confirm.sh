#!/bin/bash
# X2-E3 confirm evaluation. Run only after the X2-E3 pre-registration is on
# origin and scripts/x2-e3-train.sh has written runs/x2/e3/main/done.txt.
# Do not pass --thoughts. The config query_k is the matched budget.
set -euo pipefail
cd "C:/Users/Caitl/Desktop/Code Projects/Recur64"
source scripts/hp-cuda-env.sh
R=target-dev/release/recur64.exe
test -f "$R" || { echo "missing $R" >&2; exit 1; }
test -f runs/x2/e3/main/done.txt || { echo "trainings are not done" >&2; exit 1; }
mkdir -p runs/x2/e3/main

for seed in 1 2; do
  for name in root blind sequential; do
    echo "confirm $name seed=$seed"
    "$R" x2 eval \
      --config "configs/x2_e3_${name}_cuda.toml" \
      --data runs/x2/data/confirm.json \
      --checkpoint "runs/x2/e3/main/${name}-s${seed}" \
      --json-out "runs/x2/e3/main/${name}-s${seed}-confirm.json" \
      > "runs/x2/e3/main/${name}-s${seed}-eval.log" 2>&1
  done
done

"$R" x2 analyze \
  --k 2 \
  --prog runs/x2/e3/main/sequential-s1-confirm.json \
  --prog runs/x2/e3/main/sequential-s2-confirm.json \
  --allinfo runs/x2/e3/main/blind-s1-confirm.json \
  --allinfo runs/x2/e3/main/blind-s2-confirm.json \
  --root runs/x2/e3/main/root-s1-confirm.json \
  --root runs/x2/e3/main/root-s2-confirm.json \
  --json-out runs/x2/e3/main/analysis.json \
  | tee runs/x2/e3/main/analysis.txt

echo DONE > runs/x2/e3/main/confirm-done.txt
