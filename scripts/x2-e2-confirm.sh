#!/bin/bash
# X2-E2 confirm evaluation. Run only after the X2-E2 pre-registration is on
# origin and scripts/x2-e2-train.sh has written runs/x2/e2/main/done.txt.
set -euo pipefail
cd "C:/Users/Caitl/Desktop/Code Projects/Recur64"
source scripts/hp-cuda-env.sh
R=target-dev/release/recur64.exe
test -f "$R" || { echo "missing $R" >&2; exit 1; }
test -f runs/x2/e2/main/done.txt || { echo "trainings are not done" >&2; exit 1; }
mkdir -p runs/x2/e2/main

for seed in 1 2; do
  for name in rootonly allinfo progressive; do
    echo "confirm $name seed=$seed"
    "$R" x2 eval \
      --config "configs/x2_${name}_cuda.toml" \
      --data runs/x2/data/confirm.json \
      --checkpoint "runs/x2/e2/main/${name}-s${seed}" \
      --json-out "runs/x2/e2/main/${name}-s${seed}-confirm.json" \
      > "runs/x2/e2/main/${name}-s${seed}-eval.log" 2>&1
  done
done

"$R" x2 analyze \
  --prog runs/x2/e2/main/progressive-s1-confirm.json \
  --prog runs/x2/e2/main/progressive-s2-confirm.json \
  --allinfo runs/x2/e2/main/allinfo-s1-confirm.json \
  --allinfo runs/x2/e2/main/allinfo-s2-confirm.json \
  --root runs/x2/e2/main/rootonly-s1-confirm.json \
  --root runs/x2/e2/main/rootonly-s2-confirm.json \
  --json-out runs/x2/e2/main/analysis.json \
  | tee runs/x2/e2/main/analysis.txt

echo DONE > runs/x2/e2/main/confirm-done.txt
