#!/bin/bash
# V666 on the RTX 2050. Four pilots, then two confirmation arenas.
# A failed preflight, health stop, VRAM gate, or non-finite loss ends the driver.
set -euo pipefail
cd "C:/Users/Caitl/Desktop/Code Projects/Recur64"
source scripts/hp-cuda-env.sh
R=target-dev/release/recur64.exe
ROOT=runs/v666
mkdir -p "$ROOT"
# $$ is an MSYS pid. The watcher needs the outermost Windows bash pid.
powershell.exe -NoProfile -Command "(Get-CimInstance Win32_Process -Filter \"Name='bash.exe'\" | Where-Object { \$_.CommandLine -like '*v666-run.sh*' } | Sort-Object ProcessId | Select-Object -First 1 -ExpandProperty ProcessId)" > "$ROOT/driver.pid"
exec > >(tee -a "$ROOT/driver.log") 2>&1

echo "V666 start $(date -Iseconds) pid=$$"
test -f "$R" || { echo "STOP missing $R"; exit 1; }
powershell.exe -NoProfile -Command "(Get-FileHash -Algorithm SHA256 'target-dev/release/recur64.exe').Hash" | tee "$ROOT/binary.sha256"
WINPID=$(tr -d '\r\n ' < "$ROOT/driver.pid")
echo "windows pid=$WINPID"
powershell.exe -NoProfile -File scripts/v666-keep-awake.ps1 -ParentPid "$WINPID" >/dev/null 2>&1 &

"$R" doctor | tee "$ROOT/doctor.txt"
grep -q "cuda feature compiled   : true" "$ROOT/doctor.txt"

expect_digest() {
  local ckpt=$1 expect_sem=$2 expect_id=$3
  local out="$ROOT/preflight-$(basename "$ckpt").json"
  echo "digest $ckpt"
  "$R" model-digest --checkpoint "$ckpt" --output "$out"
  powershell.exe -NoProfile -File scripts/v666-check-digest.ps1 -JsonPath "$out" -Semantic "$expect_sem" -ModelId "$expect_id"
}

S1=17b0386992d760ab820c74e91fa573444a798ef4b9509f2f00a346c558f2cac5
S2=4e1beb4e1d5c4b9c875e1bf0dbee7689ac2ec50eddc9951f746fbefeeec7607e
expect_digest runs/hp-r15-p0-ref-r15-v2 "$S1" 385f4f27b5e9d0540d0ed8db7e5d89178432adfd9c562cb25d268c66e77c7965
expect_digest runs/hp-r15-p0-ref-r15-v2-r4 "$S1" 6c41aec0c95d861e8e01bfd20616bf9b71d361e01120d272ea568d7f38b0d580
expect_digest runs/hp-r15-p2-ref-s2-r1 "$S2" 942dad40ac05188c28f247f5e29106c8c2adec67c4b0dc93bd9bcd4e619ac072
expect_digest runs/hp-r15-p2-ref-s2-r4 "$S2" 6ee7b2b46e3e17713fcd54d004245510edbe5f54ae5d647e85432335940886b7

run_arm() {
  local name=$1
  local cfg=$2
  echo "ARM $name $(date -Iseconds)"
  echo "$name" > "$ROOT/current-arm.txt"
  if [ -f "$ROOT/$name/report/pilot.json" ]; then
    echo "ARM $name already has a report; applying the recorded gates"
  else
    "$R" pilot --config "$cfg" --run-dir "$ROOT/$name"
  fi
  powershell.exe -NoProfile -File scripts/v666-check-arm.ps1 -RunDir "$ROOT/$name"
  echo "ARM $name passed the recorded gates"
}

run_arm r1-s1 configs/hp/v666-r1-s1.toml
run_arm r4-s1 configs/hp/v666-r4-s1.toml
run_arm r1-s2 configs/hp/v666-r1-s2.toml
run_arm r4-s2 configs/hp/v666-r4-s2.toml

confirm() {
  local seed=$1
  local out="$ROOT/confirm/s$seed"
  mkdir -p "$out"
  echo "CONFIRM seed $seed $(date -Iseconds)"
  echo "confirm-s$seed" > "$ROOT/current-arm.txt"
  "$R" eval-arena \
    --config "configs/hp/v666-r1-s${seed}.toml" \
    --reference "$ROOT/r1-s${seed}/checkpoints/candidate" \
    --candidate "$ROOT/r4-s${seed}/checkpoints/candidate" \
    --reference-recurrence 1 \
    --candidate-recurrence 4 \
    --arena-games 192 \
    --seed-offset 100 \
    --rng-policy paired_common_v1 \
    --tree-policy root_player_v1 \
    --bucket-candidates \
    --early-adjudication off \
    --concurrency 8 \
    --max-batch 16 \
    --output "$out"
  powershell.exe -NoProfile -File scripts/v666-check-confirm.ps1 -JsonPath "$out/eval-arena.json"
}

confirm 1
confirm 2

date -Iseconds > "$ROOT/DONE.txt"
echo "V666 driver finished $(date -Iseconds)"
