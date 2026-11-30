# Staged closed-loop near-mate pilot (pilot 3) — pre-registration

**Written before the run:** 2026-11-29  
**Identity:** separate from D51 and pilots 1-2. This is the larger,
time-boxed attempt to make the near-mate curriculum actually improve held-out
conversion.

## Why this run

Pilot 2 established a strong data-quality result (31/96 decisive vs 0/96 for a
matched random strong-side control) but no held-out conversion gain
(2/16 vs 3/16 vs 2/16). The 64-sim diagnostic was also negative
(3/16 vs 5/16 vs 3/16). Two things were missing:

1. the trained candidate never generated self-play (no promotion), so training
   did not compound;
2. the flat 1/3/5/7 mix contained many positions the Micro converter could not
   use, producing many draw labels.

Pilot 3 fixes both.

## Treatment: staged reverse curriculum + closed loop

- 384 verified near-mate **train** positions (192 KQvK + 192 KRvK) from the
  larger 256-per-family corpus (`nearmate-v2`, seed `20261201`). The 128
  held-out positions (64 per family) are untouched.
- 8 cycles × 64 games = 512 games.
- Stages by cycle:
  - cycles 0-1: only mate-in-1 train positions (52);
  - cycles 2-4: mate-in-1 + mate-in-3 train positions (182);
  - cycles 5-7: all 384 train positions.
- `snapshot_policy = "always_candidate"` (experimental): each cycle's candidate
  generates the next cycle's self-play. The arena is recorded but does not gate
  the snapshot. This is not a mainline default.
- `fixed_updates_per_cycle = 64`, train batch 16 = 1,024 examples/cycle
  (8,192 examples total).
- 16 sims, argmax from ply 0, no root noise, solver off, 64-ply cap, Micro
  width 192, same frozen step-0 reference `7556657b...`, seed `20261201`.

## Control: matched closed-loop random strong-side starts

- 384 uniform random legal KQ/KR positions, strong side to move, explicitly
  **not** forced mates within 7 plies (`nearmate_random_control_v1`, seed
  `20261201`). 192 KQ + 192 KR.
- Same 8 × 64 games, 16 sims, fixed 64 updates/cycle, same reference, same
  `always_candidate` loop. Only the start set differs.

## Primary criteria

### A. Data quality (screening)

Over all 512 curriculum games:
1. decisive share = `decisive / games`;
2. stronger-side conversion share = `stronger_side_wins / games`.

**Data-quality GO** if both treatment shares are at least **+0.15 absolute**
above control, with clean audits and zero inference errors in every cycle.

### B. Held-out conversion (the thing that matters)

Evaluate the final candidate of each arm and the shared reference on the 128
held-out near-mate positions (64 per family) at 16 sims, argmax from ply 0,
solver off, 32-ply cap.

**Held-out GO ("it worked")** if the treatment candidate's delivered count is:
- at least **+10 percentage points** above the control candidate, and
- at least **+10 percentage points** above the shared reference,

with clean audits. On 128 positions, +10 points is about 13 games.

A secondary 64-sim evaluation on the same 128 positions will be reported if
time permits; it is descriptive, not gating.

## Decision

- **Held-out GO** = the curriculum worked at this scale; propose a longer
  confirmation and, if available, an F10/CUDA replication.
- **Data-quality GO only** = the curriculum still produces useful labels but
  does not transfer; inspect training/losses and consider model capacity or
  F10.
- **Neither** = no-go for this Micro configuration; stop scaling it.
- No Elo/strength claim. The arena is instrumentation only. Any audit/inference
  failure invalidates the run.

## Commands

    ./target/release/recur64 near-mate \
        --config configs/experiments/nearmate-v2.toml \
        --output runs/nearmate-v2

    ./target/release/recur64 near-mate-control \
        --output runs/nearmate-control-v2 \
        --per-family 192 --max-mate-plies 7 --seed 20261201

    ./target/release/recur64 pilot \
        --config configs/experiments/nearmate-pilot3-treat.toml \
        --run-dir runs/nearmate-pilot3-treat --force

    ./target/release/recur64 pilot \
        --config configs/experiments/nearmate-pilot3-control.toml \
        --run-dir runs/nearmate-pilot3-control --force

    # held-out evaluation
    ./target/release/recur64 near-mate-baseline ... \
        --split held_out --positions-per-family 64 --ply-cap 32 --seed 0

Both runs are time-boxed to 120 minutes each. Generated artifacts stay under
`runs/` (gitignored); compact evidence is copied here after the run.
