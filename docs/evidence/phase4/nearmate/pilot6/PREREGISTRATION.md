# F10 LR/dose sweep (pilot 6) — pre-registration

**Written before the run:** 2026-11-30
**Identity:** final bounded recipe sweep after F10 pilot 5 failed (selected
21/128 vs F10 reference 32/128).

## Question

Is the F10 degradation caused by too-high learning rate or too-large update
dose? With short, reference-gated runs, can any LR/dose candidate beat the F10
reference on validation?

## Design

Six F10/CUDA runs, all with the frozen F10 reference `e581369e...` generating
all self-play (`snapshot_policy = "frozenreference"`). The candidate only
trains; no candidate-generated data.

| factor | values |
|---|---|
| learning rate | 3e-5, 7.5e-5, 1.5e-4 |
| max updates/cycle | 8, 16 |
| cycles | 3 |
| games/cycle | 32 |
| stages | 1 cycle mate-in-1 (134 starts), 1 cycle mate-in-3 (314), 1 cycle all (345) |
| search | 16 sims, argmax from ply 0, no root noise, solver off, 64-ply cap |
| budget | reuse target 2.0, `max_updates` 8/16, planned 24/48, warm-up 2/4 |

This is a compressed full curriculum with a very small training dose. The
per-cycle candidates are saved. The validation set is the 120 canonically clean
positions from pilot 4; the final test is the untouched 128 positions from
pilot 3.

## Decision rule

1. Evaluate the **final candidate (cycle 2)** of each of the 6 runs on the 120
   validation positions at 16 sims.
2. Reference baseline on the same validation set: **20/120** (F10 pilot 5).
3. If no candidate exceeds 20/120, **keep the F10 reference** and stop the
   near-mate training line. Do not run the final test.
4. If one or more candidates exceed 20/120:
   - **GO** if the best validation candidate is ≥ **32/120** (reference + 10
     points): run the 128 final test and compare to the F10 reference 32/128.
   - **PARTIAL** if the best is 21-31/120: run the final test and report, but
     no scaling claim.
   - **NO-GO** if none exceeds 20.
5. Any audit/inference/CUDA failure invalidates the run.
6. No strength/Elo claim; this is a recipe screen.

## Commands

    export CUDA_PATH="$HOME/.local/share/Recur64/cuda/12.9.1"
    export PATH="$CUDA_PATH/lib:$CUDA_PATH/bin:$PATH"
    export LD_LIBRARY_PATH="$CUDA_PATH/lib:${LD_LIBRARY_PATH:-}"

    for cfg in configs/experiments/f10-nearmate-sweep-*.toml; do
      name=$(basename "$cfg" .toml)
      ./target/release/recur64 pilot --config "$cfg" \
        --run-dir "runs/$name" --force
    done

    # validation for each final candidate
    ./target/release/recur64 near-mate-baseline \
      --positions docs/evidence/phase4/nearmate/pilot4/corpus/validation.jsonl \
      --config configs/experiments/f10-nearmate-eval.toml \
      --checkpoint "runs/$name/checkpoints/candidate" \
      --output "runs/f10-nearmate-sweep-validation/$name.json" \
      --label "sweep-$name" --split held_out --positions-per-family 64 \
      --ply-cap 32 --seed 0

Replay/checkpoints stay under the gitignored `runs/` tree; compact evidence is
copied here.
