# F10/CUDA reference-gated near-mate pilot (pilot 5) — pre-registration

**Written before the run:** 2026-11-30
**Identity:** F10/CUDA replication of pilot 4. Same data, same reference-gated
loop, same validation/test split; only the model capacity and backend change.

## Question

Does a 9.8M-parameter F10 model, trained on the same reference-gated diverse
near-mate curriculum, improve held-out conversion beyond the F10 reference and
beyond the Micro pilot-4 result?

Pilot 4 (Micro) preserved reference conversion (30/128 vs 29/128) but did not
improve it. The Micro model matched the reference on mate-in-1/3/5 and could
not use the harder stages. This run tests whether capacity is the limiting
factor.

## Design

- Frozen F10 step-0 reference `e581369e...` (width 384, 12 heads, 8 core
  blocks, 9.8M parameters), generated on CPU and loaded on CUDA.
- The reference generates **all** self-play (`snapshot_policy =
  "frozenreference"`); the candidate only trains. No candidate-generated data.
- Same stages as pilot 4:
  - cycles 0-2: 134 mate-in-1 starts;
  - cycles 3-5: 314 mate-in-3 starts;
  - cycles 6-7: 345 all starts.
- 8 cycles × 64 games; 16 sims, argmax from ply 0, no root noise, solver off,
  64-ply cap; reuse-target budget (`replay_reuse_target = 2.0`), max 64
  updates/cycle; per-cycle candidates saved.
- Device CUDA, FP32, Micro/F10 preflight via `cuda-smoke` before the run.
- Validation: the 120-position canonically disjoint set from pilot 4.
- Final test: the untouched 128-position held-out set from pilot 3.
- Seed `20261206`; same start/validation/test positions as pilot 4.

## Criteria

1. Evaluate the F10 reference on the 128 final-test positions at 16 sims. This
   is the reference baseline for this run.
2. Evaluate all 8 per-cycle candidates on the 120 validation positions at 16
   sims; select the best (tie-break later cycle).
3. Evaluate the selected candidate on the 128 final-test positions at 16 sims.
4. **GO:** selected candidate ≥ F10 reference + **10 percentage points** on the
   final test.
5. **PARTIAL:** selected candidate ≥ F10 reference (preserved) but below +10
   points.
6. **NO-GO:** below the F10 reference.
7. Also report the comparison to the Micro reference (29/128) and pilot-4
   selected candidate (30/128). These are secondary; the F10 reference is the
   primary baseline.
8. Any audit, inference, or CUDA device failure invalidates the run. No CPU
   fallback for a claimed CUDA run.

## Commands (exact once the CUDA build is ready)

    export CUDA_PATH="$HOME/.local/share/Recur64/cuda/12.9.1"
    # The pilot NVRTC guard scans PATH/CUDA_PATH/bin; the user-space NVRTC
    # shared library is in CUDA_PATH/lib, so add lib to PATH too.
    export PATH="$CUDA_PATH/lib:$CUDA_PATH/bin:$PATH"
    export LD_LIBRARY_PATH="$CUDA_PATH/lib:${LD_LIBRARY_PATH:-}"

    ./target/release/recur64 cuda-smoke --config configs/experiments/f10-probe.toml \
        --output runs/f10-nearmate-pilot5/cuda-smoke
    ./target/release/recur64 pilot \
        --config configs/experiments/f10-nearmate-pilot5.toml \
        --run-dir runs/f10-nearmate-pilot5 --force

Validation/final evaluation uses `configs/experiments/f10-nearmate-eval.toml`
(CUDA, F10, 16 sims) and the existing `near-mate-baseline` command.

Replay/checkpoints stay under the gitignored `runs/` tree; compact evidence is
copied to this directory.
