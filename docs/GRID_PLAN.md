# Grid — build order

The protocol is `docs/GRID_PREREG.md`. This file is the order of work.
A later ticket does not start until the earlier ticket's tests have passed.
Training status stays NOT RUN until G2 has passed and the learning-rate
choice is committed.

## G0 — data contract

Done in the commit that adds this plan.

- Crate `recur64-grid`, standard library only. No Burn, no chess crate.
- Files: `crates/recur64-grid/src/{lib,rng,maze,split}.rs`,
  `crates/recur64-grid/tests/seal.rs`, `data/grid/{train,tune,confirm}.rg01`.
- Tests: label contract, pinned SplitMix sequence, byte-identical
  regeneration, sha256 seals, no shared maze across splits, confirm
  legal-uniform baseline 0.332194.
- Prohibited: a model, a CUDA call, a training loop, a second task.

## G1 — the network, on CPU

Objective: one module that runs arm F and arm R from the same weights, with
a nonzero fast-module gradient at R=4.

- Owns new files under `crates/recur64-model` for the grid network, or a
  new `crates/recur64-grid-model` if keeping it out of the chess model is
  cleaner. It does not edit chess forward paths.
- The input is the 1,536 feature bytes from `features`. Degree, distance,
  and the label's sibling fields in the split record are not inputs.
- Acceptance: a unit test shows arm F and arm R share one parameter vector;
  a unit test shows the fast-block gradient at R=4 is nonzero on one sample;
  the printed unique count is at most 2,000,000 and is written into the
  run note before G2.
- Prohibited: loading `confirm.rg01` from this test, disabling the gradient
  check, detaching the fast state, adding a second segment.
- Stop if the gradient is zero. Do not proceed to CUDA.

## G2 — one CUDA step

Objective: both arms execute one optimizer step on this RTX 2050.

- Build `--features cuda` only. Fusion and autotune stay off.
- Record the binary hash, the git revision, the unique parameter count, the
  loss, and the peak VRAM for each arm.
- Acceptance: both losses finite, parameter counts equal, both peaks at or
  below 3,072 MB, and the device string is the RTX 2050.
- Stop if any of those fail. Do not shrink the batch. Do not fall back to
  CPU. Do not turn fusion on for one arm.

## G3 — learning-rate screen

Objective: freeze one shared rate from the tune file.

- 200 updates, batch 64, seed 1, rates 1e-3, 3e-4, and 1e-4, both arms.
- The rule in the prereg picks the rate. The commit that records the rate
  happens before G4, and it contains no confirm accuracy.
- Stop if a loss is non-finite or VRAM exceeds 3,072 MB. The failed rate is
  not replaced by a rate that was not in the list.

## G4 — the comparison

Objective: 1,000 updates per arm from one initialization, then one confirm
pass each.

- Wall cap 45 minutes per arm. A cap kill is STOP, and the cap is not raised.
- Write `docs/GRID_RESULTS.md` only after the confirm file has been scored.
  The heading is MEASURED. It includes the paired mean, the Wald interval,
  both accuracies, the 0.332194 null, the step-1/2/4 diagnostic, the
  parameter count, the peak VRAM, and the binary hash.
- Prohibited: a second seed, a change of R, a second segment, another look
  at confirm, editing G0 hashes, editing the V666 or X2 tables.

## Rules for every ticket

- The master specification is not rewritten to match a grid result.
- Chess self-play and the V666 driver are not extended.
- A passing CPU test is not a CUDA result. A finite loss is not a FULL GO.
- Confirm stays sealed until G4.
