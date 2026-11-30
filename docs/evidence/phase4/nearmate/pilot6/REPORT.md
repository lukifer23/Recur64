# F10 LR/dose sweep + low-dose scaling (pilot 6) — result

**Date:** 2026-11-30
**Status:** final bounded recipe sweep. No strength claim.
**Pre-registration:** `PREREGISTRATION.md` and
`PREREGISTRATION_ADDENDUM.md`.

## Verdict

**NO-GO. The near-mate training line is closed.**

- The six-arm F10 LR/dose sweep found one safe short recipe:
  **LR 3e-5, 8 updates/cycle, 3 cycles × 32 games**.
  - Validation: **21/120** vs F10 reference **20/120**.
  - Final test: **31/128** vs reference **32/128**.
  - That is preservation/tie, not improvement, and below the addendum's
    +10-point GO.
- Scaling that safe recipe to the full **8 cycles × 64 games** failed:
  - Final candidate validation **11/120** vs reference **20/120**.
  - Per the pre-registered rule, no final test was run.
- High LR or higher dose was worse in the sweep:
  - 7.5e-5/u8: 16/120; 7.5e-5/u16: 11/120.
  - 1.5e-4/u8: 16/120; 1.5e-4/u16: 14/120.
  - 3e-5/u16: 16/120.

The F10 reference remains the best model on the untouched final test:
**32/128**. The data is useful; the current learner/recipe cannot improve it.

## Sweep design

Six F10/CUDA runs, all with the frozen F10 reference `e581369e...` generating
all self-play (no candidate-generated data):

- 3 cycles × 32 games; stages 1/1/1 (mate-in-1 134, mate-in-3 314, all 345).
- 16 sims, argmax from ply 0, no root noise, solver off, 64-ply cap.
- Reuse-target budget, `max_updates` 8 or 16; LR 3e-5, 7.5e-5, 1.5e-4.
- Reference-generated data is identical across arms: 1,321 positions, 96
  games, **43 decisive (44.79%)**, 24/48 updates.
- GPU: F10 on the RTX 2050, ~1.15 GiB peak VRAM, 90-100% utilization, clean
  audits, 0 inference errors.

| LR | updates | validation /120 |
|---|---:|---:|
| 3e-5 | 8 | **21** |
| 3e-5 | 16 | 16 |
| 7.5e-5 | 8 | 16 |
| 7.5e-5 | 16 | 11 |
| 1.5e-4 | 8 | 16 |
| 1.5e-4 | 16 | 14 |
| reference | — | **20** |

Only 3e-5/u8 exceeded the reference, by one game. Its final test was
**31/128** vs reference **32/128**; within noise, not a gain.

## Low-dose scaling

The safe 3e-5/u8 recipe was scaled to:

- 8 cycles × 64 games; stages 3/3/2 (134/314/345).
- Max 8 updates/cycle (64 updates total).
- Same reference-gated data, validation 120, final test 128.

Results:

- Data: 512 games, 7,063 positions, **226 decisive (44.14%)**, clean audits,
  0 inference errors; 3m49s; ~1.15 GiB VRAM, 90-95% utilization.
- Final candidate validation: **11/120** vs reference **20/120**.
- Per the addendum, no final test was run.

Scaling the safe dose did not preserve the short-run result; it degraded.

## Interpretation

1. **The data premise is validated.** 226/512 decisive reference-generated
   games, clean labels. The near-mate starts are useful.
2. **The learner damages the reference.** The best F10 candidate ties the
   reference after a very short, low-LR dose; longer training or higher LR/dose
   makes it worse.
3. **The LR/dose sweep is conclusive at this scale.** There is a narrow safe
   corner (3e-5, 8 updates/cycle, 3 cycles), but it does not improve conversion
   and does not scale.
4. **F10 capacity is not the bottleneck.** The F10 reference is stronger than
   Micro (32 vs 29), but training consumes that advantage at both scales.
5. **Stop.** Further dose/LR tuning or more of the same data is not justified.
   A future attempt would need a different objective/data pipeline (e.g., a
   conversion-aware validation-selected objective, only-won labels, or a
   different learner), not another run of this design.

## Final recommendation

- **Close the near-mate training line.** Keep the verified datasets and the
  negative/partial results.
- The F10 reference remains the best model: 32/128 on the untouched final test.
- If the research direction is revisited, start from a different learner
  objective or data selection; do not rerun this F10 curriculum recipe.

## Reproducibility

- Pre-registration and addendum: `PREREGISTRATION.md`,
  `PREREGISTRATION_ADDENDUM.md`.
- Configs: `configs/experiments/f10-nearmate-sweep-*.toml`,
  `configs/experiments/f10-nearmate-lowdose.toml`,
  `configs/experiments/f10-nearmate-eval.toml`.
- Sweep evidence: `sweep/<arm>/` (pilot, 3 cycles, identity, metadata, config,
  lineage, replay identity/manifest, replay audit, log), `sweep-validation/`,
  `sweep-heldout/`.
- Low-dose evidence: `lowdose/`, `lowdose-validation/`.
- Start/validation/test split audit: `start-audit.json` (the pilot-4
  canonically clean 134/314/345 + 120/128 split).
- Commands: `commands.txt`.
