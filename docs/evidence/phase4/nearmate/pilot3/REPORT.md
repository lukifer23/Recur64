# Staged closed-loop near-mate pilot (pilot 3) — result

**Date:** 2026-11-29  
**Status:** bounded data-quality + held-out experiment. Not a strength claim.  
**Pre-registration:** `PREREGISTRATION.md` (written before the run).  
**Recorded run revision:** `da5193ffb7bb6a14c0107df0be0a91a855f9ddc4` (clean).

## Verdict

- **Data-quality screen: GO.** Treatment **159/512** decisive (31.05%) vs
  matched control **0/512**; both decisive and conversion shares are
  **+0.31055 absolute** (required +0.15), both replays audit clean, zero
  inference errors, both arms ran 512 updates.
- **Held-out conversion: NO-GO.** On 128 held-out near-mate positions at 16
  sims, the frozen reference delivered **29/128** (22.66%), the staged
  treatment final candidate **13/128** (10.16%), and the matched control final
  **14/128** (10.94%). The treatment is **−12.5 percentage points vs the
  reference** and **−0.8 vs control**. The best held-out model is the
  **frozen reference**, not any trained candidate.
- **The staged closed-loop design made the model worse.** More time and a
  larger corpus did not fix conversion; they degraded it.

## Design

- 384 verified near-mate train positions (192 KQ + 192 KR) from the
  256-per-family corpus; 128 held-out positions (64 per family) untouched.
- 8 cycles × 64 games = 512 games.
- Stages: cycles 0-1 mate-in-1 only (52 starts); cycles 2-4 mate-in-1 +
  mate-in-3 (182 starts); cycles 5-7 all 384 starts.
- `snapshot_policy = "always_candidate"`: each candidate generates the next
  cycle's self-play. The arena is recorded but does not gate.
- Fixed 64 updates/cycle (1,024 examples/cycle), 16 sims, argmax from ply 0,
  no root noise, solver off, 64-ply cap, Micro width 192, frozen reference
  `7556657b...`, seed `20261201`.
- Control: 384 uniform random legal KQ/KR starts with the strong side to move,
  explicitly not forced mates within 7 plies, same 8 × 64 games / loop /
  budget.

## Data-quality result

| metric | treatment | control |
|---|---:|---:|
| games | 512 | 512 |
| positions | 8,334 | 6,346 |
| decisive | **159** | **0** |
| stronger-side wins | **159** | **0** |
| draws | 350 | 512 |
| truncated | 3 | 0 |
| decisive share | **0.31055** | **0.00000** |
| conversion share | **0.31055** | **0.00000** |
| checkmates | 159 | 0 |
| insufficient material | 98 | 279 |
| threefold repetition | 246 | 231 |
| stalemate | 6 | 2 |
| mean plies | 16.28 | 12.39 |
| updates | 512 | 512 |
| inference errors | 0 | 0 |
| replay audit | clean (512) | clean (512) |
| wall time | 23m06s | 19m48s |

Per-cycle treatment:

| cycle | stage | games | decisive | draws | mean plies | updates | loss first→last | reuse |
|---:|---|---:|---:|---:|---:|---:|---|---:|
| 0 | mate-in-1 | 64 | **61** | 3 | 2.05 | 64 | 3.759→2.667 | 7.82 |
| 1 | mate-in-1 | 64 | 35 | 29 | 7.03 | 64 | 2.277→2.246 | 2.28 |
| 2 | +mate-in-3 | 64 | 18 | 45 | 18.95 | 64 | 1.511→1.890 | 0.89 |
| 3 | +mate-in-3 | 64 | 14 | 49 | 23.50 | 64 | 1.722→1.649 | 0.71 |
| 4 | +mate-in-3 | 64 | 15 | 49 | 15.06 | 64 | 1.370→1.906 | 1.06 |
| 5 | all | 64 | 9 | 55 | 21.73 | 64 | 1.926→1.740 | 0.74 |
| 6 | all | 64 | **1** | 62 | 21.67 | 64 | 1.875→1.470 | 0.77 |
| 7 | all | 64 | 6 | 58 | 20.22 | 64 | 1.434→1.569 | 0.79 |

Per-cycle control: 0 decisive in every cycle; draws 64/64 each; mean plies
10.8-16.0; updates 64/64 each; reuse 1.0-1.48; audit clean.

## Held-out result (128 positions, 16 sims)

| checkpoint | model id | step | delivered / 128 | within verified bound | checkmates | draws | truncated | seconds |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| shared reference | `7556657b...` | 0 | **29 (22.66%)** | 24 | 29 | 96 | 3 | 122.9 |
| treatment snapshot-000 | `40b9a69b...` | 64 | 11 (8.59%) | 5 | 11 | 111 | 6 | 178.5 |
| treatment snapshot-001 | `fa4e9478...` | 128 | 13 (10.16%) | 9 | 13 | 57 | 58 | 246.6 |
| treatment snapshot-004 | `d5405e1a...` | 320 | 12 (9.38%) | 10 | 12 | 65 | 51 | 221.6 |
| treatment final | `dd94e0a5...` | 512 | **13 (10.16%)** | 11 | 13 | 89 | 26 | 188.0 |
| control snapshot-000 | `af9d932c...` | 64 | **26 (20.31%)** | 22 | 26 | 101 | 1 | 97.8 |
| control final | `3df24df2...` | 512 | **14 (10.94%)** | 11 | 14 | 112 | 2 | 105.9 |

By mate bound (delivered / total):

| checkpoint | 1 ply | 3 plies | 5 plies | 7 plies |
|---|---:|---:|---:|---:|
| reference | 15/18 | 10/48 | 4/37 | 0/25 |
| treatment final | 10/18 | 2/48 | 1/37 | 0/25 |
| control final | 9/18 | 4/48 | 1/37 | 0/25 |
| control snapshot-000 | 17/18 | 7/48 | 1/37 | 1/25 |
| treatment snapshot-000 | 7/18 | 3/48 | 0/37 | 1/25 |

## Pre-registered decision

| criterion | result |
|---|---|
| data-quality: both shares ≥ +0.15 over control | **passes** (+0.31055) |
| held-out GO: treatment ≥ control + 10 pp | **fails** (10.16% vs 10.94%) |
| held-out GO: treatment ≥ reference + 10 pp | **fails** (10.16% vs 22.66%) |
| audits clean / zero inference errors | **passes** |

**Held-out GO does not pass. Do not scale this design.** The data-quality
screen is real, but the training/closed-loop design is not converting it into a
better held-out player.

## Why it failed

1. **Narrow data + high reuse overfit the early stage.** Cycle 0 had 131
   positions and 1,024 examples (reuse 7.82). The candidate converted 61/64
   training-stage games but only 7/18 held-out mate-in-1 positions. It learned
   the 52 starts, not the skill.
2. **The fixed stage clock advanced before competence was stable.** Cycle 1 on
   the same mate-in-1 stage fell to 35/64. The stage then advanced to harder
   positions regardless; conversion collapsed to 18, 14, 15, 9, 1, 6.
3. **Forced candidate self-play compounded draw drift.** `always_candidate`
   made each weaker candidate generate the next cycle. The value/policy learned
   from draw-heavy games; the general arena could not see it. There was no
   conversion-based gate to keep the last competent snapshot.
4. **The fixed 1,024-example budget was wrong across stages.** Early games were
   tiny (131 positions, 7.8× reuse); later games generated 1,200-1,500
   positions, so the fixed budget used only a subset (reuse 0.71-0.89). The
   budget did not adapt to the data the stage produced.
5. **Diversity mattered more than label purity at this scale.** The control
   snapshot after 64 updates (diverse random starts) retained 26/128, close to
   the reference's 29. The treatment snapshot after 64 narrow updates retained
   only 11. More unique data and lower reuse are needed.
6. **Micro capacity is a hard limit for 5/7-ply mates.** No candidate converted
   more than 1 of 37 mate-in-5 held-out positions and none converted a
   mate-in-7. The reference converted 4/37 and 0/25. Even a perfect data gate
   may not be enough for the deeper bands at this model size.

## What to do next

Do **not** run this design longer. The next experiment should change the loop,
not just the duration:

1. **Conversion-gated curriculum and snapshot.**
   - Carve a validation split from the near-mate set (do not use the 128
     held-out test for gating).
   - Evaluate the candidate on that validation split each cycle.
   - Advance the stage and use the candidate for self-play only if conversion
     is at least the reference/best-snapshot level; otherwise keep the last
     competent snapshot and repeat the stage.
   - This directly prevents the cycle-1 collapse.
2. **Diversity first.**
   - Generate many more unique mate-in-1/3 positions (e.g., 512+ per stage)
     and select starts without heavy replacement.
   - Size the update budget to the unique positions, with a cap, instead of a
     fixed 1,024 examples/cycle across stages with 10× different game lengths.
3. **Adaptive stage length.**
   - Stay on a stage until a validation conversion threshold is met, rather
     than advancing after a fixed 2/3/3 cycles. Give the model room to
     consolidate before adding distance.
4. **Model capacity.**
   - If a gated, diverse Micro run still fails on 3/5-ply bands, move to an
     F10/CUDA replication. The current evidence suggests the Micro model is too
     small for the deeper mates even before training.
5. **Evaluation contract.**
   - Keep the 128 held-out positions as the untouched final test; add a
     separate validation split for gates. Report held-out by mate depth, not
     just the total.

## Bottom line

The **data premise is validated** and the **training premise is not**. This run
gave the idea room and time and produced a clear failure mode: narrow repeated
easy starts plus forced candidate self-play and fixed stage advancement cause
draw drift and degrade held-out conversion. The next attempt needs a
conversion-gated, diverse, adaptive curriculum — not a longer version of this
one.

## Reproducibility

- Corpus: `corpus/positions.jsonl` (512 positions; 384 train, 128 held-out);
  control set `control-set/control-positions.jsonl` (384 matched random).
- Control audit: `control-set/audit-control.json` (384/384 legal, strong side
  to move, not mate ≤7, 0 overlap).
- Start/stage audit: `start-audit.json` (stages 52/182/384 train-only; sums to
  8 cycles; control 384 control-only; both always-candidate; fixed 64).
- Recorded runs: `treat/` and `control/` (pilot, 8 cycles, identity, metadata,
  resolved config, lineage, replay identity/manifest, replay audits, draw
  reports, console logs).
- Held-out: `heldout128/` and the quick `heldout16/` diagnostic.
- Commands: `commands.txt`.
- The 64-sim pilot-2 diagnostic that motivated this design is under
  `docs/evidence/phase4/nearmate/pilot2/heldout-64sim/` (3/16 treatment,
  5/16 control, 3/16 reference).
