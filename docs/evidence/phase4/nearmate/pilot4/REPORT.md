# Reference-gated diverse near-mate pilot (pilot 4) — result

**Date:** 2026-11-29  
**Status:** bounded data-quality + held-out experiment. Not a strength claim.  
**Pre-registration:** `PREREGISTRATION.md` (written before the run).  
**Recorded run revision:** `8a50717bbc03ec7095ba756e5c511cfb9cb7bc01` (clean).

## Verdict

- **The reference-gated loop is safe: it does not degrade held-out conversion.**
  The validation-selected candidate delivered **30/128** vs the frozen
  reference's **29/128** and the pilot-3 control final's **14/128**.
- **It does not meaningfully improve conversion.** The pre-registered GO
  threshold was **42/128** (reference + 10 points); the result is **PARTIAL**
  (at least reference, at least pilot-3 control + 10 points).
- The best candidate is **cycle 0**, after only 23 updates on the mate-in-1
  stage. More training on the harder stages lowered validation and final-test
  conversion. The Micro model has reached its ceiling on this data.

## Design

- Frozen step-0 Micro reference `7556657b...` generated **all** self-play.
  The candidate only trained (`snapshot_policy = "frozenreference"`).
- 8 cycles × 64 games; 16 sims, argmax from ply 0, no root noise, solver off,
  64-ply cap; Micro width 192.
- Reuse-target data budget (`replay_reuse_target = 2.0`), not a fixed example
  count. Short mate-in-1 games received fewer updates; longer stages received
  more.
- Stages: cycles 0-2 mate-in-1 (134 canonically clean starts), cycles 3-5
  mate-in-3 (314), cycles 6-7 all (345).
- Every cycle's candidate is saved for validation selection
  (`checkpoints/candidate-NNN`, execution only).
- Validation: 120 near-mate positions, canonically disjoint from training and
  the final test. Final test: the untouched 128 held-out positions from
  `pilot3/corpus`.
- The candidate never generated self-play. This removes pilot 3's draw-drift
  mechanism.

## Data-quality result

| metric | value |
|---|---:|
| games | 512 |
| positions | 4,405 |
| decisive | **209 (40.82%)** |
| stronger-side wins | 209 |
| draws | 303 |
| truncated | 0 |
| checkmates | 209 |
| insufficient material | 87 |
| threefold repetition | 212 |
| stalemate | 4 |
| mean plies | 8.60 |
| updates | 396 |
| inference errors | 0 |
| replay audit | clean (512) |
| wall time | 13m52s |

Per-cycle:

| cycle | stage | games | decisive | draws | mean plies | updates | loss first→last | reuse |
|---:|---|---:|---:|---:|---:|---:|---|---:|
| 0 | mate-in-1 | 64 | **55** | 9 | 2.80 | 23 | 4.144→2.650 | 2.06 |
| 1 | mate-in-1 | 64 | 47 | 17 | 3.50 | 28 | 3.045→2.669 | 2.00 |
| 2 | mate-in-1 | 64 | **55** | 9 | 3.06 | 25 | 2.554→2.787 | 2.04 |
| 3 | mate-in-3 | 64 | 7 | 57 | 13.03 | 64 | 2.441→1.948 | 1.23 |
| 4 | mate-in-3 | 64 | 5 | 59 | 12.12 | 64 | 2.522→2.448 | 1.32 |
| 5 | mate-in-3 | 64 | 9 | 55 | 10.31 | 64 | 2.679→2.653 | 1.55 |
| 6 | all | 64 | 15 | 49 | 11.34 | 64 | 2.006→2.537 | 1.41 |
| 7 | all | 64 | 16 | 48 | 12.66 | 64 | 2.508→3.039 | 1.26 |

The mate-in-1 stage is highly decisive (55/64, 47/64, 55/64). The harder stages
are draw-heavy and do not add useful conversion signal for this model.

## Validation selection (120 positions, 16 sims)

| checkpoint | delivered / 120 |
|---|---:|
| reference | 16 |
| candidate-000 | **18** |
| candidate-001 | 17 |
| candidate-002 | 12 |
| candidate-003 | 17 |
| candidate-004 | 13 |
| candidate-005 | 11 |
| candidate-006 | 13 |
| candidate-007 | 13 |

`candidate-000` wins validation; tie-break later cycle would choose nothing
earlier, so the first cycle is selected. Later training does not improve
validation.

## Final test (untouched 128 positions, 16 sims)

| checkpoint | delivered / 128 | within verified bound | mate-in-1 | mate-in-3 | mate-in-5 | mate-in-7 |
|---|---:|---:|---:|---:|---:|---:|
| **selected candidate-000** | **30 (23.44%)** | 19 | 15/18 | 10/48 | 4/37 | 1/25 |
| reference | **29 (22.66%)** | 24 | 15/18 | 10/48 | 4/37 | 0/25 |
| pilot-3 control final | **14 (10.94%)** | 11 | 9/18 | 4/48 | 1/37 | 0/25 |
| diagnostic candidate-001 | 23 (17.97%) | 15 | 14/18 | 7/48 | 1/37 | 1/25 |
| diagnostic candidate-003 | 20 (15.63%) | 14 | 15/18 | 5/48 | 0/37 | 0/25 |

The selected candidate matches the reference exactly on mate-in-1/3/5 and adds
one mate-in-7, but has **25 truncated games** vs the reference's 3, and only
19 wins within the verified bound vs 24. The one-game total difference is noise;
this is **preservation, not improvement**.

## Pre-registered decision

| criterion | result |
|---|---|
| GO: selected candidate ≥ 42/128 (reference + 10 points) | **fails** (30/128) |
| PARTIAL: selected candidate ≥ 29/128 and ≥ 24/128 | **passes** (30/128) |
| NO-GO: below reference | **not applicable** |
| audits clean / zero inference errors | **passes** |

**Verdict: PARTIAL.** The safe loop preserves the reference's conversion and
beats the old pilot-3 control, but does not improve held-out conversion. The
Micro model has reached its ceiling; the data is not the only bottleneck.

## Reading

1. **Reference-gated data works as a safety mechanism.** Removing candidate
   self-play prevented the pilot-3 collapse. The selected candidate is at
   reference level (30 vs 29) instead of 13.
2. **The first cycle is the best.** After 23 updates on diverse mate-in-1
   starts, the candidate matches reference. Training on mate-in-3/all stages
   lowers validation (18 → 17 → 12...) and final-test conversion. The model
   cannot use the harder data.
3. **Mate-in-1 is learnable; mate-in-3/5 are not improved.** The selected
   candidate matches the reference on 1/3/5 and gains one 7, but has many more
   truncated games. No candidate converts more than 4/37 mate-in-5 or more than
   1/25 mate-in-7.
4. **The reference is the de facto ceiling for this model.** Every trained
   candidate converges to or below it. More Micro data/time is unlikely to
   help.
5. **The validation set correctly rejected later candidates.** It selected
   cycle 0; the final candidate-007 was 13/120 validation and 13/128 final,
   worse than selected. The selection mechanism is useful and should stay.

## Next

- **Stop scaling the Micro near-mate curriculum.** The data premise is real,
  but the 1.35M-parameter model cannot convert the deeper bands better than the
  reference. More of the same data is not the answer.
- **If the near-mate line continues, move to F10/CUDA.** Use the same
  reference-gated, diverse, validation-selected design, but a larger model and
  enough search/training to use the mate-in-3/5 data. The Micro result is not
  comparable to F10.
- **Do not run candidate-generated self-play without a conversion gate.** The
  reference-gated design is the safe baseline; any future candidate loop needs
  validation-based gating.
- **Keep the validation/test split.** The 120-position validation and 128
  untouched final test worked; do not collapse them.

## Reproducibility

- Pre-registration: `PREREGISTRATION.md`.
- Corpora: `corpus/m1`, `corpus/m3`, `corpus/val`; canonical filter
  `filter_sets.py`; start audit `start-audit.json` (134/314/345 train, 120
  validation, 128 final test, 0 overlap).
- Config: `configs/experiments/nearmate-pilot4-treat.toml`.
- Recorded run: `treat/` (pilot, 8 cycles, identity, metadata, config, lineage,
  replay identity/manifest, replay audit, draw report, log).
- Validation: `validation/` (reference + 8 per-cycle candidates).
- Final test: `heldout/selected.json`, diagnostics, reference and pilot-3
  control comparators.
- Commands: `commands.txt`.
