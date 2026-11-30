# F10/CUDA reference-gated near-mate pilot (pilot 5) — result

**Date:** 2026-11-30
**Status:** bounded F10/CUDA replication. No strength claim.
**Pre-registration:** `PREREGISTRATION.md`.
**Recorded run revision:** `3ad64ac154926579d40394ab8ed7675104580464` (see
`treat/metadata.json`).

## Verdict

**NO-GO for F10 near-mate training.** The selected candidate delivered
**21/128** on the untouched final test, while the frozen F10 reference
delivered **32/128**. Training reduced held-out conversion by 8.6 percentage
points. The F10 reference is the best model.

The F10/CUDA infrastructure itself worked: the actual F10 graph passed
`cuda-smoke`, used about **1.1 GiB VRAM**, reached **90-100% GPU utilization**,
and completed 512 games in **5m24s**. The failure is the training/data recipe,
not the GPU path.

## Design

- Frozen F10 step-0 reference `e581369e...` (width 384, 12 heads, 8 core
  blocks, 9.8M params), generated on CPU, loaded on CUDA.
- The F10 reference generated **all** self-play; the candidate only trained
  (`snapshot_policy = "frozenreference"`).
- Same diverse stages and 120/128 validation/test split as pilot 4:
  - cycles 0-2: 134 mate-in-1 starts;
  - cycles 3-5: 314 mate-in-3 starts;
  - cycles 6-7: 345 all starts.
- 8 cycles × 64 games; 16 sims, argmax from ply 0, no root noise, solver off,
  64-ply cap; reuse-target budget (`replay_reuse_target = 2.0`), max 64
  updates/cycle; per-cycle candidates saved.
- CUDA FP32; F10 `cuda-smoke` PASS (forward R=1, backward + AdamW, checkpoint
  restore).
- Seed `20261206`; same start/validation/test positions as pilot 4.

## Data-quality result

| metric | value |
|---|---:|
| games | 512 |
| positions | 7,063 |
| decisive | **226 (44.14%)** |
| stronger-side wins | 226 |
| draws | 286 |
| checkmates | 226 |
| stalemate | 12 |
| insufficient material | 41 |
| threefold repetition | 233 |
| mean plies | 13.79 |
| updates | 421 |
| inference errors | 0 |
| replay audit | clean (512) |
| wall time | 5m24s |
| peak VRAM | ~1.15 GiB |
| GPU utilization | 90-100% |
| max temperature | 67 C |

Per-cycle decisive: 53, 56, 57 (mate-in-1); 9, 7, 7 (mate-in-3); 14, 23 (all).
The mate-in-1 stage is strong; the harder stages still produce mostly draws.

## Validation (120 positions, F10, 16 sims)

| checkpoint | delivered / 120 |
|---|---:|
| F10 reference | **20** |
| candidate-000 | 15 |
| candidate-001 | 15 |
| candidate-002 | 15 |
| candidate-003 | 14 |
| candidate-004 | **19** |
| candidate-005 | 14 |
| candidate-006 | 12 |
| candidate-007 | 12 |

No candidate beat the reference. The pre-registered rule still selected the best
candidate (004, 19) even though it was below the reference. **That selection
rule was wrong:** a correct gate must allow “keep the reference” when no
candidate beats it. Had it done so, the final result would have been the
reference's 32/128, not 21/128.

## Final test (128 untouched positions, F10, 16 sims)

| checkpoint | delivered / 128 | within bound | mate-in-1 | mate-in-3 | mate-in-5 | mate-in-7 |
|---|---:|---:|---:|---:|---:|---:|
| selected candidate-004 | **21 (16.41%)** | 13 | 11/18 | 3/48 | 5/37 | 2/25 |
| F10 reference | **32 (25.00%)** | 24 | 14/18 | 12/48 | 6/37 | 0/25 |
| diagnostic candidate-000 | 19 (14.84%) | 14 | 12/18 | 5/48 | 0/37 | 2/25 |
| Micro reference (pilot 4) | 29 (22.66%) | 24 | 15/18 | 10/48 | 4/37 | 0/25 |
| Micro selected (pilot 4) | 30 (23.44%) | 19 | 15/18 | 10/48 | 4/37 | 1/25 |
| Pilot-3 control final | 14 (10.94%) | 11 | 9/18 | 4/48 | 1/37 | 0/25 |

The selected F10 candidate loses conversion on mate-in-1 and mate-in-3,
produces 51 truncated games and 44 insufficient-material games, and gains only
two mate-in-7 wins. The F10 reference is clearly better.

## Pre-registered decision

| criterion | result |
|---|---|
| GO: selected ≥ F10 reference + 10 points (≥ 45/128) | **fails** (21/128) |
| PARTIAL: selected ≥ F10 reference (≥ 32/128) | **fails** (21/128) |
| NO-GO: below F10 reference | **passes** (21 < 32) |
| audits/inference/CUDA clean | **passes** |

**Verdict: NO-GO.** F10 capacity did not turn the curriculum into a better
player; training on this data at 3e-4 LR and 421 updates degraded the reference.

## What we learned

1. **The CUDA/F10 path is solid.** The actual 9.8M-parameter graph ran on the
   4 GiB RTX 2050 at 1.1 GiB and 90-100% utilization. The NVRTC guard needed
   the user-space `lib` directory on `PATH`; once set, the run was clean.
2. **The F10 reference is stronger than the Micro reference** (32 vs 29 on the
   final 128), but training still consumes that advantage. Model capacity was
   not the only bottleneck.
3. **The validation gate must be allowed to choose the reference.** Every F10
   candidate was below the reference on validation, yet the selection rule
   picked the best candidate. This is a model-selection bug, not a data bug.
4. **The training recipe overfits/degrades.** F10 after 46 updates already
   validated below the reference; more updates made it worse. The 3e-4 LR and
   ~7k self-play positions are too aggressive for this model/data.
5. **The data is still fine.** The reference generated 226/512 decisive games;
   the labels exist, but the learner is not preserving the reference's skill.

## Next

The near-mate **data** line is validated; the **training recipe** is not. Do not
run more of this exact design.

If the line continues, the next bounded experiment is a **small F10 learning-rate
and update-dose sweep** with a reference-selectable validation gate:

- Candidate LRs, e.g. 3e-5, 7.5e-5, 1.5e-4.
- Very short doses: 1-2 cycles, 16-32 games/cycle, 8-16 updates/cycle.
- Evaluate each candidate on the 120-position validation set.
- If no candidate beats the F10 reference, **keep the reference** and report
  that the data cannot improve it at this scale.
- Only if a candidate beats the reference on validation do we run the final
  test and consider a longer run.

If that sweep does not beat the reference, stop the near-mate training line.
The remaining evidence says the reference is the ceiling and the learner is
damaging it.

## Reproducibility

- Pre-registration: `PREREGISTRATION.md`.
- F10 reference: `reference/meta.json`, `reference/reference.json`.
- Run: `treat/` (pilot, 8 cycles, identity, metadata, resolved config, lineage,
  replay identity/manifest, replay audit, draw report, log).
- CUDA smoke: `cuda-smoke.txt`.
- Validation: `validation/` (reference + 8 candidates).
- Final test: `heldout/selected.json`, `heldout/reference.json`,
  `heldout/diag-000.json`.
- Data/start audit: the 134/314/345 stages and 120/128 split are the exact
  canonically audited pilot-4 sets; `start-audit.json` is copied from pilot 4.
- Commands: `commands.txt`.
