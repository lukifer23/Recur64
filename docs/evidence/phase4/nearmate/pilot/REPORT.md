# Near-mate reverse-curriculum pilot — result

**Date:** 2026-11-29  
**Status:** bounded **data-quality screening pilot**, not a strength evaluation.  
**Pre-registration:** `PREREGISTRATION.md` (written before the run).  
**Verdict under the pre-registered rule:** **GO for a larger pilot.**

This is a separate identity from D51 and from `nearmate_feasibility_v1`. It
does not change any existing scientific default.

## Question

At fixed model, games, search budget and update cap, do 100% curriculum games
started from the 48 exactly verified near-mate train positions produce more
decisive and more stronger-side-won games than the D51-style random K+Q/K+R
won-material starts?

## Setup

Both runs used the same frozen step-0 Micro reference
(`7556657b...`, width 192, head v2), seed `20261129`, 16 simulations/move,
`c_puct = 1.0`, argmax from ply 0, root Dirichlet noise 0, solver off, 64-ply
cap, 2 cycles × 16 games (8 concurrent), 16 updates/cycle (max), effective
batch 16, and the same replay/learner settings. Only the start source differs.

| run | start source | identity |
|---|---|---|
| treatment | drawn from the 48 train FENs in `positions.jsonl`, fraction 1.0 | `start_fens_v1`, digest `b7d28e41...` |
| control | D51 `endgame_curriculum_v1`, KQvK/KRvK, fraction 1.0 | seed `20261129` |

The treatment config contains exactly the 48 train FENs: 24 KQvK + 24 KRvK,
0 held-out FENs, 0 unknown FENs (`start-audit.json`). The 32 treatment games
sample this set deterministically by global game id; not every FEN is
necessarily used, and no held-out FEN is reachable. The control uses the
existing D51 generator, not the near-mate verifier.

## Results

Both runs completed; both replay audits passed with zero errors; both had zero
inference errors. Every draw in both runs was a failed conversion (the side
with the major piece did not convert; `draw-report.json`).

| metric | treatment | control |
|---|---:|---:|
| games | 32 | 32 |
| positions | 246 | 549 |
| decisive games | **11** | **0** |
| draws | 21 | 32 |
| truncated | 0 | 0 |
| decisive share | **0.34375** | **0.00000** |
| stronger-side wins | **11** | **0** |
| weaker-side wins | 0 | 0 |
| conversion share | **0.34375** | **0.00000** |
| draw share | 0.65625 | 1.00000 |
| checkmates | 11 | 0 |
| insufficient material | 9 | 5 |
| threefold repetition | 12 | 29 |
| mean game plies | 7.69 | 17.16 |
| trainable positions | 246 | 549 |
| completed updates | 31 | 32 |
| inference submitted/completed/errors | 3,701 / 3,701 / 0 | 8,545 / 8,545 / 0 |
| replay audit | clean | clean |
| wall time | 83.6 s | 133.9 s |

Per cycle:

| run | cycle | games | decisive | draws | stronger wins | checkmates | insufficient | threefold | mean plies | updates | audit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| treatment | 0 | 16 | 5 | 11 | 5 | 5 | 5 | 6 | 8.19 | 16 | clean |
| treatment | 1 | 16 | 6 | 10 | 6 | 6 | 4 | 6 | 7.19 | 15 | clean |
| control | 0 | 16 | 0 | 16 | 0 | 0 | 3 | 13 | 16.56 | 16 | clean |
| control | 1 | 16 | 0 | 16 | 0 | 0 | 2 | 14 | 17.75 | 16 | clean |

## Pre-registered decision

The rule required both:

1. treatment decisive share at least **+0.20 absolute** over control:
   `0.34375 - 0.0 = 0.34375` — **passes**;
2. treatment stronger-side conversion share at least **+0.20 absolute** over
   control: `0.34375 - 0.0 = 0.34375` — **passes**.

Both runs had audit-clean replays and zero inference errors in both cycles.
The pre-registered verdict is therefore **GO for a larger pilot**.

This is a screening result, not statistical significance and not a strength
claim. With 32 games per run the difference is large but the sample is small.

## Reading

- **The verified near-mate starts produced outcome labels at this scale; the
  D51-style random starts did not.** The treatment produced 11 checkmates in
  32 games; the control produced none in 32. All 11 treatment wins were by the
  stronger side, so there were no weaker-side wins to dilute the conversion
  signal.
- **Every draw in both runs was a failed conversion**, not a balanced draw.
  The treatment still lost the piece in 9 games (insufficient material) and
  repeated in 12; the control repeated in 29 and lost the piece in 5. The
  treatment's shorter games (7.7 vs 17.2 plies) are consistent with the
  verified mate distance being at most 7 plies.
- **The control generated more positions but under-used them at the fixed
  update cap.** Reuse was 0.966/0.901 for the control against 1.954/2.087 for
  the treatment, and the control was flagged `unhealthy` for promotion
  (`reuse_shortfall_reason = max_updates safety cap`). That is a compute/data
  volume mismatch, not an audit failure: both replays are clean and all
  inference requests completed. The comparison is matched on games, search,
  model and update cap, but not on positions generated.
- **No promotion occurred in either run.** The treatment held only because
  the Micro arena was uninformative; the control held for `unhealthy` plus an
  uninformative arena. `trainer_policy = continuous` kept the learner state
  across cycles, but self-play still used the frozen reference snapshot. The
  decisive/conversion difference is therefore a property of the **start data
  and fixed reference**, not evidence that training improved play.
- Training loss is reported in the machine-readable cycles but was not part of
  the pre-registered decision. The control's loss values are lower in this
  run, but its data volume and game length differ; they are not a
  like-for-like learning comparison.

## Limitations and confounds

- The treatment's starts are (a) exactly verified forced mates within 7 plies
  and (b) always with the strong side to move. The D51 control is (a) random
  won-material starts with (b) either side to move. The treatment's advantage
  may combine the near-mate filter with the first-move advantage. A
  **strong-side-to-move random KQ/KR control** is needed to isolate the
  near-mate filter.
- The treatment's starts are mate-in-1/3/5/7; the control's random starts are
  typically much farther from mate. The comparison is between the proposed
  curriculum and the prior D51 curriculum, not between equal-difficulty data.
- Only 32 games per run; the screen is coarse. The arena is Micro and
  uninformative, and no candidate was promoted.
- 16 simulations/move, Micro model, CPU. This is not comparable to the F10
  64-sim Windows Phase 4 runs.
- The two recorded invocations (before and after the clean commit) produced
  identical decisive/conversion metrics and position counts, but training
  loss values differed slightly. We claim deterministic data outcomes for
  the fixed seed/config, not bit-exact training-trajectory reproducibility.
- The 100% curriculum dose is a deliberate screening choice. It does not test
  a mixed standard/curriculum dose or the D51 25% dose.

## Next recommended experiment

1. **Larger reverse-curriculum pilot with a strong-side-to-move random
   control.** Keep the verified set as the treatment, add a random KQ/KR
   control filtered to the strong side to move, and increase to a meaningful
   sample (for example 6 cycles × 64 games) with a pre-registered conversion
   criterion. This isolates the near-mate filter from the side-to-move
   advantage and gives the learner enough data to use.
2. **Match data volume or updates.** Either raise the update cap for longer
   control games or match positions consumed, so the control is not penalized
   by a fixed cap it cannot use. Report reuse explicitly.
3. **Evaluate on held-out near-mate positions and a separate endgame probe.**
   Do not use the arena as the primary evidence until it is informative at
   this model scale.
4. **If an F10 checkpoint becomes available,** rerun the same treatment/control
   at matched 64 simulations and the F10 model. The current Micro result is
   not comparable to D51's F10 probes.

## Reproducibility

- Pre-registration: `PREREGISTRATION.md`.
- Checked-in configs: `configs/experiments/nearmate-pilot-treat.toml` and
  `configs/experiments/nearmate-pilot-control.toml`.
- Recorded run revision: `8c4acabc1fd341d9b3b23bbe7316c95d3d9646a2` (clean).
- Evidence:
  - `treat/` and `control/`: `pilot.json`, per-cycle JSON, identity,
    metadata, resolved config, lineage, replay identity/manifest, replay
    audit, draw report and console log.
  - `start-audit.json`: 48/48 train FENs in treatment, 0 held-out, 0 unknown;
    control has no `start_fens`.
- Replay shards and checkpoints remain under the gitignored `runs/` tree; they
  are reproducible from the configs, seed and frozen reference.

## DETECTED vs TESTED

| item | status |
|---|---|
| Fixed start-FEN config, collection, split metrics | **TESTED** (unit + coordinator tests, full workspace gate) |
| Treatment/control pilot execution | **TESTED** (both completed) |
| Replay integrity | **TESTED** (audit clean both) |
| Near-mate data outcome (11/32 vs 0/32) | **MEASURED**, 32 games/run |
| Model strength / training improvement | **NOT TESTED** (no promotion, uninformative arena) |
| F10 / Windows comparison | **NOT COMPARABLE** (Micro 16-sim CPU vs F10 64-sim CUDA) |
