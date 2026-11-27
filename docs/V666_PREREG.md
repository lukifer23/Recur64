# V666 — recurrent versus one-pass, inside a matched search

**Decision: yes. Run this experiment. Status: NOT RUN.**

This file is the pre-registration. It is written before any V666 training
and before any V666 confirmation game. No number in `docs/PAPER_2026-11.md`
depends on it. A confirmation result does not exist until a later MEASURED
heading names a log.

The HP checkout records the protocol. It does not train V666, does not
generate V666 games, and does not merge the workstation branches. The run
belongs on the RTX 2000 Ada workstation, on its own branch, after this file
is on `origin`.

## Why this experiment, and why it is not a retry

The finished studies are summarized in `docs/PAPER_2026-11.md`. They leave
one comparison unrun.

- X1 and V420 applied extra internal steps to the same information and did
  not clear their gates. V420 is closed. V666 does not repeat it and does
  not open `HOLDOUT_C` or `v4_tune_v1`.
- X2-E2 and X2-E3 are analysis tasks on a sealed mate-in-2 file. V666 does
  not read `runs/x2/data/confirm.json` and does not raise K.
- V500 put a feed-forward orderer inside an exact prover. Solve rate on
  held-out KRvK is already 1.000, so that task cannot show a recurrent
  gain in solve rate. V666 does not reuse the V500 test split, does not
  retune V500's width, and does not continue the KBNvK data-scale run.
  That run is a different question.
- F10 smoke v2 trained a feed-forward player and did not show strength over
  its frozen reference. H3.6 showed that truncated arenas are the wrong tool
  for an architecture comparison until the truncation rule is fixed.

V666 is the original project question, narrowed to a gate that can fail.
Same unique weights, two ways of spending them, same external search, games
as the score.

## Prerequisite, which is not a V666 result

V666 training does not start until a feed-forward self-play run has promoted
a network that beats the frozen F10 reference under the rule already written
in `docs/PHASE4_RESULTS.md` for P4.6. That run is P4.6, or a later run that
keeps P4.6's frozen contract. Its outcome is recorded as a P4.6 outcome.

If that run misses, or is stopped by its own health rules, V666 stays
NOT RUN. Two networks that both play at the reference do not answer whether
recurrence helps a player. Do not weaken the P4.6 rule in order to start
V666.

## Arms

Both arms are the head-v2 square-token model whose unique parameter count
does not depend on the recurrence factor. Phase 0 recorded F10 = R10 =
9,805,672 parameters (`docs/STATUS.md`). The training binary re-measures
the count. If the two arms differ, or either differs from the re-measured
F10 count on that binary, stop and record the counts. Do not train through
a mismatch.

Execution follows `configs/r10-probe.toml`: 2 input blocks, 4 shared core
blocks, 2 output blocks.

| arm | recurrence factor | blocks executed | what is shared |
|---|---|---|---|
| F | R=1 | 8 | one pass over the unique blocks |
| R | R=4 | 20 | the same 4 core blocks, applied four times |

R=4 is frozen. It is not raised to 8 or 16 after any game is played. R=2 is
not a third arm. Phase 0 already checked that the shared-core gradient is
nonzero at R=4 on a probe. V666 does not treat that check as a playing result.

## Match

These are matched, and a drift in any of them stops the run:

- Unique parameter count, as above.
- Self-play search budget: 64 simulations per move, the budget frozen by
  P4.4 on reference v2. Not retuned.
- The same openings, the same number of games, the same trainer updates,
  the same learning-rate schedule, the same two seeds.
- Head v2, CUDA FP32, the workstation schedule already measured for F10.
  Fusion and autotune are either on for both arms or off for both. They are
  not a way to give one arm a faster search.
- No mate-count feature, no `expose_next_mate_counts`, no X2 world-model
  channel, no tablebase inside the search.

The internal step is not free. R=4 executes more blocks than R=1. The match
is unique parameters, updates, and external simulations. It is not
wall-clock. Wall-clock is reported and is not the gate. If a later protocol
wants wall-clock matching, that is a different experiment.

## Score

Confirmation is an arena of the R arm against the F arm. Same openings,
colors swapped. Truncation uses the D53 rule from the HP line: a won
position that the game did not convert is not dropped on the floor. If the
workstation branch does not have that rule, port the rule and its tests
before any confirmation game. Do not compare raw truncated scores.

Size: 192 games per seed, both directions included in the pairing. Short
smokes of 32 games are pipeline checks. They are not the result. The X2
and V420 ledgers already show that a few dozen games, or a single
507-position cell, leave intervals that cross a small effect. A normal
approximation with variance 1/4 on 192 games has a 95% half-width of about
0.07. That is arithmetic, not a measured power curve. A smaller true gap
can fail this gate. The size is not increased after seeing the games.

Signal, same shape as the X2 rule: mean score of R minus F above 0, 95%
interval wholly above 0, and both seeds positive. Draws count as one half.
The primary metric is that score. Value loss, policy loss, and search-move
rate are reported and are not the gate.

## Outcomes

Apply once.

- **FULL GO.** The signal rule passes.
- **NO-GO.** The interval crosses 0, or either seed is negative or zero.
- **STOP.** A health rule from P4.6 fires on either arm (draw share,
  threefold plus fifty-move, truncation), a loss is non-finite, the
  parameter counts do not match, or the prerequisite in this file is missed.

NO-GO and STOP are results of the protocol. They are not a reason to raise
R, add games, or open another seed and try again.

## Data that stays sealed

V666 does not load:

- `runs/x2/data/confirm.json`, tune, or train
- V420 `HOLDOUT_C`, `v4_tune_v1`, or the V420 dev cell used to decide S1
- V500 TEST symmetry classes, or any split that was used to choose V500's
  width
- The confirmation games of this protocol, until both arms have finished
  training and this file is on `origin`

## What this checkout will not do

- No V666 training on the RTX 2050. H3.6 is CONDITIONAL on truncation, and
  a 4 GB card is the wrong place for a 192-game architecture decision.
- No merge of `origin/main` or of the workstation branches into the HP branch.
- No edit of the X1, X2, V420, or V500 tables.
- No paper claim that quotes a V666 number before the MEASURED heading exists.

## Status

**NOT RUN.** Prerequisite P4.6 has not been run. No V666 game has been
generated.
