# Grid — loop versus one pass, on a maze image

**Decision: yes. This is the next experiment. Training status: NOT RUN.**

This file is the pre-registration. It is written before any grid-model training
and before any confirm evaluation. The sealed splits already exist. Their
hashes are properties of the generator, not model scores. A playing result,
an accuracy, or a win for the loop does not exist until a later MEASURED
heading names a training log.

The machine is this checkout: NVIDIA RTX 2050, 4 GB. The work stays in Rust
and Burn 0.21.0. No Python trainer, no custom CUDA kernel, no Docker.

V666 is stopped. Its partial scores stay in `docs/V666_PARTIAL.md`. This
protocol does not resume that self-play schedule and does not read its
checkpoints.

## Why this task

The project question is unchanged: at a matched parameter count and a matched
update count, does spending the weights in a loop beat spending them once?

Chess self-play on this GPU did not answer it. The one-pass arm trained for
604 updates, its value loss fell from 1.099 to 0.706, and its last 32-game
score against the frozen reference was 0.625 with interval 0.493 to 0.757.
The recurrent arm's only finished cycle scored 0.516 with interval 0.360 to
0.671. The intervals include an even match, and the arenas dominated the
clock. X1, V420, and X2-E3 already failed gates where extra internal steps
saw the same information. X2-E2 moved the metric when the input gained the
successor board.

The grid gives the loop a picture and an exact label. Evaluation is one pass
over a sealed file, not a 32-game arena.

## What is borrowed

`docs/RECUR64_RESEARCH_AND_BUILD_PLAN.md` section 3.2 names the Hierarchical
Reasoning Model and the Tiny Recursive Model as sources for two-timescale
recurrence and repeated supervision. Those papers' puzzle scores are not
results of this repository. This protocol does not train on their data and
does not claim their accuracy.

The published one-step gradient approximation is not this protocol. The loss
is backpropagated through every executed fast step. A run that detaches the
carry is a STOP. Deep supervision on the same label is not used: X1 found
that same-target supervision at every step made the first step the ceiling.
Accuracy after 1, 2, and 4 fast steps is recorded at evaluation only.

## Task

A 16×16 perfect maze, one token per cell. The model input is six numbers per
cell, in this order: north wall, east wall, south wall, west wall, query
mark, goal mark. A wall value is 1 when that edge is closed. Exactly one
cell carries the query mark and one carries the goal mark. No adjacency
list, no distance, no legal-move mask, and no path is an input.

The label is the first step of the unique shortest path from the query cell
to the goal, encoded as north 0, east 1, south 2, west 3. The query is a
junction of degree at least 3, so at least three corridors leave it. The
goal is at distance at least 12. A guess that picks uniformly among the open
exits scores 0.332194 on the confirm file. That number is the mean of
`1 / degree` over the 2,048 confirm records. It is the null. It is not the
gate.

The generator is `recur64-grid`. Splits:

| split | records | seed | sha256 |
|---|---|---|---|
| `data/grid/train.rg01` | 8,192 | `0x6772696400000001` | `825fbb402469d76134500f6d0e11686db975ce3802f88ba007a899f42918d5b4` |
| `data/grid/tune.rg01` | 1,024 | `0x6772696400000002` | `ff99d850f0dbd64d195d1fdf358b9de9f9477bd88478f00600e6cde78ff451f0` |
| `data/grid/confirm.rg01` | 2,048 | `0x6772696400000003` | `74fc3616fce4d35776b0cdaa7e77e06dbab185e9eec3c2db67b26fa9586fc887` |

A byte-level mismatch with the generator is a STOP. The files do not overlap
on the tuple of walls, query, and goal. Confirm is not an input to training,
to the learning-rate screen, or to any choice of width, batch, or step count.

## Model

Both arms are one network shape.

- Cell embedding of the 6 features, plus a learned row embedding and a
  learned column embedding. Sequence length 256.
- Fast module: 2 transformer blocks, width 128, 4 heads, FFN 256, RMSNorm
  with epsilon 1e-5.
- Slow module: 2 transformer blocks of the same size.
- One segment. The slow state starts at zero.
- Arm F executes the fast module once, then the slow module once.
- Arm R executes the fast module four times, adding the current slow state
  before each fast step, then the slow module once.
- The head reads the slow-module token at the query cell and emits 4 logits.
- Loss is cross-entropy of the final head only.
- Unique parameters are remeasured by the training binary. The arms must
  match each other. A count above 2,000,000 is a STOP. The 2,000,000 figure
  is a ceiling for this GPU, not a measured count.

R=4 is frozen. A second segment, a third arm, and a change of width are
different experiments. The fast-module gradient at R=4 must be nonzero on a
CPU probe before any GPU training. A zero gradient is a STOP. That probe is
not a maze-accuracy result.

## Hardware

| knob | frozen value |
|---|---|
| device | CUDA FP32. A missing CUDA device is an error |
| build | `--features cuda`. Fusion and autotune stay off for this comparison |
| batch | 64, the same for both arms |
| VRAM stop | peak above 3,072 MB. The batch is not shrunk |
| resident models | one during a training arm |
| wall cap | 45 minutes per arm on the comparison run |

The first CUDA action is one optimizer step of each arm, recorded with its
peak VRAM. That step is a smoke. It is not the comparison. A peak above
3,072 MB stops the protocol before the screen.

## Learning rate

The screen reads tune only. Both arms, 200 updates, batch 64, seed 1, three
shared rates: 1e-3, 3e-4, 1e-4. The chosen rate is the one with the higher
of the two arms' worse tune accuracies. A tie breaks to the lower mean tune
loss. The choice is committed before the comparison run. Confirm is not
opened for the screen. The comparison does not change the rate.

## Comparison

One seed, seed 1. Both arms start from one shared initialization. 1,000
updates, batch 64, the frozen rate. Then each arm is scored once on
`confirm.rg01`.

Accuracy is exact label match. The legal-uniform number 0.332194 is reported
beside it and is not the gate.

The comparison statistic is paired. For each confirm record, the item score
is 1 when R is right and F is wrong, −1 when F is right and R is wrong, and
0 when they agree. The mean of those 2,048 scores, its sample standard
error, and the Wald interval mean ± 1.96 standard errors are the result.
The interval is computed from those item scores. It is not recomputed from
the two accuracies as if the items were unpaired.

Signal: the mean is above 0 and the lower end of the interval is above 0.

Evaluation of arm R also records accuracy with the head applied after 1, 2,
and 4 fast steps, before the slow module. Those three numbers are a
diagnostic. They are not the gate. A drop from step 1 to step 4 is reported
and is not repaired by adding steps.

## Outcomes

Apply the first one that matches.

- **STOP.** The gradient probe is zero, a loss is non-finite, the parameter
  counts disagree or exceed 2,000,000, peak VRAM exceeds 3,072 MB, CUDA was
  unavailable, a split hash disagrees, the wall cap ends an arm before 1,000
  updates, or confirm was read before this comparison.
- **FULL GO.** The paired interval lies wholly above 0.
- **NEGATIVE.** The paired interval lies wholly below 0. The loop is worse.
  That is a completed result.
- **NO-GO.** The interval includes 0.

Seed 2 is not part of this protocol. A FULL GO here is permission to
pre-register a second seed. It is not itself that second seed. NO-GO and
NEGATIVE do not raise R, do not add a segment, and do not open confirm again.

## What this commit does not do

No grid training runs in the commit that adds this file. The crate
`recur64-grid` generates and checks the splits. It does not contain a model.

## Status

**NOT RUN.** The splits are sealed. No grid weight has been trained.
