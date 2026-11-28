# V666 — recurrent versus one-pass, on the RTX 2050

**Decision: yes. Run this experiment. Status: NOT RUN.**

This file is the pre-registration. It is written before any V666 training
and before any V666 confirmation game. No number in `docs/PAPER_2026-11.md`
depends on it. A confirmation result does not exist until a later MEASURED
heading names a log.

The machine is this checkout: NVIDIA RTX 2050, 4 GB. The first draft of
this file assigned the run to the RTX 2000 Ada and blocked it on workstation
P4.6. That assignment is withdrawn. P4.6 stays in `docs/PHASE4_RESULTS.md`
on its own contract. It is not a gate here.

Training starts only after this revision is on `origin`. This commit does
not start it.

## Why this experiment

The finished studies are summarized in `docs/PAPER_2026-11.md`. They leave
the player comparison unrun.

- X1 and V420 applied extra internal steps to the same information and did
  not clear their gates. V666 does not repeat V420 and does not open
  `HOLDOUT_C` or `v4_tune_v1`.
- X2-E2 and X2-E3 are analysis tasks on a sealed mate-in-2 file. V666 does
  not read `runs/x2/data/confirm.json` and does not raise K on that file.
- V500's held-out KRvK solve rate is already 1.000. V666 does not reuse the
  V500 test split and does not import the prover.
- On this GPU, H3.6 and R15 P1 trained the self-play loop. P1 is a smoke.
  Every P1 flag is a truncation flag, and no R1-versus-R4 strength claim was
  made. Those runs are prior measurement. They are not a V666 result, and
  they are not a reason to retune this protocol after its games exist.

V666 is the original project question on the card that has to run it. Same
unique weights, two ways of spending them, the external search this GPU
already selected, games as the score.

## Model

The geometry is the R15 head-v2 network that P0.4 qualified on this GPU.
`docs/STATUS.md` records F15 = R15 = 15,154,632 unique parameters. Width
512, 8 heads, FFN 768, 2 input blocks, 4 shared core blocks, 2 output
blocks. The F10 count 9,805,672 is the width-384 workstation network. It is
a different model, and it is not an arm of this protocol.

The training binary re-measures the unique parameter count. Both arms must
report 15,154,632, and the two counts must match. Any other count stops the
run before further updates.

| arm | recurrence factor | blocks executed | what is shared |
|---|---|---|---|
| F | R=1 | 8 | one pass over the unique blocks |
| R | R=4 | 20 | the same 4 core blocks, applied four times |

R=4 is frozen. R=2 is not a third arm. Phase 0's nonzero shared-core
gradient is a probe check. It is not a playing result.

Both arms of a seed start from that seed's frozen reference, Adam step 0.
Seed 1 is semantic digest `17b0386992d760ab…`, artifacts
`runs/hp-r15-p0-ref-r15-v2` (R=1, model id `385f4f27…`) and
`runs/hp-r15-p0-ref-r15-v2-r4` (R=4, model id `6c41aec0…`). Seed 2 is
semantic digest `4e1beb4e1d5c4b9c…`, artifacts `runs/hp-r15-p2-ref-s2-r1`
(`942dad40…`) and `runs/hp-r15-p2-ref-s2-r4` (`6ee7b2b4…`). The two
artifacts of a seed share one semantic digest. A mismatch stops the run.
V666 does not warm-start from a P1, V1, or Train1 checkpoint.

## Hardware contract

These knobs are the measured RTX 2050 schedule. A drift stops the run.
The batch is not shrunk to dodge the memory gate, and a missing CUDA device
is an error. There is no CPU substitute and no BF16 substitute.

| knob | frozen value | why this card |
|---|---|---|
| simulations per move | 32 | H3.4. Against 64: truncation 0.063 vs 0.000, decisive 0.781 both, entropy within 4.9%, trainable pos/s 13.4 vs 7.2 |
| `search_leaves_in_flight` | 2, top-level key | H3.3A adopted K=2. H3.5 ran at K=1 because the key sat under `[model]` and serde ignored it |
| recorded `leaves_in_flight` | 2 | the eval JSON now records it. Any other value stops the run |
| self-play concurrency / batch cap | 12 / 24 | perf #11 on the D55 build |
| eval concurrency / batch cap | 8 / 16 | evaluation stayed at the H3.3B point |
| batch timeout | 1000 µs | H3.3D |
| train batch | 32 × 4 = 128 | H3.3C. 64×2 was +5.2% examples/s for +672 MB and was rejected |
| precision | CUDA FP32 | the qualified precision |
| build | `--features cuda,fusion,autotune` for both arms | D55, accepted for this GPU. P1 finished R1 and R4 on it |
| resident models | at most 2 | D46. The confirmation arena is the two-model case |
| VRAM stop | peak above 3,072 MB | P0.4 gate. Fusion-off R4 train peak was 2,113 MB. P1 R4 plateau was 2,309 MB |

Fusion and autotune are on for both arms. They are not an arm difference.
P0.4 showed the fusion-off graph fits. The operating build is the one this
branch accepted after that check. Turning fusion off for one arm after a
run has started is a stopped run, not a fix.

D53 and D54 are required. Promotion and the confirmation score read
`adjudicated_material_v1`. Arena trees are `root_player_v1`. Early
adjudication stays off. D56's shadow gate failed and was not adopted.
Truncated self-play plies train the policy term only
(`truncated_games = "policy_only_v1"`, T-1, both arms). Their WDL term
stays masked. The replay sampler is the historical shard sampler. Sampler
v2 is the unrun P2 option and is not part of V666.

## Match

Matched, and a drift stops the run:

- Unique parameter count, as above.
- External search: 32 simulations, K=2, the same openings
  (`configs/openings-v1.toml`, 12 positions), the same trainer updates
  scheduled, the same learning rate, the same two seeds.
- Head v2, CUDA FP32, the build and the batch layout above.
- No mate-count feature, no `expose_next_mate_counts`, no X2 world-model
  channel, no tablebase inside the search.

R=4 executes more blocks than R=1. The match is unique parameters, the
update schedule, and external simulations. Wall-clock is reported. It is
not the gate. A wall-clock-matched protocol would be a different experiment.

P0.4, fusion off, binary `bac2bba`: a 32-game collect took 418 s (R1) and
718 s (R4). Train steps were 873 ms and 2,027 ms. P1, the D55 build, measured
about 725 s (R1) and 1,425 s (R4) per cycle including its 32-game eval.
Six cycles on both arms is about 3.6 h per seed of training at those P1
times, and two seeds are about 7.2 h, plus two 192-game arenas. That
arithmetic uses the published cycle times. It is not a new benchmark.

## Learning rate

One learning rate for both arms: **7.5e-5.**

It is frozen from measurements already on this GPU, before any V666 game:

- At the shared P1 rate 3e-4, R4's value head got worse. Last-quarter WDL
  was 1.097, and the fresh-data first update at cycle 2 was 1.151, above
  uniform 1.099. P1b cell A repeated the rise, 1.036 to 1.101. V1 seed 2 at
  100 updates reached held-out WDL 1.1487.
- V1 held-out WDL for R4 at 100 updates was 0.9949 / 1.1487 at 3e-4,
  0.9844 / 0.9790 at 1.5e-4, and 0.9535 / 0.9656 at 7.5e-5. The lowest grid
  point is the one that beat uniform on both seeds.
- R1 at 7.5e-5 for 400 updates on that replay reached held-out WDL 0.894,
  against 0.963 for R1 at 3e-4. A 32-game adjudicated arena of those two R1
  nets scored 0.516 with interval [0.404, 0.628].
- A separate rate per arm is a different experiment. P2 proposed it and was
  stopped. V666 does not use it.

Confirmation games do not change the rate. Value loss is reported with the
result. A value loss above uniform is part of that record. It does not
authorize a new rate and a second arena.

The schedule is linear warmup then cosine decay: warmup 80, planned 800.
`lr_schedule_end` stops at the cycle boundary once the trainer step reaches
800, so a finished schedule is not reported as further learning at LR 0.

## Training length

Six cycles, 32 games per cycle, both arms, seeds 1 and 2. The per-cycle
safety cap is 256 updates. The position budget is 90,000. Wall budgets are
execution bounds only: 360 minutes for F, 600 minutes for R. At the P1
cycle times a healthy six-cycle run finishes inside those bounds.

The configs are `configs/hp/v666-r{1,4}-s{1,2}.toml`. They are the contract.
The per-cycle 32-game promotion arenas are pipeline diagnostics. They are
not the result.

Stop, and do not extend the run, when any of these happens:

- the 256 update cap binds, or the position budget or the wall budget ends
  the run before both arms have finished six cycles;
- a loss is non-finite;
- peak VRAM exceeds 3,072 MB;
- the recorded `leaves_in_flight` is anything other than 2;
- the parameter counts disagree with each other or with 15,154,632;
- a reference semantic digest disagrees with the digest named above;
- a D49 health stop fires: draw share at or above 0.85 for two consecutive
  cycles, threefold plus fifty-move share at or above 0.60 in one cycle,
  or truncation share at or above 0.25 in one cycle.

Actual update counts are recorded. A gap between the arms is reported with
the result. The shorter arm is not trained further once the confirmation
games exist.

## Score

Confirmation is `recur64 eval-arena` of the finished R checkpoint against
the finished F checkpoint of the same seed, after both arms of that seed
have finished training. R is the candidate (`--candidate-recurrence 4`).
F is the reference (`--reference-recurrence 1`). The config is that seed's
F config, with these flags fixed:

- `--arena-games 192`
- `--seed-offset 100`
- `--rng-policy paired_common_v1`
- `--tree-policy root_player_v1`
- `--bucket-candidates`
- `--early-adjudication off`
- `--concurrency 8`
- `--max-batch 16`

The primary metric is `result.adjudicated.score` in the eval JSON. Draws
count as one half. Truncated games take the material score (pawn 1, knight
3, bishop 3, rook 5, queen 9; a balance of 5 or more is a win, otherwise a
draw). The played `candidate_score` is reported beside it and is not the
gate.

Signal, both required: the mean adjudicated score is above 0.5, and
`score_ci_low` is above 0.5, in both seeds. The interval is the 95% Wald
interval the arena already writes. It is not recomputed by hand after the
fact.

Size: 192 games per seed. A normal approximation with variance 1/4 on 192
games has a 95% half-width of about 0.07 on this score. That arithmetic
chose the size. It is not a measured power curve, and it is not the
interval the JSON will print, because the printed interval uses the sample
variance. A smaller true gap can fail this gate. The size is not increased
after the games.

Each arm against the frozen reference, inside the pilot, is a diagnostic.
Two arms that both play at the reference produce a confirmation interval
that includes 0.5. That outcome is NO-GO, and it is a completed experiment.

Value loss, policy loss, and search-move rate are reported. They are not
the gate.

## Outcomes

Apply the first one that matches.

- **STOP.** A stop in the training section fired, CUDA was unavailable, or
  the two arms were not built from the same commit with the same features.
- **CONDITIONAL.** Both arms finished, and their truncated self-play shares
  differ by more than 0.10 (the P0.2 rule). The architecture comparison is
  not claimed.
- **FULL GO.** The signal holds in both seeds, and the run is not
  CONDITIONAL.
- **NO-GO.** The interval includes 0.5, or either seed's mean is at or
  below 0.5.

NO-GO, CONDITIONAL, and STOP are results of the protocol. R is not raised.
K is not raised. Games, cycles, and the learning rate are not changed, and
a third seed is not opened.

## Data that stays sealed

V666 does not load:

- `runs/x2/data/confirm.json`, tune, or train
- V420 `HOLDOUT_C`, `v4_tune_v1`, or the V420 dev cell used to decide S1
- V500 TEST symmetry classes, or any split used to choose V500's width
- P1, V1, or Train1 checkpoints, as the initial player or as a confirmation
  side
- The confirmation games of this protocol, until both arms of that seed
  have finished training and this file is on `origin`

## What stays untouched

- Workstation branches are not merged into this branch.
- The X1, X2, V420, V500, H3, and R15 tables are not edited to agree with
  a V666 hope.
- The paper does not quote a V666 playing score before the MEASURED heading
  exists.

## Status

**STOPPED BY DECISION.** The one-pass seed-1 arm finished six cycles. The
recurrent seed-1 arm finished cycle 0, and the driver was stopped before
cycle 1. Seed 2 and both 192-game arenas were not run. The measured scores
are in `docs/V666_PARTIAL.md`. They are not the confirmation gate.
