# Chimera V2 — experiment ledger

Branch `experiment/hp-r15-h3-integration`. Architecture contract: `HP_X2_ARCHITECTURE.md`.
Labels: MEASURED / INFERRED / NOT RUN. Nothing below is a result until it is under a
MEASURED heading with a log path.

## X2-PRE — pre-registration (committed BEFORE any confirmation-set evaluation)

### Question
Does exact progressive tool information (root facts → successor observations →
opponent-reply sets) let a *bounded gated neural planner* choose the forcing first move of
a mate-in-2 better than (a) seeing only root facts and (b) seeing all the same
information in one pass?

### Task and data (`recur64 x2 gen`, `docs/HP_X2_ARCHITECTURE.md`)
* White to move, pawnless KQK / KRK / KQQK / KQRK / KRRK, `fresh_no_history_v1`.
* No mate in one; ≥ 1 first move forces mate in two; correct fraction ≤ 0.15; at least
  one correct move shares its CandidateFactsV1 vector with an incorrect move.
* Splits: train 5 × 2400, tune 5 × 52, confirm 5 × 52; separate seeds
  (20262001 / 20262002 / 20262003); exact-FEN AND 8-symmetry-canonical disjoint from each
  other and from the V1 evaluation/training data. Confirm/tune/train labels are all
  re-verified 100 % through `GameState`. Chance top-1 = mean(correct/legal) is reported per
  set.
* MEASURED pool limits (`runs/x2/gen.log`, not committed): KQK and KRK have only a few
  hundred distinct symmetry classes satisfying the filters (sampled unique KQK ≈ 560, KRK
  ≈ 440), so their TRAIN counts are capped at 300 each (`--train-small-family-cap`); the
  other three families supply 3800 each: train = 12 000 (300/300/3800/3800/3800). Tune and
  confirm stay balanced at 52 per family (260 each). The root-fact ambiguity filter almost
  never rejects (quiet moves share all-zero fact vectors): non-ambiguous rejections were 0–30
  per thousands of candidates. Mean chance top-1: train 0.0589, tune 0.0542, confirm 0.0590.
  Capacity audit: max legal 60 (train), 54 (tune), 58 (confirm); max replies 8 everywhere;
  overflow 0; non-fresh 0.
* Capacity: `w_cap = 64`, `r_cap = 16`; the audit is recomputed from the positions at the
  start of every train/eval/bench and the run refuses on any overflow.

### Variants (visual OFF, 2 seeds each: 1, 2)
| | schedule | training budgets |
|---|---|---|
| A root-only | `root_only` | fixed T=1 |
| B all-info one-pass | `all_at_once` | fixed T=1 (Replies horizon at T1) |
| C progressive | `progressive` | `uniform_1_4_v1`: each update has one micro-batch per T=1..4, final-readout-only loss (`budget_final_v1`) |

Same data, optimizer, update count, seeds, loss and micro-batching for all variants.

### Loss (chosen before results)
Policy cross-entropy to the uniform-over-correct target, plus **0.1 ×** WDL cross-entropy
toward "win" (every exact mate-in-2 root is a win). Policy is the primary objective.

### Optimization
AdamW (project default), warm-up 30 updates, one LR for every budget. LR chosen from
{3e-5, 1e-4, 3e-4} on the **tune** set by best mean tune top-1 at the largest evaluated
budget of the progressive variant (for A/B: T=1); ties broken by lower tune CE. Train loss
alone is never used. The selected LR is applied to all three variants.

### Primary evaluation
Same weights, confirm set, T=1..4 for C; T=1 for A and B. Metrics per position: exact
top-1 (argmax ∈ correct set), probability mass on the correct set, CE to the uniform
target, entropy; planner RMS / delta / gate / attention shares.

### Decision rules (position-clustered paired bootstrap, 2000 deterministic resamples,
on seed-averaged per-position differences; "every seed positive" uses per-seed mean
differences)
* **Q1 tool-use signal**: progressive T3 or T4 − progressive T1 on exact top-1: mean > 0,
  95 % CI wholly > 0, both seeds > 0. (Two comparisons are examined; this is reported, not
  hidden.) Mass is reported alongside.
* **Q2 iterative-integration signal**: progressive T4 − all-info T1 on exact top-1: mean > 0,
  CI wholly > 0, both seeds > 0. A tie is "PARTIAL GO – TOOL": tool information works,
  recurrent integration has not earned itself.
* **Q3**: progressive T4 − T3; a clean positive is evidence of post-acquisition neural
  refinement; a tie means the final step is redundant (not a failure if Q2 holds).
* **Planner stable**: T1..T4 planner RMS finite and max/min < 4 for every seed.
* **Outcome**: FULL GO = Q1 ∧ Q2 ∧ stable. PARTIAL GO – TOOL = Q1 ∧ ¬Q2. PARTIAL GO –
  PLANNER = ¬Q1 ∧ progressive beats root-only (T1/T3/T4 vs A) ∧ stable (family breakdown
  reported). NO-GO otherwise, or if the planner cannot train stably after one bounded
  optimization check.
* **One rescue only** (structured process supervision: an intermediate head at T2/T3 for the
  fraction of replies with a mating continuation / all-replies-covered, final head still
  the forcing root move; normalized scales; one bounded comparison) — allowed only if the
  progressive model has the information but fails to use it. No further rescues.
* Visual A/B (off vs on, identical setup) only after a TOOL-USE SIGNAL.

### Compute honesty
Training reads a **cached** Replies-horizon world model (`tool_compute_mode = cached`,
recorded in `experiment.json`); it is capability training only. Every latency /
compute-frontier number comes from LIVE horizon-correct execution (`x2 eval`, `x2 bench`).
Cached and live numbers are never compared.

### Not done (by design)
No self-play, no PUCT, no retrieval, no external engine/data, no replay mixing.
The model is an analysis model under `fresh_no_history_v1`; it must not be used as a
self-play evaluator.

## Measured results
*(none yet — see `HP_X2_BUILD_RESULTS.md` for engineering gates)*

## X2-E1 — primary V2 confirmation (MEASURED; evidence in `docs/evidence/x2/`)

Rules were frozen in X2-PRE (commit 6c4800a) before any confirm evaluation. LR screen on
tune, progressive, 300 updates, seed 1 (`prog-lr*.log`): tune top-1 at T4 = 0.262 (3e-5),
1.000 (1e-4), 1.000 (3e-4); tie broken by CE 0.4443 < 0.4547 → **3e-4** for every variant.
All six runs: 300 updates × 128 positions, seeds 1 and 2, visual off, cached tool mode
for training, LIVE tool execution for evaluation.

Confirm set (260 positions, chance top-1 0.0590), seed-averaged:

| | T1 | T2 | T3 | T4 |
|---|---|---|---|---|
| A root-only | 0.608 | – | – | – |
| B all-info one pass | 1.000 | – | – | – |
| C progressive | 0.552 | 0.660 | 1.000 | 1.000 |

* Q1 (T3/T4 − T1, top-1): +0.448, CI [+0.394, +0.502], both seeds positive → **SIGNAL**
  (mass +0.649).
* Q2 (progressive T4 − all-info T1): 0.000, CI [0,0] → **no iterative-integration signal**
  (mass −0.0002).
* Q3 (T4 − T3): exactly 0 on every position → the final integration step is redundant.
* Progressive T1 is *below* root-only (−0.056, CI [−0.090, −0.023]); T3/T4 − root-only
  +0.392 (SIGNAL). Planner stable (RMS ratio < 4 in both seeds).
* **OUTCOME as recorded on 2026-09-30: PARTIAL GO – TOOL.** The exact world-model
  information is what solves the task and a progressively-trained network exploits it at
  T3; a one-pass network exploits the same information equally well. Recurrent integration
  was reported as not having earned itself.

**This outcome does not test recurrence.** The reply record's next-player mate count is
the label. The coprocessor test
`a_forced_mate_in_two_is_recoverable_from_facts_alone` shows a trivial rule recovers
every forcing first move from that byte. Both B and C reached 1.000 because thought 3
(and all-info at T1) is handed the answer. The caveat below said this at the time. The
code now withholds that channel unless `expose_next_mate_counts = true`, and `x2 train`
/ `x2 eval` refuse the leaking setting unless `--allow-known-label-leak` is passed.
The measured table above is unchanged and is not a recurrence result.

Caveats (INFERRED): the reply-set records include next-player mate counts, so the task is
close to solvable from a single feature once replies are visible (ceiling at 1.000 for both
B and C); this task cannot discriminate recurrence from one-pass integration. No process
supervision rescue was run: the rescue is only permitted when the information is available
but unexploited, and here it is fully exploited. Visual A/B not run (allowed after a tool
signal; nothing indicates it is needed). Two seeds, 300 updates per run.

Compute (MEASURED, `bench.json`, 256 confirm positions, native/WASM byte-identical at every
horizon): Root 41.7 µs/pos native (33 root moves applied, 0 reply work), Successor 43.1,
Replies 536 µs/pos (98 reply moves applied, 3530 next-player moves enumerated); WASM
0.50 / 1.43 / 26.5 ms/pos. GPU forward per batch of 32 (steady): T1 31.0 ms, T2 39.2,
T3 58.2, T4 63.5; tool CPU 0.7 / 0.7 / 11.5 / 11.5 ms; board encoder runs 1 at every T;
peak VRAM 515 MiB forward, 1607 MiB training (batch 32 micro-batches).

## X2-E2 — withheld next-player mate count (pre-registered; confirm MEASURED)

This section is the pre-registration. It is committed before any confirmation-set
evaluation of this protocol. The confirm file is not an input to the learning-rate
screen, to training, or to the choice of learning rate. Its hash is recorded so a
later eval can show it was the same file.

### Why
X2-E1 measured a leaked task. Planner feature 15 was the reply record's next-player
mate count, and both the all-info net and the progressive net scored confirm top-1
1.000. That table stays where it is. It is not a recurrence result.

### Same task, label removed
`expose_next_mate_counts = false` in `configs/x2_progressive_cuda.toml`,
`configs/x2_allinfo_cuda.toml`, and `configs/x2_rootonly_cuda.toml`. Planner feature
15 is written as 0. Packed byte 13 is unchanged, so the audit and the native/WASM
parity still see the count. `x2 train` and `x2 eval` refuse the flag being true
unless `--allow-known-label-leak` is passed. E2 does not pass that flag. A config
that omits the key still deserializes as exposed, which is how X2-E1 was trained;
those checkpoints are not reloaded here.

The successor board is still the position after the move. Learning mate-in-1 from
that board is the question. A precomputed mate count is not.

### Data (not regenerated)
Same files as X2-E1. SHA-256 measured on 2026-11-27 and checked against the E1 run
records (`runs/x2/main/progressive-s1/experiment.json` and
`docs/evidence/x2/progressive-s1-confirm.json` field `data_sha256`):

| file | sha256 |
|---|---|
| `runs/x2/data/train.json` | `943bec444aa05c13c6d2cb9c3a513e26ac1668c81d2fbec7ca06f55789b89790` |
| `runs/x2/data/tune.json` | `acff10f7e59ffe7e856b8af4e6d43f3ccd2daa1ae29801c50d0a7fda6554b037` |
| `runs/x2/data/confirm.json` | `d63519acb69a048d72702848d1a3b35d6f6e80c161d9a0b86b4286ee07ee556d` |

Splits, filters, and chance top-1 stay the X2-PRE numbers. Confirm stays sealed
until the six trainings below have finished.

### Protocol
Same as X2-PRE, with the learning rate chosen again because 3e-4 was selected on
the leaked task.

* Variants A root-only `fixed_1`, B all-info `fixed_1`, C progressive
  `uniform_1_4_v1`. Visual off. Seeds 1 and 2.
* 300 updates, 128 positions per update, micro-batch 32, AdamW, value weight 0.1,
  warmup 30 updates, `--eval-every 100` on the tune set only. Final tune summary
  is written. The confirm file is not passed to `x2 train`.
* Learning-rate screen: progressive, seed 1, `{3e-5, 1e-4, 3e-4}`, on tune only.
  Pick the highest T4 top-1. Break a tie by lower T4 CE. Train loss is not the
  criterion. Apply that one learning rate to all six runs. Do not open confirm
  while choosing.
* Decision rules Q1, Q2, Q3, planner stability, and the outcome labels are the
  ones frozen in X2-PRE. No process-supervision rescue is part of this
  pre-registration. Visual A/B is not part of E2.
* Training reads the cached Replies-horizon world model. Every latency number
  comes from live `x2 eval` or `x2 bench`. Cached and live times are not compared.
* One binary for every arm:
  `cargo build --release -p recur64-cli --features cuda`,
  `CARGO_TARGET_DIR=target-dev`, toolchain 1.97.1, Burn 0.21.0,
  `CUDARC_CUDA_VERSION=12090` from `.cargo/config.toml`. Cargo keeps the default
  `cpu` feature on. `fusion` and `autotune` stay off. D55 measured those on the
  main model, not on Chimera V2. The X2-E1 binary is not reused.
* The loss is unchanged. The host reads the loss scalar after backward has been
  queued, and refuses a non-finite sum before the optimizer step. The measured
  step time is in the six-trainings section below. It is slower than X2-E1.
* Outputs go to `runs/x2/e2/`. `runs/x2/lr` and `runs/x2/main` are left as the
  X2-E1 record.
* Launch scripts: `scripts/x2-e2-lr-screen.sh`, `scripts/x2-e2-train.sh`,
  `scripts/x2-e2-confirm.sh`. The confirm script is a separate step. It runs
  live `x2 eval` on the confirm file, then `x2 analyze` for Q1/Q2/Q3. It does
  not run until this section is on `origin` and `runs/x2/e2/main/done.txt`
  exists.

### Stop
If the screen does not produce three finite `tune-summary.json` files, do not
pick a learning rate and do not open confirm. If a run hits a non-finite loss
or the GPU errors, stop that arm and record the log. Do not raise the update
count to chase a score. 300 updates is the same compute as X2-E1.

### Learning-rate screen (MEASURED, tune only)

Progressive, seed 1, 300 updates, binary `e06168d`. Confirm was not read.
Logs: `docs/evidence/x2-e2/lr/` (copies of `runs/x2/e2/lr/prog-lr3e-5.log`,
`prog-lr1e-4.log`, `prog-lr3e-4.log`).
Each `experiment.json` records `expose_next_mate_counts: false`.

| lr | tune T4 top-1 | tune T4 CE | wall | peak VRAM |
|---|---|---|---|---|
| 3e-5 | 0.2077 | 3.0391 | 352s | 1667 MiB |
| 1e-4 | 0.4923 | 2.1243 | 355s | 1667 MiB |
| 3e-4 | 0.6692 | 1.4864 | 352s | 1667 MiB |

Highest T4 top-1 wins, then lower T4 CE. **3e-4** is selected. There is no tie.
Tune chance top-1 is 0.0542. All three runs finished update 300 with a finite
loss. These numbers are not a confirmation result. On this non-leaking task the
tune T4 score does not saturate at 1.000, which is what the leaked X2-E1 screen
did at both 1e-4 and 3e-4.

Steady updates on this binary took about 1.12s, against about 0.74s in the
X2-E1 `prog-lr3e-4.log`. The logged loss was still holding the autodiff graph.
The six trainings use the follow-up that detaches that value before backward.
The learning rate does not change.

### Status
Learning rate selected: 3e-4. The six trainings and the confirm evaluation are
MEASURED below.

### Six trainings (MEASURED)

Binary `7e32d9a`, learning rate 3e-4, 300 updates, seeds 1 and 2. Every run
finished with a finite loss. `expose_next_mate_counts` is false in each
`experiment.json`. Logs: `docs/evidence/x2-e2/train/`.

| run | wall | peak VRAM |
|---|---|---|
| root-only s1 / s2 | 199s / 198s | 1155 MiB |
| all-info s1 / s2 | 391s / 388s | 1507 MiB |
| progressive s1 / s2 | 345s / 345s | 1667 MiB |

Final tune top-1, not used for the decision: root 0.5615 / 0.5115; all-info
0.7077 / 0.6423; progressive T4 0.6615 / 0.6731. Tune chance top-1 is 0.0542.

The detached-loss binary did not recover the X2-E1 step time. A 40-update
check (`runs/x2/e2/timing`, not a result) stayed near 1.10s per progressive
update, against about 0.74s in the X2-E1 log. The six progressive runs above
are 345s for 300 updates.

### Confirm (MEASURED)

Live `x2 eval` on `runs/x2/data/confirm.json`. The file sha256 is
`d63519acb69a048d72702848d1a3b35d6f6e80c161d9a0b86b4286ee07ee556d`, the same
value frozen above. Evidence: `docs/evidence/x2-e2/confirm/`. Chance top-1
0.0590. Seed-averaged:

| | T1 | T2 | T3 | T4 |
|---|---|---|---|---|
| A root-only | 0.610 | – | – | – |
| B all-info one pass | 0.723 | – | – | – |
| C progressive | 0.569 | 0.727 | 0.710 | 0.710 |

Per seed, top-1: root 0.6385 / 0.5808; all-info 0.7308 / 0.7154; progressive
T1 0.5231 / 0.6154, T2 0.7154 / 0.7385, T3 0.7038 / 0.7154, T4 0.7038 / 0.7154.

* Q1 (T3 or T4 − T1, top-1): +0.140, CI [+0.094, +0.188], both seeds positive
  → **SIGNAL**. Mass +0.133, CI wholly above 0.
* Q2 (progressive T4 − all-info T1, top-1): −0.013, CI [−0.046, +0.019]
  → **no iterative-integration signal**. Mass −0.034, CI [−0.046, −0.021],
  wholly below 0. The decision rule uses top-1. On top-1 the one-pass net is
  not a significant win either (reverse CI crosses 0).
* Q3 (T4 − T3): exactly 0 on every position. The fourth thought does not
  change the decision.
* Progressive T1 is below root-only (−0.040, CI [−0.081, −0.002]). Progressive
  T3 and T4 beat root-only by +0.100, CI [+0.054, +0.148], both seeds positive.
* Planner stable across T1..T4 (RMS ratio < 4 in both seeds).
* Family T4−T1 top-1: KQK +0.221 [+0.067, +0.375], KRK +0.250 [+0.154, +0.356],
  KQRK +0.115 [+0.038, +0.202], KQQK +0.087 [−0.010, +0.183], KRRK +0.029
  [−0.029, +0.087]. The overall signal is not uniform.
* **OUTCOME: PARTIAL GO – TOOL.** Exact reply information raises progressive
  accuracy from T1 to T3. One pass over the same information matches it. The
  extra integration step does not.

T2's seed-averaged top-1 is 0.727, above T4. Q1 is defined on T3 and T4, so
this does not change the outcome.

This is not the X2-E1 table. There, all-info and progressive T3/T4 were 1.000
with the mate count exposed. Root-only, which never received that count, is
0.610 here and was 0.608 there. No strength claim follows from these scores.
The confirm pass itself took 35s of wall clock for all six evals; the first
forward of each process includes startup, so those forward seconds are not a
new latency benchmark.

## X2-E3 — selective successor queries (pre-registered; confirm MEASURED)

This section is the pre-registration. It is committed before any confirmation-set
evaluation of this protocol. Confirm is not an input to K, to the learning-rate
screen, to training, or to the choice of learning rate. The confirm hash below
is the file that a later eval has to match.

### Why
X2-E2's jump is at the successor board. With the mate count withheld, the reply
summary does not raise top-1, and one pass over the full dump matches sequential
integration of that dump. The next question is whether choosing which successor
to inspect, under a matched query budget, beats seeing a fixed set of the same
size. Recurrence has not earned itself on the dump protocol. This experiment
does not rerun it.

### Question
On the same mate-in-2 positions, with replies off:

* Q1. Does seeing K successor boards beat K planner steps that see none?
* Q2. Does choosing the next board from what the earlier boards showed beat
  choosing the same number of boards up front, from candidate tokens only?
* Q3. What does the last query add? Reported. Not a gate.

### Data (not regenerated)
Same sealed files as X2-E2. SHA-256 measured for E2 and cited here. They are
checked again at train time into `experiment.json`.

| file | sha256 |
|---|---|
| `runs/x2/data/train.json` | `943bec444aa05c13c6d2cb9c3a513e26ac1668c81d2fbec7ca06f55789b89790` |
| `runs/x2/data/tune.json` | `acff10f7e59ffe7e856b8af4e6d43f3ccd2daa1ae29801c50d0a7fda6554b037` |
| `runs/x2/data/confirm.json` | `d63519acb69a048d72702848d1a3b35d6f6e80c161d9a0b86b4286ee07ee556d` |

### K
`K = 2`. It is the smallest budget at which the second query can depend on the
first. E2 eval files store per-position top-1, mass, and CE. They do not store
per-candidate rankings, so the root model's tune top-2 coverage was **NOT
MEASURED** and was not used to choose K. K is frozen here. It will not be
raised after E3 results.

### Arms
Same geometry as X2-E2. Visual off. `expose_next_mate_counts = false`. Fact
shortcut off. Seeds 1 and 2. Every arm trains at `--budget fixed_2`.

| | config | schedule | what the K steps see |
|---|---|---|---|
| A root | `configs/x2_e3_root_cuda.toml` | `root_only`, `query_k = 2` | no successor |
| B blind | `configs/x2_e3_blind_cuda.toml` | `blind_queries`, `query_k = 2` | K boards chosen once from candidate tokens, then held fixed |
| C sequential | `configs/x2_e3_sequential_cuda.toml` | `sequential_queries`, `query_k = 2` | one new board per thought, chosen from state that has seen only the earlier reveals |

The selector is not trained on the correct-move label. Forward selection is
hard top-K (higher logit, then lower index, legal mask only). The backward
estimator is straight-through, and the forward values are the hard mask.
Unselected successor features are exact zeros in the planner and in the policy
MLP, and their attention keys are masked. Reply tokens are not built. The
training cache horizon is Successor, so reply bytes are not in the training
tensors.

The world model still expands every legal successor, and the encoder runs on
the full buffer. `successor_encodes` is that count. It is not a query-cost or
latency result. Do not compare masked-query wall clock to a claim that only K
boards were computed.

The two query linears are present on every schedule, including the dump
schedules, and the dump schedules do not read them. E2 configs keep `query_k`
at the omitted-key default of 0. An E2 checkpoint does not load into this
module: the record gained those linears. E3 trains from scratch.

`x2 info` on `configs/x2_e3_sequential_cuda.toml`, before any training:
14,407,296 parameters, 57.6 MB fp32. The query selector is 578 of them, and
the subsystem breakdown sums to the total. Mate counts are withheld. On a
2-position probe, T=1..4 report horizon successor, `reply_set_encodes` 0,
`successor_encodes` 128 (the full `w_cap` buffer, not K), and 0 reply records.
That encode count is the accounting above, not a query-cost result.

### Optimization
300 updates, 128 positions per update, micro-batch 32, AdamW, value weight 0.1,
warmup 30, `--eval-every 100` on tune only. The learning rate is chosen again
on the sequential arm, seed 1, grid `{3e-5, 1e-4, 3e-4}`. Rule: highest final
tune T2 top-1, then lower T2 CE. Train loss is not the criterion. That one
learning rate is applied to all six runs. Do not reuse 3e-4 from E2 by
assumption. Do not open confirm while choosing.

### Decision (position-clustered paired bootstrap, same machinery as X2-PRE)
Seed-averaged per-position differences. Signal means mean > 0, 95% CI wholly
above 0, and both seeds positive. The metric is top-1. Mass is reported beside
it and is not the gate.

* **Q1** sequential T2 − root T2 top-1. Queries help.
* **Q2** sequential T2 − blind T2 top-1. Conditioning the next query helps.
* **Q3** sequential T2 − sequential T1 top-1. Reported. Not a gate.
* **Outcome**: FULL GO = Q1 ∧ Q2. PARTIAL GO - TOOL = Q1 ∧ ¬Q2. NO-GO
  otherwise.
* Planner RMS across T1..T2, finite and max/min < 4, is reported and is not a
  gate.
* Family breakdown of Q1 is reported.
* Diagnostic, not a gate: fraction of positions whose selected set contains a
  correct move (`query_hit`), blind and sequential, at T2.

`x2 analyze --k 2` implements these rules. `--prog` is sequential, `--allinfo`
is blind, `--root` is the matched-depth root. Omitting `--k` keeps the X2-E2
T3/T4 rules.

No process-supervision rescue. No visual A/B. No further updates of the E2
dump protocol. This checkout does not move onto workstation self-play.

### Build and launch
One binary for every arm, built only after this section is committed, from a
clean tree, so the baked git SHA is not `-dirty`:

`cargo build --release -p recur64-cli --features cuda`,
`CARGO_TARGET_DIR=target-dev`, toolchain 1.97.1, Burn 0.21.0,
`CUDARC_CUDA_VERSION=12090` from `.cargo/config.toml`. Cargo keeps the default
`cpu` feature on. `fusion` and `autotune` stay off.

A 1-update CUDA smoke of the sequential arm, tune data only, is a pipeline
check. It is not a result. The learning-rate screen starts after that smoke
is finite.

Scripts: `scripts/x2-e3-lr-screen.sh`, `scripts/x2-e3-train.sh`,
`scripts/x2-e3-confirm.sh`. Outputs go to `runs/x2/e3/`. `runs/x2/e2/` is left
as the E2 record. The confirm script is a separate step. It does not run until
this section is on `origin` and `runs/x2/e3/main/done.txt` exists. Train
refuses a uniform budget and refuses a fixed T other than `query_k`.

### Stop
If the screen does not produce three finite `tune-summary.json` files, do not
pick a learning rate and do not open confirm. If a run hits a non-finite loss
or the GPU errors, stop that arm and record the log. Do not raise the update
count, and do not raise K, to chase a score. 300 updates is the same update
count as X2-E2.

### Learning-rate screen (MEASURED, tune only)

Sequential arm, seed 1, 300 updates, binary `ba29c4d`. Confirm was not read.
A 1-update smoke on that binary finished with a finite T2 loss. The smoke is
not a result and was not used to choose the rate. Logs and tune summaries:
`docs/evidence/x2-e3/lr/`. Each `experiment.json` records
`expose_next_mate_counts: false`, `info_schedule: sequential_queries`,
`query_k: 2`, and world-cache horizon `successor`.

| lr | tune T2 top-1 | tune T2 CE | train wall | peak VRAM |
|---|---|---|---|---|
| 3e-5 | 0.1615 | 3.0779 | 283s | 1251 MiB |
| 1e-4 | 0.5577 | 2.1531 | 283s | 1251 MiB |
| 3e-4 | 0.5500 | 1.8546 | 283s | 1251 MiB |

Train wall is the save line, before the final tune eval. Highest T2 top-1
wins, then lower T2 CE. **1e-4** is selected. There is no tie. 3e-4 has the
lower T2 CE and is not selected. Train loss was not the criterion. `query_hit`
is in the tune summaries and was not an input to this choice.

Tune chance top-1 is 0.0542. All three runs finished update 300 with a finite
loss. These numbers are not a confirmation result. Steady updates, 260 through
300, took about 0.93s. Peak VRAM was 1251 MiB on the 4GB RTX 2050.

### Six trainings (MEASURED)

Binary `ba29c4d`, learning rate 1e-4, 300 updates, seeds 1 and 2, budget
`fixed_2`. Every run finished update 300 with a finite loss.
`expose_next_mate_counts` is false in each `experiment.json`. Root recorded
`tool_compute_mode: none` and `world_cache: null`. Blind and sequential
recorded world-cache horizon `successor`. Logs: `docs/evidence/x2-e3/train/`.

| run | wall | peak VRAM |
|---|---|---|
| root s1 / s2 | 215s / 214s | 1155 MiB |
| blind s1 / s2 | 278s / 277s | 1251 MiB / 1258 MiB |
| sequential s1 / s2 | 283s / 281s | 1251 MiB |

Final tune T2 top-1, not used for the decision: root 0.4769 / 0.5577; blind
0.4154 / 0.5000; sequential 0.5115 / 0.5269. Tune chance top-1 is 0.0542.

### Confirm (MEASURED)

Live `x2 eval` on `runs/x2/data/confirm.json`, then `x2 analyze --k 2`.
The file sha256 is
`d63519acb69a048d72702848d1a3b35d6f6e80c161d9a0b86b4286ee07ee556d`, the same
value frozen above. Each eval has 260 positions. Evidence:
`docs/evidence/x2-e3/confirm/`. Chance top-1 0.0590. Seed-averaged:

| | T1 | T2 |
|---|---|---|
| A root | 0.5673 | 0.5673 |
| B blind | 0.5462 | 0.5462 |
| C sequential | 0.5731 | 0.5769 |

Per seed, T2 top-1: root 0.5692 / 0.5654; blind 0.5192 / 0.5731; sequential
0.5731 / 0.5808. Sequential T1 is 0.5654 / 0.5808. Root T1 equals T2 on both
seeds. Blind T1 equals T2 on both seeds.

* Q1 (sequential T2 − root T2, top-1): +0.0096, CI [−0.0173, +0.0385], seeds
  +0.0038 and +0.0154 → **no signal**. Mass +0.0022, CI [−0.0031, +0.0076],
  no signal.
* Q2 (sequential T2 − blind T2, top-1): +0.0308, CI [+0.0058, +0.0596], seeds
  +0.0538 and +0.0077 → **SIGNAL**. Mass +0.0137, CI [+0.0069, +0.0200],
  also a signal. Mass is not the gate.
* Q3 (sequential T2 − T1, top-1): +0.0038, CI [−0.0058, +0.0135], seeds
  +0.0077 and +0.0000. Reported. Not a gate. No signal.
* Family sequential T2 − root T2 top-1: KQK +0.0000 [−0.0962, +0.0962],
  KQQK +0.0000 [−0.0481, +0.0481], KQRK −0.0288 [−0.0962, +0.0192],
  KRK +0.0962 [+0.0288, +0.1731], KRRK −0.0192 [−0.0673, +0.0288]. Only KRK's
  interval is wholly above 0. The overall Q1 result is unchanged.
* Planner stable across T1..T2 (RMS ratio < 4). Reported. Not a gate.
* `query_hit` at T2, diagnostic, not a gate: blind 0.2962 (seeds 0.3731 /
  0.2192), sequential 0.2327 (seeds 0.2731 / 0.1923).
* Root confirm stats: 0 successor records and 0 reply records. Blind and
  sequential: 8593 successor records across the 260 positions, which is every
  legal successor and not K, and 0 reply records. That expansion is not a
  query-cost result.
* **OUTCOME: NO-GO.** Q1 is false and Q2 is true. FULL GO required both.
  PARTIAL GO - TOOL required Q1.

No strength claim follows from these scores. The confirm pass took 29s of
wall clock for the six evals and the analysis. The first forward of each
process includes startup, so those forward seconds are not a latency
benchmark. K was not raised after these numbers.
