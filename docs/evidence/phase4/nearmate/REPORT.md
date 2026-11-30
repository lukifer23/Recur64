# Near-mate curriculum feasibility (`nearmate_feasibility_v1`)

**Date:** 2026-11-29  
**Status:** data-quality feasibility experiment only. No training, no strength claim, no tablebase or engine labels. D51 and all scientific defaults are unchanged.

## Hypothesis / question

Can Recur64 produce a useful set of legal K+Q vs K and K+R vs K positions in which the side to move can force checkmate within a small, exactly verified number of plies?

This is deliberately different from D51. D51 generated uniformly random won-material starts, did not prove a forced mate, and its stage 2 pilot was NO-GO: too few useful positions, mostly drawn, and the trained network converted heavy endgames worse than the untrained one. Here the order is reversed: **prove the forced mate first, then keep the position.** The experiment tests the data precondition for a reverse curriculum before any training compute is spent.

## Identity and settings

| item | value |
|---|---|
| experiment | `nearmate_feasibility_v1` |
| generator | `edge_biased_v1` (documented proposal bias) |
| verifier | `exhaustive_minimax_v1` |
| split | `sha256_d4_color_v1` |
| seed | `20261129` |
| families | `KQvK`, `KRvK` |
| side to move | the strong side |
| mate bound | odd plies 1/3/5/7, minimal recorded |
| target | 32 verified positions per family |
| attempts | 200,000 per family |
| wall limit | 300 s per family (main generation and the optional probe) |
| split ratio | 25% held out (`round(n * 0.25)`, lowest SHA-256 ranks) |
| rules | Rules Profile V1, standard chess, cozy-chess 0.3.4 |
| labels | none; no tablebase, engine, material reward or adjudication |

The checked-in definition is `configs/experiments/nearmate-v1.toml`.

### How the verifier works

At attacker nodes, **one** legal move must force mate. At defender nodes,
**every** legal move must lead to mate. Checkmate wins; stalemate,
insufficient material and every other draw fail. The search is exact and
iterates odd bounds 1, 3, 5, 7, recording the minimal one. Threefold repetition
is tracked along the line under Rules Profile V1; the halfmove clock starts at
0 and the bound is 7 plies, so the 50-move rule cannot bind. There is no
history before the generated start position, so a repetition count starts at 1.

All positions are standard FEN and flow through the existing
`GameState` / Observation V1 / Action V1 path when searched; the labelled
baseline exercises exactly that path. The verifier uses the same
`recur64-core` cozy-chess legal move generation as the rest of the repository.

### How duplicates and split leakage are prevented

- Exact duplicates and obvious board-symmetry equivalents are rejected before
  acceptance.
- The canonical key maps the strong side to White and takes the
  lexicographically smallest placement over the 8 dihedral board symmetries.
  This covers exact duplicates, rotations/reflections, and colour-swapped
  equivalents.
- The split rank is `SHA-256("nearmate_feasibility_v1|family|seed|canonical_key")`.
  The lowest ranks are held out and the rest are train. Because split
  membership is a function of the canonical key, a symmetry equivalent cannot
  cross the split.
- An independent pure-Python audit re-derived every key and every one of the
  8 transforms for all 64 positions (`audit_canonical.py`,
  `audit-canonical.json`): 64 unique keys, 0 mismatches, 0 transform failures,
  0 train/held-out overlap.

## Method

1. Propose a placement from the deterministic SplitMix64 stream.
   - `edge_biased_v1`: weak king on an edge/corner with probability 3/4,
     strong king 2-3 squares away, major piece 1-4 squares from the weak king
     and not giving check.
   - This is a proposal, not a uniform sample. Acceptance rates below are
     properties of this proposal, not chess-wide prevalence.
2. Reject illegal or useless placements:
   - wrong material, extra pieces, pawns;
   - adjacent kings;
   - side not to move in check;
   - terminal (checkmate, stalemate, insufficient material);
   - side to move not the strong side.
3. Canonicalise, reject duplicates/symmetry equivalents, and run the exact
   forced-mate verifier up to 7 plies.
4. Keep verified positions until 32 are accepted or the attempt/time budget is
   exhausted. Report shortages honestly; never lower the bound or accept an
   unverified position.
5. Rank by SHA-256 and assign 8 held out / 24 train per family.
6. Run a secondary, bounded **uniform-placement** probe (200 attempts per
   family) to estimate natural near-mate prevalence without contributing to
   the accepted set. This is an estimate with 200 samples, not a precise rate.

An independent pure-Python KQK/KRK minimax (`audit_mate.py`,
`audit-mate.json`) re-checked all 64 positions: for each, the claimed bound is
a forced mate and bound - 2 is not. All 64 matched (0 mismatches).

## Results

### Main generation

The recorded run completed both families at the target, with 101 attempts and
64 accepted positions. Family generation took 1.11 s; the optional uniform
probe took 7.91 s; process wall was 9.02 s. The run was single-threaded
(0.996 cores), used 8.8 MiB peak RSS, and ran from a clean source tree
(`git_dirty = false`) at commit `8dbc572`.

| family | attempts | legal | accepted | acceptance | verified/legal | train | held-out | stopped by | depth histogram (plies:count) | verification nodes | family seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| KQvK | 37 | 37 | 32 | 0.8649 | 0.8649 | 24 | 8 | target reached | 1:8, 3:9, 5:4, 7:11 | 3,649,961 | 0.59 |
| KRvK | 64 | 64 | 32 | 0.5000 | 0.5000 | 24 | 8 | target reached | 1:10, 3:11, 5:6, 7:5 | 302,476 | 0.52 |

Rejections were honest: KQvK had 5 non-mates and 0 duplicates; KRvK had 31
non-mates and 1 duplicate. No placement was structurally illegal in this run
(the proposal constructs the right material and the parsers/validator reject
anything else).

Combined depth distribution: 1 ply: 18; 3 plies: 20; 5 plies: 10; 7 plies: 16.
All 64 positions are exact forced mates under the verifier and the independent
Python audit.

### Secondary uniform-placement probe

| family | requested | attempts | legal | verified | prevalence | prevalence/legal | depth (plies:count) | stopped by | seconds |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| KQvK | 200 | 200 | 121 | 27 | 0.1350 | 0.2231 | 1:2, 5:6, 7:19 | attempts completed | 6.15 |
| KRvK | 200 | 200 | 137 | 14 | 0.0700 | 0.1022 | 1:1, 3:8, 5:5 | attempts completed | 1.76 |

This suggests near-mate positions are not vanishingly rare under uniform KQK/KRK
placement, but 200 attempts is a small sample and the edge-biased proposal is
what produced the accepted set. Do not read the proposal acceptance rate as a
uniform prevalence estimate.

### Labelled Micro-checkpoint baseline

This is an **instrumentation baseline**, not a Phase 4 strength measurement and
not comparable to the D51 F10 64-sim probes.

- No F10 reference v2 or snapshot-005 checkpoint is present in the available
  `runs/` artifacts on this machine.
- Available checkpoints are Micro smoke checkpoints (`width=192`, head v2):
  - candidate: `micro-smoke-step4`, model id `0f41f8ff…`, step 4, 190 examples,
    CPU smoke training;
  - control: `micro-untrained-step0`, model id `7556657b…`, step 0, frozen by
    `freeze-reference --config configs/smoke.toml` (seed 1).
- Matched settings: recurrence 1, 16 simulations/move, `c_puct = 1.0`,
  temperature 0, argmax from ply 0, solver off, 32-ply cap, 8 train positions
  per family selected round-robin across mate depths (1/3/5/7), held-out
  positions never used.

| model | family | positions | checkmates | delivered | within verified bound | draws | truncated | mean plies |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| micro-smoke-step4 | KQvK | 8 | 2 | 2 | 2 | 6 | 0 | 10.25 |
| micro-smoke-step4 | KRvK | 8 | 3 | 3 | 3 | 5 | 0 | 8.00 |
| micro-untrained-step0 | KQvK | 8 | 3 | 3 | 3 | 5 | 0 | 8.88 |
| micro-untrained-step0 | KRvK | 8 | 2 | 2 | 2 | 6 | 0 | 10.38 |

Both models delivered 5 of 16. The mates delivered were mate-in-1 and a few
mate-in-3; the 5- and 7-ply positions were mostly drawn by threefold
repetition, with some insufficient material after the piece was lost. This is
consistent with the known conversion weakness, but with n = 16 and only a
4-update Micro checkpoint it is **not** evidence of improvement or regression.
It shows that the existing model/search can be exercised on the generated
positions and that the easy end of the set is reachable at 16 sims.

### Native CUDA on this Linux laptop

The GPU is an RTX 2050 4 GiB (compute 8.6), driver 615.78.08. The user-space
CUDA 12.9.1 runtime is at `$HOME/.local/share/Recur64/cuda/12.9.1`. No driver,
security or system settings were changed.

`cuda-smoke` ran the actual graph and **PASSED**: FP32 forward at R=1, backward
+ AdamW, and a checkpoint restore with delta 0. Wall time was 13.12 s
(user 11.09 s, sys 0.55 s). Peak VRAM observed was 178 MiB, maximum utilization
2%, busy-sample mean 1.71%, maximum temperature 56 C. The workload is tiny and
JIT/cold compilation dominates, so utilization is not a throughput measure.

A short synchronized `bench --device cuda` (batch 1 and 16, R=1, 5 iterations,
2 warmups, no training) gave:

| batch | cold ms | warm ms | examples/s |
|---:|---:|---:|---:|
| 1 | 2702.84 | 1.60 | 624.4 |
| 16 | 1982.73 | 4.83 | 3311.1 |

The bench wall time was 7.38 s; peak VRAM 114 MiB, max utilization 2%, busy
mean 1.46%, maximum temperature 56 C. These are bounded smoke numbers, not a
Phase 4 throughput result.

## Linux setup experience

- Host: Omarchy/Arch, kernel `7.2.15-4-omarchy`, AMD Ryzen 5 7535HS (6 cores /
  12 threads), 30 GiB RAM.
- Rust **1.97.1** was already installed under `$HOME/.rustup` and matched
  `rust-toolchain.toml`. `$HOME/.cargo/bin` was **not** on `PATH`; setting it
  for the experiment was the only toolchain work needed. No system packages
  were installed.
- The repository's pinned `Cargo.lock` and the existing user-space CUDA 12.9.1
  runtime were sufficient. The existing CUDA-enabled `target/release/recur64`
  from the main checkout was used read-only for the GPU smoke; the experiment
  itself used a CPU build in the isolated worktree.
- The full gate passed in the worktree: `cargo fmt --all --check`, `cargo
  clippy --workspace --all-targets`, and `cargo test --workspace --release`
  (246 passed, 0 failed, 1 ignored).
- `/usr/bin/time` is not installed; the shell `time` builtin and `/proc`
  (`VmHWM`, `/proc/self/stat`) supplied wall/CPU/RSS. This is recorded rather
  than hidden.
- The main checkout was not modified: the work is in
  `$HOME/Projects/Recur64-nearmate` on `experiment/nearmate-feasibility`, and
  generated artifacts are under the gitignored `runs/` directory. Nothing was
  pushed.

## DETECTED vs TESTED

| item | status |
|---|---|
| Rust 1.97.1 build/test | **TESTED** |
| CPU generator + exact verifier (64 positions) | **TESTED** |
| Independent Python canonical/split audit | **TESTED** |
| Independent Python mate audit (all 64) | **TESTED** |
| Micro CPU baseline (candidate + frozen control) | **TESTED** (instrumentation only) |
| CUDA runtime/driver detected | **DETECTED** |
| Actual CUDA graph (`cuda-smoke`) | **TESTED — PASS** |
| Short CUDA latency/telemetry probe | **TESTED** (smoke-scale) |
| F10 reference v2 / snapshot-005 checkpoint | **NOT AVAILABLE** in the available `runs/` artifacts |
| F10 64-sim conversion comparison | **NOT RUN** |
| Training on the near-mate set | **NOT RUN** (not authorized by this experiment) |

## Comparison with the existing Windows / D51 evidence

The workloads are **not comparable**:

- D51 used the F10 model (9,805,672 parameters under head v2) at 64
  simulations/move on a Windows RTX 2000 Ada (16 GiB, compute 8.9) with the
  main-workstation schedule. This experiment used a Micro smoke checkpoint
  (1,351,840 parameters) at 16 simulations/move on CPU; the separate CUDA
  smoke used the Micro graph on a 4 GiB RTX 2050.
- D51's target probes measured conversion from random won-material starts
  (1-2 of 64 for KQ/KR) and its stage 2 pilot was a 6-cycle training run.
  This experiment does not train, and its baseline is an instrumentation check
  on 16 positions.
- The **data-quality** result is platform-independent: the positions are
  standard chess, verified by exact search, and independently re-audited. That
  result can be compared in kind with D51's "too few useful positions" finding:
  here 32 per family were produced in about 1.1 s of family generation, with a
  recorded depth distribution. It does not show that training on them creates
  a conversion signal.
- The 5/16 vs 5/16 baseline tie must not be presented as a model comparison;
  the sample is tiny, the checkpoints are Micro smoke models, and the settings
  differ from D51.

## Limitations

- The edge-biased proposal is not uniform; acceptance rates are proposal
  properties. The uniform probe is a 200-attempt estimate, not a precise rate.
- Only K+Q vs K and K+R vs K, only the strong side to move, and only bounds up
  to 7 plies. No pawns, minors, other material, or weak-side-to-move samples.
- The verifier uses Recur64's cozy-chess move generation, already validated by
  Phase 1 perft and the optional independent oracle. The Python audit is an
  independent re-implementation, but both assume the same standard rules and
  the same "no tablebase" setting.
- The baseline is a 4-update Micro smoke checkpoint versus an untrained Micro
  control. No F10 checkpoint was available, so no Phase 4 comparison is made.
- The GPU probe is tiny and JIT-dominated; the utilization numbers are not a
  throughput benchmark.
- The host is a different machine class from the Windows Phase 4 workstation;
  timings and GPU numbers are not comparable.

## Verdict

**Data-quality feasibility: GO for this experiment.** Both families reached
32/32 exactly verified positions within the attempt/time budget, with a usable
depth spread (1/3/5/7 plies) and symmetry-safe deterministic 24/8 splits.
Independent audits re-checked every mate bound and every canonical key. The
training/conversion question is **not tested**; the Micro baseline is
instrumentation only and cannot support a strength claim.

## Next recommended experiment

1. **Bounded reverse-curriculum pilot.** Use the 48 train positions (or a
   larger generated set) as a meaningful share of self-play starts, with
   argmax from ply 0, and compare against a matched control. Pre-register the
   P1/P2/P3 conversion criteria before the run. This needs owner approval; it
   is a new identity and a training run, not part of this data-quality result.
2. **Depth-growing curriculum.** If the pilot converts the shallow positions,
   generate the next distance band with the same exact verifier and grow the
   distance as conversion succeeds, rather than starting with uniformly random
   won-material positions.
3. **F10 baseline when available.** If a frozen F10 reference v2 or
   snapshot-005 checkpoint becomes available on this machine, rerun the
   baseline at matched 64 simulations and the same generated positions. Do not
   compare Micro 16-sim numbers to D51.
4. **Optional independent mate oracle.** Add a dev-only differential test of
   the forced-mate search against `shakmaty` or another independent oracle, and
   increase the uniform-probe sample if a tighter prevalence estimate is
   needed.

## Reproduction

- Source/config: commit `8dbc572` for the generation; the depth-stratified
  baseline selection is `06a9f3d`.
- Exact commands: `commands.txt`.
- Machine-readable evidence: `config.toml`, `identity.json`, `positions.jsonl`,
  `summary.json`, `generated-report.md`.
- Independent audits: `audit-canonical.json`, `audit-mate.json`,
  `audit_canonical.py`, `audit_mate.py`.
- Baseline: `baseline-candidate.json`, `baseline-reference.json` (absolute home
  paths sanitized to `$HOME`), plus the freeze/run logs.
- CUDA: `cuda-smoke.txt`, `cuda-bench.txt`, `cuda-summary.json`, the two
  telemetry CSVs, and `cuda-bench/bench.json` / `bench.md`.
- Console and freeze/baseline logs: `console.txt`, `freeze-reference.txt`,
  `baseline-candidate.txt`, `baseline-reference.txt`.

The full run is deterministic for the fixed seed and config; the recorded run
stopped by target, not by attempt or time limit.
