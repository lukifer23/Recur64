# Recur64

A Rust-first chess-learning research laboratory. The eventual question: at
matched end-to-end compute, does a small **recurrent** square-token transformer
that spends compute on internal refinement beat spending the same compute on
external search?

**Status (Phase 4, in progress).** The full learning loop exists and runs
on the RTX 2000 Ada workstation: PUCT self-play → batched GPU inference →
replay → audit → train → checkpoint → searched and raw arenas → report.
Phase 4 is producing the first trustworthy mainline F10 evidence on it. See
`docs/STATUS.md` for the gate record and `docs/PHASE4_RESULTS.md` for measured
Phase 4 results.

| phase | scope | gate |
|---|---|---|
| 0 | systems probe: model-shaped graph trains on this machine (CPU + CUDA FP32) | GO |
| 1 | chess contracts: observation V1, action V1, rules profile, perft, oracle | GO |
| 2 | first vertical slice (Micro model) | GO |
| 3 | F10 + PUCT control baseline, bounded pilots | CONDITIONAL GO (historical; predates the Phase 4 fixes) |
| 4 | mainline harness convergence + GPU requalification | P4.2–P4.5 done; smoke v2 GO (learning mechanism); P4.6 stopped on draw drift; root cause found; D51 curriculum NO-GO; next fix pending owner decision |

Phase 4 so far:

- The main-workstation hardware schedule is **measured**.
- A root-cause audit replaced the model's readout head (**head v2**,
  `docs/DECISIONS.md` D40) and added standard self-play exploration: root
  Dirichlet noise and argmax after ply 30 (D41). Together they turned
  repetition-dominated self-play into mostly decisive games.
- The F10 search budget is requalified at **64 simulations/move**.
- A GPU memory defect in the inference-owner lifecycle was found and fixed
  (D44).
- **First corrected F10 smoke: CONDITIONAL.** The loop was interpretable,
  but the arena was repetition-dominated and never promoted a candidate.
- **Post-smoke fixes:**
  - arena exploration (D45)
  - multi-leaf PUCT with virtual loss, +83% throughput (D47)
  - a continuous trainer (D48)
  - an evaluation deadline, crash-safe replay archival, and at most two
    resident models (D38 / D37 / D46)
- **F10 smoke v2: GO for the learning mechanism.**
  - Training compounds across cycles and candidates are promoted.
  - Once the promoted value head guides self-play, search moves the policy
    target on 37% of positions (11% before).
  - Playing strength over the untrained reference is not yet demonstrated.
- **P4.6 qualification, stopped after 6 cycles:**
  - 3 promotions; 0.578 and then 0.594 against the frozen reference.
  - Self-play drifted into draws.
- **Root cause (MEASURED): there is no conversion signal at this scale.**
  - Most draws are won endgames that were never converted.
  - The value head learns "big lead = draw".
  - Neither the trained nor the untrained network can convert K+Q or K+R
    vs K: 1-2 of 64.
  - Deeper search (128 sims) and an MCTS-solver (D50, not adopted) do not
    help.
- **Endgame curriculum (D51): NO-GO** in its stage 2 pilot.
  - Too few curriculum positions, and most of them drawn.
  - The trained network converted endgames *worse* than the untrained one.
  - Next steps (a reverse curriculum from near-mate positions,
    endgame-appropriate exploration, an LR A/B) await an owner decision.
- **Near-mate feasibility (2026-11-29):** a separate data-quality experiment
  (`nearmate_feasibility_v1`) produced 64 exactly verified KQ/KR vs K
  forced-mate positions (32 per family, ≤7 plies) with symmetry-safe splits;
  no training and no strength claim. See
  `docs/evidence/phase4/nearmate/REPORT.md`.
- **Near-mate pilot (2026-11-29):** in a pre-registered 2x16-game Micro pilot,
  the 48 verified starts produced 11/32 decisive games (all stronger-side
  checkmates) versus 0/32 for the D51-style random KQ/KR control. The
  pre-registered screen is GO for a larger pilot. This is data-quality
  evidence: no promotion occurred, the arena was uninformative, and the
  control differs in side-to-move distribution. See
  `docs/evidence/phase4/nearmate/pilot/REPORT.md`.
- **Larger matched pilot (2026-11-29):** with a strong-side-to-move random
  control and a fixed 1,024-example/cycle budget, the 48 verified starts
  produced 31/96 decisive games versus 0/96. The data-quality screen passes,
  but the held-out evaluation (2/16 treatment, 3/16 control, 2/16 reference)
  shows no evidence of improved conversion. See
  `docs/evidence/phase4/nearmate/pilot2/REPORT.md`.
- **Staged closed-loop pilot (2026-11-29):** with 8 cycles × 64 games, staged
  starts and candidate-generated self-play, the data-quality screen passed
  (159/512 vs 0/512 decisive) but held-out conversion failed: reference
  **29/128**, treatment final **13/128**, control final **14/128**. The
  closed loop drifted into draws as stages hardened; do not scale this design.
  See `docs/evidence/phase4/nearmate/pilot3/REPORT.md`.
- **Reference-gated diverse pilot (2026-11-29):** with the frozen reference
  generating all self-play and validation-selected candidates, the best cycle
  delivered **30/128** vs reference **29/128** and pilot-3 control **14/128**.
  This preserves conversion but does not reach the +10-point GO threshold; the
  Micro model has reached its ceiling. See
  `docs/evidence/phase4/nearmate/pilot4/REPORT.md`.
- **F10/CUDA replication (2026-11-30):** the F10 graph ran cleanly on the
  RTX 2050 (1.15 GiB, 90–100% GPU) but training was **NO-GO**: selected
  candidate **21/128** vs F10 reference **32/128**. Capacity is not the
  bottleneck; the training recipe/validation gate is. See
  `docs/evidence/phase4/nearmate/pilot5/REPORT.md`.
- **F10 LR/dose sweep (2026-11-30):** the only safe arm (3e-5, 8 updates/cycle,
  3 cycles) tied the F10 reference on the final test (31/128 vs 32/128) and
  failed to scale (low-dose 8×64 validation 11/120 vs reference 20/120).
  **The near-mate training line is closed.** The verified data is retained; a
  future revisit needs a different objective/data pipeline. See
  `docs/evidence/phase4/nearmate/pilot6/REPORT.md`.
- **Value-head diagnostics (partial):**
  - The value head is *calibrated* to its data and learns and unlearns
    within about 50 updates.
  - The real bottleneck is that self-play almost never converts a lead, so
    the next fixes target the data: a reverse curriculum of mostly won
    positions, and conversion technique.
  - See `docs/STATUS.md`, "CURRENT STATE AND NEXT STEPS". Work is paused
    pending an owner decision.
- **Arena fix (D54, from the HP branch):** players now search their own
  trees. Earlier arenas mixed both networks.
- **Throughput pass (D53):** 1.38x self-play throughput and 1.20x training,
  all bit-exact or execution-only:
  - two inference owner threads
  - a 48 / 96 schedule
  - flattened linear layers
- **Also not adopted:** Burn fusion, autotune and TF32, all measured and
  documented.

This is a research laboratory, **not** a chess engine. It has no UCI engine
loop and makes no strength claims.

## Requirements

- Rust toolchain 1.97.1 (see `rust-toolchain.toml`).
- Windows x86_64 with the configured linker (this machine uses `rust-lld` + a
  bundled MSVC/SDK library set; see `docs/HARDWARE.md`).
- No CUDA runtime is required for the CPU path. The GPU path uses a user-space
  CUDA 12.9.1 runtime under `%LOCALAPPDATA%\Recur64\cuda\12.9.1` (see
  `docs/DECISIONS.md` D3); no admin rights or system changes are needed.

## Build and test

```sh
cargo build --release
cargo test
cargo fmt --all --check
cargo clippy --workspace --all-targets
```

## Commands

```sh
# Read-only environment report (DETECTED vs TESTED).
cargo run --release -- doctor

# Exact parameter counts and executed-block accounting.
cargo run --release -- model-info --config configs/micro.toml
cargo run --release -- model-info --config configs/f10.toml
cargo run --release -- model-info --config configs/r10-probe.toml

# Bounded benchmark matrix; writes runs/<name>/bench.json and bench.md.
cargo run --release -- bench --config configs/micro.toml --output runs/micro-cpu \
    --inference-batches 1,16,64,128 --recurrences 1,2,4 \
    --train-batches 32 --iters 5 --warmup 2 --train-steps 3
```

Use `--release` for any throughput measurement.

### Chess contracts (Phase 1, CPU-only)

```sh
# Count legal move tree nodes (validates move generation/conversion).
cargo run --release -p recur64-cli -- perft \
    --fen "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1" --depth 5

# Print termination/rules/legal-candidate facts for a position.
cargo run --release -p recur64-cli -- validate-position \
    --fen "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"

# Encode a position as Observation V1 and list canonical legal actions.
cargo run --release -p recur64-cli -- encode \
    --fen "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1" --actions

# Phase 1 CPU baselines (movegen/apply/encode/perft throughput).
cargo run --release -p recur64-cli -- bench-core --output runs/bench-core
```

Optional independent differential oracle (GPL-3.0, dev/test only, off by default):

```sh
cargo test -p recur64-core --features oracle
```

### Phase 2 vertical slice (CPU)

```sh
# Bounded collect -> audit -> train -> evaluate -> report.
cargo run --release -p recur64-cli -- run --config configs/smoke.toml \
    --run-dir runs/smoke-1 --force

# Individual stages.
cargo run --release -p recur64-cli -- selfplay --config configs/smoke.toml --output runs/sp
cargo run --release -p recur64-cli -- replay-audit --input runs/sp
cargo run --release -p recur64-cli -- report --run-dir runs/smoke-1
```

The GPU variant is `configs/smoke-cuda.toml` (add `--features cuda` and the CUDA
environment below).

### Phase 3 F10 baseline (CUDA)

```sh
# Stage A: warmup + batching/active-game sweep.
cargo run --release -p recur64-cli --features cuda -- bench-runtime \
    --config configs/f10-sweep.toml --output runs/sweep --grid small --games-per-cell 128

# Generate the frozen evaluation opening suite.
cargo run --release -p recur64-cli -- gen-openings --output configs/openings-v1.toml

# Raw-policy evaluation (no search) of a checkpoint.
cargo run --release -p recur64-cli --features cuda -- eval-policy \
    --config configs/f10-stage-c.toml --checkpoint runs/<run>/checkpoints/candidate --output runs/<run>/eval

# Bounded multi-cycle pilot (collect -> train -> evaluate).
cargo run --release -p recur64-cli --features cuda -- pilot \
    --config configs/f10-stage-c.toml --run-dir runs/f10-stage-c-1 --force
```

See `docs/F10_BASELINE.md` for measured results and the long-run decision.

### Phase 4 (CUDA, main workstation)

```sh
# Freeze one seeded, untrained reference that every Phase 4 step reuses.
recur64 freeze-reference --config configs/phase4/f10-reference.toml \
    --output runs/phase4-f10-reference-v2

# Scheduling sweep (games per cell must realize each requested concurrency).
recur64 bench-runtime --config configs/phase4/f10-reference.toml \
    --checkpoint runs/phase4-f10-reference-v2 --grid workstation --games-per-cell 32
recur64 bench-runtime --config configs/phase4/f10-reference.toml \
    --checkpoint runs/phase4-f10-reference-v2 --active 32 --max-batch 32 \
    --timeout-us 500 --simulations 64 --games-per-cell 64 \
    --output runs/sweep-s64 --replay-output runs/sweep-s64/replay

# Learner throughput per physical x accumulation layout (effective batch fixed).
recur64 bench-train --config configs/phase4/f10-reference.toml \
    --checkpoint runs/phase4-f10-reference-v2 --replay runs/sweep-s64/replay \
    --layouts 64x4 --output runs/train-64x4

# Prior vs search-target divergence of a replay (generating network only).
recur64 search-gain --config configs/phase4/f10-reference.toml \
    --checkpoint runs/phase4-f10-reference-v2 --replay runs/sweep-s64/replay \
    --output runs/sweep-s64

# GPU inference-owner lifecycle probe (measured 32-way schedule).
recur64 bench-lifecycle --config configs/phase4/f10-reference.toml \
    --checkpoint runs/phase4-f10-reference-v2 --reps 8 --output runs/lifecycle \
    --arena-games 32 --concurrency 32 --max-batch 32 --timeout-us 500

# Corrected two-cycle F10 learning smoke (frozen, pre-registered config).
recur64 pilot --config configs/phase4/f10-smoke.toml --run-dir runs/phase4-f10-smoke
```

`recur64` is `target/release/recur64` built with `--features cuda` and run
with the CUDA environment below. The measured schedule is in
`configs/hardware/workstation-main.toml`.

### GPU (CUDA)

```powershell
$env:CUDA_PATH = "$env:LOCALAPPDATA\Recur64\cuda\12.9.1"
$env:PATH = "$env:CUDA_PATH\bin;$env:PATH"

# Proof that the real graph runs on the GPU (forward R=1/2/4, backward,
# AdamW update, checkpoint restore).
cargo run --release -p recur64-cli --features cuda -- cuda-smoke --config configs/r10-probe.toml

# Synchronized GPU benchmark.
cargo run --release -p recur64-cli --features cuda -- bench `
    --config configs/r10-probe.toml --device cuda --output runs/r10-cuda `
    --inference-batches 1,16,64,128 --recurrences 1,2,4 `
    --train-batches 32,64,128 --iters 20 --warmup 5 --train-steps 3
```

## Layout

```
crates/recur64-core    chess contracts: squares, actions, GameState, rules,
                       observation V1, UCI, perft (CPU-only, no Burn)
crates/recur64-search  PUCT (+ optional root noise), Evaluator trait, chess
                       adapter, game play, deterministic RNG (no Burn)
crates/recur64-model   square-token transformer, readout head v2, losses,
                       recurrence, optimizer, checkpoint, precision gate
crates/recur64-runtime inference owner/batcher, replay, learner, coordinator,
                       pilot, sweep, GPU telemetry, search gain
crates/recur64-eval    paired-color arenas, opening suites
crates/recur64-cli     `recur64` binary: doctor | model-info | bench | cuda-smoke
                       | perft | validate-position | encode | bench-core
                       | selfplay | replay-audit | train | arena | run | report
                       | bench-runtime | bench-train | bench-lifecycle
                       | search-gain | gen-openings | eval-policy | pilot
                       | freeze-reference | near-mate | near-mate-control
                       | near-mate-baseline
configs/               historical Phase 0–3 configs; configs/phase4/ (current
                       mainline contracts); configs/hardware/ (measured
                       machine scheduling profiles)
docs/                  STATUS, PHASE4_RESULTS, PHASE4_CONVERGENCE, DECISIONS
                       (ADRs), HARDWARE, ARCHITECTURE, BENCHMARKS,
                       REPRESENTATIONS, RULES_PROFILE, SEARCH, REPLAY, RUNS,
                       F10_BASELINE, evidence/phase4/, plus the preserved specs
```

## What is and is not established

Established, with evidence in `docs/STATUS.md` and
`docs/PHASE4_RESULTS.md`:

- The model graph trains, checkpoints and resumes in Rust on CPU and CUDA
  FP32.
- Recurrent shared weights receive gradients, and F10 and R10 are matched in
  unique parameters (9,805,672 under head v2).
- Chess contracts are exact (perft, independent oracle).
- The self-play → learning loop closes truthfully: audited replay, provenance,
  identity hashes, and refusal of mismatched checkpoints.
- The main-workstation schedule is measured.
- A fresh network now starts from a near-uniform policy and a neutral value.

**Not** established:

- any chess strength
- that F10 gains playing strength at this scale. Smoke v2 shows the
  learning mechanism working (value learning, promotions, value-guided
  search), but 0.500 against the untrained reference.
- that recurrence helps (the R10 R1/R2/R4 experiments have not started)
