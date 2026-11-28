# Recur64 — Status

**Read this first (2026-11-27).** This file is a stacked log. Early sections
still say Phase 0 is the next gate, and the X15 section says CUDA was not run
and then later says it was. Those sections are historical. The checkout is
`experiment/hp-r15-h3-integration`. The defect log, including the X2 mate-count
label leak, is `docs/AUDIT_2026-11-27.md`. Do not treat a superseded paragraph
in this file as the current result.

# Recur64 — Status (historical log)

## COMPLETED

- Canonical repo identity: project renamed to **Recur64**; specs preserved as
  `docs/RECUR64_RESEARCH_AND_BUILD_PLAN.md` and `docs/RECUR64_PHASE0_KICKOFF.md`
  (labels changed, technical requirements unchanged).
- Minimal two-crate workspace (`recur64-model`, `recur64-cli`), pinned Rust
  toolchain, committed `Cargo.lock`.
- Native Windows build/link proof (Burn 0.21.0 + Flex via `rust-lld`/xwin-splat).
- `recur64 doctor` (read-only, DETECTED vs TESTED).
- `recur64 model-info` (exact parameter counts + executed-block accounting).
- Model-shaped probe graph: bidirectional square-token transformer, pre-RMSNorm,
  MHA with relative-displacement bias, GeLU FFN, residuals.
- Sparse legal-candidate policy with joint masked softmax, promotion deltas,
  terminal bypass.
- Pooled WDL head; policy + WDL cross-entropy.
- Shared recurrent core with R=1/2/4, full backprop, deep-supervision switch.
- AdamW training; bounded overfit proof.
- Training checkpoint (model + optimizer + metadata) with schema versioning.
- `recur64 bench` bounded matrix with JSON/markdown output (CPU and CUDA).
- `recur64 cuda-smoke` GPU proof (feature-gated).
- User-space CUDA 12.9.1 runtime (no admin) and native Windows Burn CUDA build.
- Precision gate (FP32 accepted; BF16/FP16 fail visibly).
- Documentation: `HARDWARE.md`, `ARCHITECTURE.md`, `BENCHMARKS.md`,
  `DECISIONS.md`, `STATUS.md`, `README.md`, `AGENTS.md`.

## VERIFIED (test evidence)

- 26 tests pass (`cargo test`).
- CPU FP32 forward is exactly repeatable (max abs diff = 0).
- CPU FP32 training is deterministic across identical runs (Δloss = Δweight = 0).
- Fixed synthetic fixture overfits: loss 3.30 → ~2e-7 within 100 steps.
- Legal candidate probabilities normalize to 1; padding is exactly 0.
- Terminal rows bypass the softmax with no NaN.
- Promotion path receives a nonzero gradient.
- R=1 parity: recurrent loop equals the explicit control graph.
- Shared-core gradient is nonzero at R=1 and R=4, changes with recurrence, and
  matches a finite-difference check (relative error < 0.25).
- Batch inference equals single-item inference within 1e-5.
- Parameter count is independent of recurrence; F10 == R10 unique params.
- Checkpoint resume on CPU FP32 is **bit-exact** (Δloss = 0, Δweight = 0).
- Schema-mismatched checkpoints are refused visibly.
- Unsupported precision requests fail visibly.
- Native Windows Burn CUDA builds and links against the user-space CUDA 12.9.1
  runtime.
- `recur64 cuda-smoke` **PASS** on the RTX 2000 Ada: FP32 forward at R=1/2/4
  (8/12/20 blocks) finite, backward + AdamW update moves parameters, GPU
  checkpoint restore is exact (delta 0).
- Synchronized GPU benchmark matrix (R10, batch 1–128, R=1/2/4) produced finite
  results; see `BENCHMARKS.md`.

## FAILED

- None. (A resume divergence was found and fixed; see `DECISIONS.md` D6.)

## NOT RUN

- F10/R10 CPU benchmarks.
- BF16 / FP16 full-graph tests.
- Peak VRAM/host-RAM measurement and checkpoint timing under load.
- WSL2 evaluation (not required: native Windows CUDA works).
- GPU bit-exact determinism (not claimed).

## BLOCKED

- Nothing blocks the Phase 0 gate. BF16 remains intentionally unverified.

## Next gate

Phase 0 is **GO**: CPU FP32 correctness and the native Windows CUDA FP32 graph
are both verified. BF16 is the only outstanding precision item and is deferred
until it can be tested as a complete graph. The next phase (chess contracts) can
proceed.

---

# Phase 1 — Chess contracts

## COMPLETED

- New `recur64-core` crate (CPU-only, Burn-free) pinned to `cozy-chess = 0.3.4`.
- `square`: canonical (side-to-move) transform; `action`: `ActionId` V1 +
  `ActionList`; `uci`: `StandardMove` + cozy/standard/UCI conversion.
- `game`: `GameState` with authoritative history and a single `apply` path.
- `rules`: Rules Profile V1 termination/precedence + conservative insufficient
  material.
- `observation`: Observation V1 `[64,119]` encoder.
- `perft`: traversal through Recur64's own conversion.
- `fixtures`: CPW perft fixtures + tactical edge cases with provenance.
- CLI: `perft`, `validate-position`, `encode`, `bench-core`.
- Model re-exports core action constants (single source of truth).
- Docs: `REPRESENTATIONS.md`, `RULES_PROFILE.md`, ADRs D9–D15.

## VERIFIED (test evidence)

- `cargo test --workspace` passes; Phase 0's 26 tests unchanged.
- cozy-API contract test pins square ordering, castling, EP, repetition.
- Action encode/decode round-trips over the full 20,480 space; physical↔canonical
  involution; castling actions symmetric across colors.
- Legal-candidate invariants (unique, exact count, decode-to-legal, bijection) on
  the CPW positions and edge cases; terminal positions yield empty lists.
- Castling round-trips through cozy/internal/UCI/action for all four cases;
  promotions (N/B/R/Q × color × capture) collision-free.
- Observation schema arithmetic (119/7616), startpos and after-1.e4 fixtures,
  unavailable frames zero-not-empty, history frames use the current perspective.
- Termination precedence, threefold by knight shuffle, 50-move at clock 100,
  truncation-not-draw, insufficient-material recognized/non-recognized sets.
- Perft matches published CPW counts at CI depths.
- Seeded random games are self-consistent and reproducible.
- **Independent oracle:** with `--features oracle`, legal move sets and
  mate/stalemate match `shakmaty` over 200 random games.
- Model boundary: real positions feed the Phase 0 model (policy normalizes, WDL
  finite); terminal positions bypass the policy path.
- fmt and clippy clean for default and `oracle` feature sets.

## FAILED

- None.

## NOT RUN

- Deeper perft depths beyond CI (available as `#[ignore]` / CLI).
- BF16/FP16 (still gated, Phase 0).

## BLOCKED

- Nothing blocks the Phase 1 gate.

## Next gate

Phase 1 is **GO**: observation and action V1 are documented and tested, legal
moves map one-to-one to actions, castling/promotions/canonicalization are proven,
history/repetition/termination are correct, CPW perft and the independent oracle
agree, and real chess data feeds the existing model. Phase 2 (Micro vertical
slice: inference + PUCT + self-play + replay + learner) may proceed.

---

# Phase 2 — First complete vertical slice

## COMPLETED

- New crates `recur64-search`, `recur64-runtime`, `recur64-eval` (acyclic graph).
- PUCT with perspective-safe backup, deterministic tie-breaks, exact budget.
- Single-owner batched inference with metrics and always-respond shutdown.
- Independent self-play games; Rules Profile V1 terminations; truncation ≠ draw.
- Replay V1: versioned/checksummed/atomic shards, reader, audit.
- Learner: real positions, policy + WDL CE, truncated games excluded.
- Checkpoint schema v2 with contract versions and `model_id` content hash.
- Paired-color systems arena.
- Bounded `recur64 run` coordinator with run directory and Ctrl+C recovery.
- CLI: `selfplay`, `replay-audit`, `train`, `arena`, `run`, `report`.
- Docs: `SEARCH.md`, `REPLAY.md`, `RUNS.md`, ADRs D16–D22.

## VERIFIED (test evidence)

- `cargo test --workspace` passes; Phase 0/1 tests unchanged.
- PUCT synthetic suite (one move, unequal priors, sign inversion, terminal
  win/loss/draw, zero-visit, ties, budget, no NaN) and real-chess suite
  (mate-in-1, forced move, stalemate, neutral perspective).
- Inference: concurrent requests all answered; batching coalesces; errors
  propagate; shutdown fails further requests visibly; metrics recorded.
- Self-play games are legal, replayable move-for-move, and reproducible by seed.
- Replay round-trip; CRC detects corruption; partial `.tmp` ignored; audit
  rejects truncated-with-outcome, illegal selected action, bad target sum.
- Learner reconstructs correct WDL perspective (Fool's mate) and moves parameters.
- Checkpoint v2 round-trip, `model_id` content hash, contract mismatch refused.
- Arena runs paired colors, reproducible from seed.
- **End-to-end:** CPU and CUDA `recur64 run` complete COLLECT → AUDIT → TRAIN →
  EVALUATE → REPORT. CPU smoke: 8 games, 346 examples, audit clean, loss
  4.01 → 1.42, arena ran. CUDA smoke: 17,227 requests, 0 errors, batching mean
  5.5, training + arena ran.
- Interruption: pre-cancelled run is `interrupted` with a recoverable reference
  checkpoint and no candidate; cancel during collect never corrupts replay.

## FAILED

- None.

## NOT RUN

- BF16/FP16 (still gated).
- Gumbel, recurrent R10 comparisons, diffusion (deferred).
- Long training / strength evaluation (not a Phase 2 goal).

## BLOCKED

- Nothing blocks the Phase 2 gate.

## Next gate

Phase 2 is **GO**: the whole learning system closes the loop truthfully and
reproducibly on real legal chess with real neural outputs. Strength was never the
goal; Micro remains weak by design. Phase 3 (F10 baseline and longer pilots) may
proceed only after review of these artifacts.

---

# Phase 3 — F10 + PUCT control baseline

## COMPLETED

- `RunConfig` Phase 3 fields (cycles, budgets, reuse, warmup/planned, accumulation,
  snapshot policy, opening suite, config hash) and `lineage.jsonl` provenance.
- `bench-runtime`: CUDA warmup + batching/active-game sweep (cold/warm separated).
- Fixed a real concurrency bug: `active_games` now means concurrent games, so
  batches coalesce (mean 20–34; was 1.0).
- Streaming replay sampler + capacity archiving (bounded memory).
- Learner hardening: policy/WDL loss split, grad norm, warmup+cosine schedule,
  gradient accumulation, per-update metrics, health guards.
- F10 checkpoint/resume proof (bit-exact on CPU; schedule + optimizer preserved).
- Raw-policy evaluator; frozen opening suite; arena openings + 95% CI.
- `recur64 pilot`: bounded multi-cycle controller with a conservative snapshot
  policy.
- CLI: `bench-runtime | gen-openings | eval-policy | pilot`.
- Docs: `F10_BASELINE.md`; configs `f10-baseline`, `f10-pilot`, `f10-stage-c`,
  `f10-smoke`, `f10-sweep`, `openings-v1`.

## VERIFIED

- `cargo test --workspace` passes (~180 tests); fmt/clippy clean.
- F10 standard-start self-play runs legally (zero illegal actions); audit passes.
- Batcher coalesces; warmup recorded separately.
- Streaming sampler excludes truncated games; capacity archives oldest shards.
- Learner schedule/accumulation/metrics unit tests pass.
- F10 resume is bit-exact (Δloss = Δweight = 0).
- Bounded pilot completes multiple cycles and writes a report + lineage.

## FAILED / WEAK (honest)

- **Learning health is poor at this scale:** loss unstable within cycles
  (often rising), grad norms high (44–88), replay reuse far below target
  (0.07–0.13 vs 2.0), and raw policy vs random below 0.5.
- **Searched self-play is repetition-dominated** (arena near-all threefold/
  fifty-move draws), so the searched arena is uninformative for untrained models.

## NOT RUN

- The full ~2h Stage C pilot and the ~24h baseline (blocked on the fixes below).
- BF16/FP16 (gated).

## BLOCKED

- Long baseline is **CONDITIONAL GO**: fix reuse/update scaling, training
  stability, and repetition-dominated search, then re-run a bounded pilot.

## Next gate

Phase 3 pilot is **CONDITIONAL GO**. See `docs/F10_BASELINE.md` for the decision
package. No ~24h run without explicit owner approval.

---

# Phase 4 — Mainline harness convergence (in progress)

The generic harness improvements proven on the experimental branch
`experiment/hp-r15` were brought onto main without importing HP scientific
assumptions (P4.0/P4.1; `docs/PHASE4_CONVERGENCE.md`). The GPU phase (P4.2+)
is recorded in **`docs/PHASE4_RESULTS.md`**.

## COMPLETED

- P4.0/P4.1: collection semantics, seed policy, gradient reduction, optimizer
  continuation, conservative-v2 promotion, frozen references, identity/hashes,
  provenance, NVRTC and precision gates (see `PHASE4_CONVERGENCE.md`).
- CUDA runtime proven on the RTX 2000 Ada (cuda-smoke PASS; the NVRTC guard
  accepts `nvrtc64_120_0.dll`).
- Sweep methodology: requested vs effective concurrency, refusal of
  unrealizable cells, and a multi-wave comparison. Shared GPU telemetry.
  `bench-train`, `bench-lifecycle` and `search-gain` probes.
- **P4.3 hardware schedule MEASURED** (`configs/hardware/workstation-main.toml`):
  - self-play: 32 concurrent, cap 32, 500 µs, cpu_workers 32
  - learner: 64 × 4 (effective 256)
- **Root-cause fixes (D40–D43):**
  - head v2: final pre-head RMSNorm, 1/√d policy logits, zero-init WDL
  - checkpoints carry `head_version` and every load path checks contracts
  - root Dirichlet noise and argmax after ply 30 in self-play (arenas
    noise-free)
  - `argmax_after_ply`, previously a dead identity field, is implemented
  - inference-only commands run on the inner backend
- Frozen F10 reference **v2** `d22c78bd…` (head v2) and its T0.

## VERIFIED

- fmt/clippy clean; `cargo test --workspace --release` 196 passed, 0 failed,
  1 ignored, at the smoke binary (`7a8b492`).
- Every load path refuses a checkpoint with a model-config or head-version
  mismatch.
- A fresh R10 at R1/R2/R4 also starts at 1.000 × uniform with value 0.000.
- A fresh F10 prior is 0.999 × uniform entropy with value 0.000 (was 0.502 /
  0.245) — `tests/t0_prior.rs`.
- F10 == R10 == 9,805,672 unique parameters under head v2.
- Changing only the schedule left data aggregates identical in every P4.3
  cell.
- Head v1 checkpoints are refused under head v2.

## FAILED / FOUND

- `eval-policy` on the autodiff backend filled 16 GB of VRAM (fixed, D43).
- Head v1 made self-play distill an arbitrary initial prior. Search gain fell
  with budget, and games were repetition-dominated (fixed, D40/D41). The v1
  reference and the v1 P4.4 curve are superseded evidence.
- The T0 search-gain gate was a design error. It is now a learning-progress
  metric (D42).

## PHASE 4 GPU RESULTS (details in docs/PHASE4_RESULTS.md)

- P4.4 search budget: **64 simulations/move**, frozen by the pre-registered
  rule on reference v2 (curve 8-256; 128 failed both override conditions).
- P4.4L lifecycle: **GO after fix D44.**
  - Inference-owner VRAM grew 453 MiB to 10.5 GB over 32 lifecycles, because
    CubeCL's per-thread stream pools were orphaned.
  - After the fix it plateaus at about 1 GB.
- Science parity was proven for the addendum code (identical data
  aggregates and scientific hash).
- **P4.5 F10 smoke: CONDITIONAL.**
  - Every system, data and training gate passed: 0 inference errors across
    756k requests, audit clean, reuse 2.00/2.01, cap never bound, VRAM
    stable, 44.4 min wall.
  - The WDL head learns (loss 1.10 to 0.83). The policy target is still
    near-uniform.
  - The searched arena is 75% threefold, leaving 3-5 decisive games of 32.
    Both cycles held, so learning does not compound.

## POST-SMOKE (2026-09-25; details in docs/PHASE4_RESULTS.md)

- **D45 arena exploration (adopted by the pre-registered rule):** sample 30
  plies, then root noise 0.25. On the same model pair, decisive games rose
  from 3 to 24 of 32 and threefold fell from 24 to 0.
- **D47 multi-leaf PUCT with virtual loss (adopted at K=2):** +83% trainable
  pos/s with unchanged data health.
- **D48 continuous trainer (adopted):** held candidates keep training.
- **D38 evaluation deadline, D37 crash-safe archival, D46 at most two
  resident models:** implemented and tested.
- **F10 smoke v2: GO for the learning mechanism.**
  - Training compounds: WDL loss 1.10 to 0.63 over 3 cycles.
  - Two promotions.
  - Once a promoted value head generates self-play, search movement over the
    prior rises from 11% to 37% (KL 0.02 to 0.40).
  - Strength over T0 is not yet shown (0.500 vs the frozen reference).
  - Watch item: self-play draw share 0.25 to 0.73 in cycle 3.
- Gate: fmt/clippy clean; 207 tests passed, 0 failed, 1 ignored.

## NEXT (owner decision)

- P4.6 bounded qualification, with the self-play draw share as an explicit
  monitored health metric.
- Remaining owner-approved item: cross-cycle tail waste.
- The 48-way concurrency lead is unconfirmed; K=2 now gives 64 leaves in
  flight.

## NOT RUN

- P4.6 bounded qualification and the P4.7 R10 entry decision.
- No 24h run is authorized.

## HP H3 — mainline transfer + F15-v2 requalification (2026-09-26)

Branch `experiment/hp-r15-h3-integration` (mainline unchanged). This is **HP
experiment** work, not a mainline gate, so mainline status above is unaffected.

- Merged mainline `03e62f7` into HP `3430e6ca` (`a926fa4`); 17 generic conflicts
  resolved to mainline; HP-only assets preserved; full fmt/clippy/test/CUDA gate
  green.
- **Head v2:** F15 = R15 = 15,154,632 unique params; head-v1 checkpoints refused.
- **Lifecycle GO:** D44 holds on the RTX 2050 — 496 MB plateau vs the historical
  3,909 MiB; 0 inference errors; ≤2 resident models (D46).
- **Frozen HP measure:** K = 2, concurrency 8, training 32x4, **search budget
  32**, arena V2.
- **Repetition attractor resolved:** self-play draws 22–28% vs the historical
  89.2%.
- **H3.5B red team (MEASURED):**
  - **D50 corrected.** ParamIds, not weights, make `model_id` differ.
    Weights reproduce per backend, and `d89b408f…` is semantically identical
    to fresh CUDA freezes.
  - **Paired arena adopted** under the pre-registered gate: self-vs-self
    0.500, 16/16 pairs replayed, decisive 0.875.
  - **H3.5 arenas actually ran at K = 1.** The key sat below `[model]`
    (hash-verified), but the result is identical at K = 2 at T0.
  - **Smoke config fixed:** schedule 370/37, per-cycle cap 256, D49 restored,
    and a schedule guard added.
  - **Provenance:** CLI `git_revision` is no longer null.
  - **Disclosure:** an abandoned 1-cycle smoke attempt exists at
    `runs/hp-h3-smoke-v2` (pre-H3.2 build). It is not evidence.
- **H3.6 corrected F15-v2 smoke: CONDITIONAL** (MEASURED, 3 cycles, 65 min;
  `docs/HP_H3_RESULTS.md`).
  - **GO:** audit, 0 inference errors, 1,516 MB VRAM plateau, continuous
    trainer (steps 0 → 223 of 370, 0 zero-LR), reuse 2.00, exact lineage.
  - **Learning:** value head learning; draws 0.22 → 0.09; the cycle-2
    candidate vs the frozen reference scored 0.733 [0.621, 0.846]. The raw
    policy has not improved yet.
  - **CONDITIONAL:** arena truncation of 0.125–0.156 comes from
    won-but-unconverted positions excluded from the score. Cycle 0's
    promotion is not robust to it.
- **R15 entry: CONDITIONAL GO for planning.** Prerequisites are
  truncation-aware arena scoring, an ADR on truncated self-play games, R15
  references, and an R2/R4 hardware requalification. No R15 training.
- **Core review + R15 P0 (2026-09-27; `docs/HP_R15_RESULTS.md`):**
  - **D54:** arena players now search their own trees. Earlier arenas mixed
    both networks.
  - **D53:** truncation-aware scoring (material adjudication, promotion-v3).
  - **P0.3/P0.4:** the R15 reference is reproducible, and R1/R2/R4 pass the
    RTX 2050 hardware checks.
  - **Also fixed:** NaN no longer hides as uniform/zero, and the inference
    metrics race is gone.
- **Perf pass (`docs/PERF_LEDGER.md`), D55 ACCEPTED:** build with
  `--features cuda,fusion,autotune` plus candidate buckets.
  - **Measured:** self-play +30 %, training +11 %, forward +38–63 %.
  - **Arenas:** only +8 %; they are latency-bound.
  - **Lifecycle:** a fusion leak was root-caused (drop order) and fixed; VRAM
    is flat at 483 MB.
- **D56 early adjudication:** implemented, but its shadow gate **failed**
  (58.9 % agreement, 17 flips), so it is **not adopted**. At this strength a
  material lead does not predict a win. Endgame technique is the core
  weakness.
- **R15 P1 (per-arm 3-cycle smokes): all three arms CONDITIONAL.**
  - The mechanism is GO; every flag is a truncation flag (the conversion
    weakness).
  - **Key finding:** R4's value head does not learn at the shared LR (WDL
    loss rises to 1.097, gradient spikes 2×), while R1 and R2 learn. One
    seed; no strength claim.
  - **P1b LR probe:** the stall is LR-driven. At LR 1.5e-4 R4's value loss
    falls (1.057 → 0.999), while at 3e-4 it rises (1.036 → 1.101).
  - P2 (4 arms including R4 @ 1.5e-4, 2 seeds × 8 cycles, ~20 h GPU) is
    proposed and awaits owner approval.
- Historical head-v1 HP evidence preserved and labelled HISTORICAL in
  `docs/HP_H1_RESULTS.md`; measured H3 detail in `docs/HP_H3_RESULTS.md`,
  pre-registration in `docs/HP_H3_PREREG.md`.

## HP R15 — learning-loop findings (2026-09-28; details in docs/HP_R15_RESULTS.md)

- **P2 was stopped** (7+ h) under the owner's fast-iteration rule. Its V1 fast
  sweep found that recurrence gives no value-learning benefit at 15M params
  (R1 beat R4 in both seeds at a matched LR). LR 7.5e-5 is the best R1 LR.
- **Retracted:** "the policy barely learns."
  - Held-out policy CE cannot measure policy learning: its targets come from
    the untrained reference's search.
  - WDL conclusions are unaffected.
- **P-1 / P-1r** (128 vs 32 sims for targets): the gain was consistent
  (0.037 vs 0.014–0.019) but inconclusive under the rule. Not adopted.
- **Strength chain (MEASURED, 192-game pre-registered checks):**
  - Untrained → M (V1, 400 updates on 288 games): **0.617**, CI
    [0.563, 0.671].
  - M → Train1-final: **0.633**, CI [0.595, 0.671].
- **T-1 (adopted):** `truncated_games = "policy_only_v1"` gives +21.6 %
  policy data at no self-play cost, with held-out WDL +0.0006.
- **Train1** (9 cycles, warm start from M) was stopped by the D49
  `threefold_fifty` health stop (0.625).
  - Open problems: repetition draws (58 % of final-arena games), and held-out
    value worse than uniform (1.24 / 1.40) as the value head specialises to
    its own play.
- **Next:** find the repetition/conversion cause with short (≤ 3 min)
  diagnostics, then one pre-registered strength check per real fix.

## Grid (NOT RUN)

The next HP experiment is pre-registered in `docs/GRID_PREREG.md`. The build
order is `docs/GRID_PLAN.md`. The maze splits are sealed in `data/grid/`.
No grid weight has been trained.

## V666 (STOPPED BY DECISION)

The RTX 2050 protocol is `docs/V666_PREREG.md`. A partial run is measured in
`docs/V666_PARTIAL.md`. The one-pass seed-1 arm finished six cycles. The
recurrent seed-1 arm finished cycle 0 and the driver was stopped. The
192-game gate was not run. Both measured arms tie the frozen reference.

## Historical evidence note

The Phase 3 F10 result above predates the seed and gradient fixes and head v2.
It is not a clean modern baseline, and its checkpoints are head v1. The HP
F15/R15 H1/H2 record lives on `experiment/hp-r15` (head v1); the H3 head-v2
requalification lives on `experiment/hp-r15-h3-integration`. Both are external
HP experiment evidence, not mainline results.

## X15 / "Chimera" � novel-architecture laboratory (2026-09-29)

Branch `experiment/hp-r15-h3-integration`. The owner has designated this branch
the deliberately experimental / novel Recur64 line; mainline stays the
conservative conventional control line. This is **HP experiment** work, not a
mainline gate.

- **X0 selective mainline port (D57):** dev/test profile, CUDA-12.9 pin +
  behavioural device check, multi-owner inference pool (default 1), flattened
  rank-3 linears. MEASURED: the workspace test gate went from *unable to finish
  in 1452 s* to that same test passing in **64.42 s**.
- **X15 architecture (D58):** symbolic prelude + shared recurrent square core +
  explicit latent reasoning bus + deterministic compute coprocessor +
  canonical visual-board CNN, all four independently gated.
  **16,018,606 parameters**, identical at T = 1/2/4/8; trunk geometry still
  R15's. `ProbeModel` is untouched and old checkpoints are refused both ways.
- **Deterministic coprocessor (D59):** `ComputeBankV1` native vs real
  WebAssembly, **byte-identical on 253 positions**, artifact digest-pinned.
  MEASURED: WASM is ~16� native per position.
- **Smoke (MEASURED, CPU):** `x15 sanity` passes at T=1/2/4 (finite, policy
  normalizes, WDL exactly neutral at init); `x15 grads` shows every gated
  subsystem � including compute, visual and the gates � receiving a non-zero
  gradient on the first step.
- **NOT RUN:** no CUDA execution of X15, no training of any kind, no peak-VRAM
  measurement, no `ReasoningTargetsV1` generation, no tactical-fixture or
  conversion-pathology suite, no `inference_owners = 2` throughput measurement.
  X15 is not wired into the pilot.
- **No success claim.** Whether recurrent latent reasoning with exact computed
  facts and an independent visual pathway actually helps is the next agent's
  question, and the owner's fast-probe ladder is the intended way to ask it.
- Details: `docs/HP_X1_ARCHITECTURE.md` (contract) and
  `docs/HP_X1_BUILD_RESULTS.md` (MEASURED / INFERRED / NOT RUN).

## HP X1 - P0 corrections after c60103b (2026-09-29)

Branch `experiment/hp-r15-h3-integration`. Historical R15 conclusions above are
unchanged.

- **COMPLETED / TESTED (CPU):** true symbolic-only control, diagnostic
  per-thought readouts, ComputeBank hanging fix (D60, WASM rebuilt, parity
  holds), Chimera build/load through the device check, single visual resolution
  (64), flattened cross-attention linears, deep-supervision loss API (D61).
- **NOT RUN:** X15 on CUDA, any training, ReasoningTargetsV1, tactical suite.
- Ledger: `docs/HP_X1_EXPERIMENTS.md`.

### HP X1 progress update (2026-09-29, later)
- **CUDA (MEASURED):** X15 runs on the RTX 2050: sanity, gradients (all 8
  subsystems), diagnostic thoughts, normal-forward bench, training-step bench
  (32x4, effective 128: T=4 1.47 s/update, 87 ex/s, 2.38 GB peak), lifecycle
  plateau. New: `x15 bench --mode infer|train|lifecycle`.
- **ReasoningTargetsV1 (MEASURED):** 128 exact-history positions labelled by the
  Train1 trainer with a 16/32/64/128 deterministic-PUCT ladder; audited move for
  move. New: `x15 gen-targets`, `x15 audit-targets`.
- **NOT RUN / OUTSTANDING:** fixed-data trainer, LR screen, the T1/T2/T4
  reasoning screen, ablations, tactical suite, loss-scale normalization,
  experiment provenance hash. See `docs/HP_X1_EXPERIMENTS.md`.
- **Known limits:** kernel JIT/autotune cold start costs minutes per new shape;
  teacher labelling is CPU/latency-bound at batch 1.

### HP X1 fixed-data reasoning screen - result (2026-09-29)
- **MEASURED:** on 64 fresh, source-game-disjoint confirmation positions, the same
  trained X15 gets closer to the 128-simulation Recur64 teacher with more thoughts
  (T4-T1 -0.115, CI [-0.239, +0.023]), but this fails the pre-registered
  criterion (CI must exclude 0), and it is no better than a training-matched
  one-thought network (0.306 vs 0.315) or a symbolic-only network (0.300).
  `progressive_search_v1` rescue: not rescued (+0.002, CI [-0.039, +0.046]).
- **DECISION:** latent reasoning = NO SIGNAL for X1 at this scale. Not proof of
  uselessness (96 training positions, 80 updates). No self-play was earned.
- Engineering results stand: X15 runs on CUDA, 32x4 T4 training fits in 2.4 GB,
  exact-history teacher targets, deterministic bootstrap eval.
- Evidence: `docs/evidence/x1/`; ledger: `docs/HP_X1_EXPERIMENTS.md`.

### HP X1 tactical suite (2026-09-29)
- **MEASURED:** 80 deterministic fixtures. Teacher + 64-128 simulations solves
  mate-in-1 (100%); every X15 variant trained at the fixed-data scale is at chance
  on mates and promotions, and all variants (symbolic-only included) tie.
- **INFERRED next contract:** candidate-level exact facts (which move mates) rather
  than only a global mate-exists flag; a scaled, search-distilled training set.
- **NOT RUN:** conversion rollouts; scaled data; mate-in-2 as a target (kept as
  board-forced-mate diagnostic only).

### HP X1 scaled runs, candidate facts, and the thought question (2026-09-29, later)
- **Engineering (MEASURED):** teacher labelling through the shared inference owner is
  about 5x faster with identical labels (2.6 positions/s); a full train-and-evaluate
  cell takes 1-3 minutes; X15 T=4 training peaks at 2.4 GB. Clippy 0 warnings; fast
  suites green at the branch head.
- **Candidate facts (D62, head v2):** exact one-ply facts per legal move as a policy
  bias. At gain 1 the channel learned almost nothing (bias gap +0.014 logits,
  MEASURED and diagnosed as an AdamW scale issue); the gain was chosen on a separate,
  hard-disjoint tuning set (128 of {8, 32, 128}) and with it mate-in-1 goes from
  0.30 to **0.95** on the frozen suite (+0.65, CI [+0.51, +0.78], both seeds).
- **Thought (E7, E8, E11, E11b, all pre-registered):** extra recurrent thoughts have
  not beaten a one-pass network on any fixed-data metric; latent reasoning = no signal
  at this scale. With facts, mate-in-1 is at its ceiling without any recurrence, so it
  cannot test thinking.
- **NOT RUN / OUTSTANDING:** problems that need multi-ply lookahead (mate-in-2,
  multi-step captures; labels can be rule-exact for fresh-clock fixtures), conversion
  rollouts, larger gains than 128, any strength claim, self-play. Ledger and evidence:
  `docs/HP_X1_EXPERIMENTS.md`, `docs/evidence/x1/`.

### HP X1 lookahead experiments (2026-09-30)
- **Tools (MEASURED):** exact mate-in-2 / mate-in-3 generators (exhaustive board-rule
  search, cross-checked through the full GameState rules path, hard-disjoint from every
  evaluation set), exact-label targets, streaming trainer, fixed-width batches, conversion
  rollout harness, paired position/fixture-clustered comparison tool.
- **Teacher ceiling:** the Train1 PUCT teacher cannot do mate-in-2 (3-19% up to 128
  simulations, 33% at 512), so mate-in-2 uses exhaustive rules search as the teacher.
- **Results (pre-registered):** the one-pass symbolic-plus-facts network finds forced mates in
  two 60% of the time at 1.5k positions and 79% at 15k. Recurrent networks (T=4, T=8; final-only
  or deep supervision) never beat it: E12 -0.033, E13 -0.033, E14 +0.033 (all CIs include 0).
  T=8 final-only collapses (0.30), deep supervision repairs it (0.62) but the accuracy is flat
  in the number of thoughts. Measured: the latent state grows about 1.3x per thought
  (unbounded); E15 (normalise_latent, pre-registered) is running.
- **Data scale:** 10x more exact positions took the one-pass network from 0.60 to 0.79.
- **Process notes:** a `git add -A` once pushed ~2,400 build files (fixed by a follow-up commit;
  history still holds them - rewriting it needs the owner's approval); background jobs are
  limited to 2 h each.

### HP X1 stability fix and consolidated result (2026-09-30)
- E14/E15: the T=8 collapse (0.30) was an optimisation problem with two independent repairs
  (deep supervision 0.62; `normalize_latent` 0.60, D-note in the ledger). Once repaired,
  recurrent networks still only equal the one-pass network (mate-in-2 0.575-0.617 vs 0.575).
- Consolidated: recurrence has no measured benefit on any fixed-data lookahead test so far
  (E7-E15); exact facts, exact labels and data scale move accuracy; nothing else does.
