# Recur64 — Status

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

## DRAW-DRIFT ROOT CAUSE (2026-09-29; details in docs/PHASE4_RESULTS.md)

- P4.6 was stopped by the owner after 6 cycles: 3 promotions; vs the frozen
  reference 0.578 then 0.594; self-play draws rose to 0.72-0.78.
- **Draw diagnostic:** 74-90% of draws are failed conversions (a rook-or-more
  lead that still drew).
- **Search depth:** 128 sims did not help (draw share 0.70 to 0.69).
- **Value head:** it evaluates leads of a rook or more as about 84% draw.
- **K+Q vs K:** 1-6 mates in 64 games even at 256 sims.
- **Root cause:** there is no conversion signal at this scale.
- **Owner-approved fix:** MCTS-solver (D50) plus endgame curriculum (D51),
  measured separately.

## D50/D51 STAGE 1 + D52 (2026-09-29; details in docs/PHASE4_RESULTS.md)

- **D52 (fixed):**
  - Builds now pin CUDA 12.9 through `CUDARC_CUDA_VERSION`.
  - Every model build and load runs a known-answer device check. A dead JIT,
    which silently computed zeros, now refuses in 3 s.
- **Stage 1 conversion probes (MEASURED):**
  - Single major piece vs K: 1-2 of 64 conversions for both the trained
    and the untrained network.
  - Two majors vs K: 34-36 of 64.
- **D50 MCTS-solver:** no conversion gain; the pre-registered rule fails.
  Not adopted, and kept off by default.
- **D51 curriculum:** the heavy families qualify. The stage 2 pilot (heavy
  + target, no solver) is pending.
- **Gate:** dependencies are now optimized in test builds, so the gate takes
  about 3 minutes instead of 15.
- **Next:**
  - throughput pass T1 (Burn fusion and autotune, pre-registered)
  - then the stage 2 curriculum pilot

## D51 STAGE 2 + THROUGHPUT + HP COMPARISON (2026-09-29; details in docs/PHASE4_RESULTS.md)

- **Stage 2 curriculum pilot (6 cycles): NO-GO.**
  - P1 failed conversions: 0.448 against the 0.41 required.
  - P2 win estimate at a 5-8 lead: 0.110 against the 0.30 required.
  - P3 K+Q / K+R conversion: 1 / 64 against the 8 required.
  - The trained network converts two-major endgames worse (18 / 64)
    than the untrained one (36).
  - The drift came earlier and reached P4.6's level.
- **Throughput (D53):** self-play 22.8 -> 31.5 trainable pos/s (1.38x)
  and training 1.20x, from two owners, the 48 / 96 schedule and flattened
  linears (bit-exact). Fusion, autotune and TF32 are not adopted (TF32
  kernels never win autotune). T6 candidate buckets are implemented and
  pre-registered, not yet measured.
- **HP branch comparison** (`docs/HP_BRANCH_COMPARISON.md`):
  - **D54 ported:** arena players now search their own trees. Every earlier
    mainline arena mixed both networks and is labelled mixed-tree.
  - Non-finite outputs are no longer hidden, and the metrics race is fixed.
  - The branch independently confirms the conversion weakness.
- **Next: owner decision needed.** Proposed changes to break the draw loop,
  each a new identity:
  1. **Reverse curriculum from near-mate positions.** Curriculum starts
     where our own search can prove a short forced mate: the D50 solver at
     high sims as a filter, with no external labels. The distance then
     grows as conversion succeeds, so the curriculum produces mostly *won*
     labels, not drawn ones.
  2. **Endgame-appropriate exploration.** Curriculum games play argmax from
     ply 0 instead of 30 sampled plies.
  3. **Lower LR** (the HP finding: 7.5e-5 was best at 15M), as a
     pre-registered A/B.
  4. **`root_player_v1` arenas** (D54) for all new runs.

## CURRENT STATE AND NEXT STEPS (2026-09-30)

**Where we are (MEASURED).**

- **The learning loop works mechanically but does not learn to convert.**
  Across P4.6 and the D51 stage 2 pilot:
  - self-play drifts to 70-80% draws, 60-90% of them failed conversions;
  - the value head scores leads of a rook or more as about 83% draw;
  - neither the trained nor the untrained network converts K+Q or K+R vs K
    (1-2 of 64).
  - Training makes conversion worse: two-majors-vs-K goes from 36 / 64
    untrained to 18 / 64 after the curriculum pilot.
- **Tried and not adopted:**
  - 128 sims (the drift persists)
  - the D50 MCTS-solver (no conversion gain)
  - the D51 endgame curriculum (NO-GO: too small a dose, mostly drawn, so
    it taught "lead = draw")
- **Throughput (D53):** self-play 1.38x and training 1.20x over the day's
  start, execution-only or bit-exact.
  - Not adopted: fusion, autotune, TF32, candidate buckets (T1, T5, T6).
  - Run-to-run variance is about 9%, so the smaller gains are
    uncertain.
- **Correctness imported from the HP branch (D54):**
  - arenas now let each player search its own tree (earlier arenas were
    mixed-tree)
  - non-finite model output is refused
  - the metrics race is fixed

**Value-head diagnostics** (`recur64 value-diag`). Stopped by the owner:
DA complete, DB partial, DC and DD NOT RUN.

- **The value head is calibrated:** it predicts close to the
  position-weighted outcome rate. Even in heavy endgames only 23% of
  big-lead positions are in won games.
- **It learns fast:** held-out cross-entropy goes 1.10 -> 0.39.
- **It unlearns fast:** about 50 standard updates undo it.
- **So the bottleneck is conversion in the games** (search and policy),
  not value learning. Next steps should change the data, not the value
  head.

**Candidate next steps.** Each is a new identity needing an owner
decision. The diagnostics favour 1 and 2 over 3:

1. **Reverse curriculum from near-mate positions.** Starts are filtered by
   our own search proving a short forced mate; the distance to mate grows
   as conversion succeeds; games play argmax from ply 0. The goal is mostly
   *won* labels at a meaningful position share.
2. **Dose and exploration fixes** for any curriculum: heavy families only,
   a larger position share, argmax from ply 0.
3. **LR A/B** (the HP finding: 7.5e-5 was best at 15M). This is lower
   priority now: the value head tracks its data at any tested LR.
4. **Evaluation contract:** new runs use `root_player_v1` arenas (D54).
   Consider the HP paired-RNG arenas for less noisy promotions.
5. **Deferred:** the R10 recurrence study. The HP branch found no
   value-learning benefit from recurrence at 15M, and a baseline that
   learns is needed first.

## NEAR-MATE FEASIBILITY EXPERIMENT (2026-11-29)

A separate data-quality experiment, `nearmate_feasibility_v1`; D51 and all
scientific defaults are unchanged. Full report:
`docs/evidence/phase4/nearmate/REPORT.md`.

- **Data-quality feasibility: GO for this experiment.** 64 exactly verified
  positions (32 KQvK, 32 KRvK; 48 train / 16 held-out), strong side to move,
  forced mate within 7 plies.
  - 101 attempts; 1.11 s of family generation, 9.02 s process wall including
    the optional 200-per-family uniform probe; 8.8 MiB peak RSS.
  - depth distribution: 1 ply 18, 3 plies 20, 5 plies 10, 7 plies 16.
  - independent Python audits re-checked all 64 mate bounds and all canonical
    keys/splits: 0 mismatches, 0 leakage.
- **Labelled Micro baseline only:** 5/16 delivered for both the step-4 smoke
  checkpoint and the untrained control. Instrumentation, not a strength
  comparison and not comparable to D51's F10 64-sim probes.
- **Native CUDA is TESTED on this Linux laptop:** `cuda-smoke` PASS on the
  RTX 2050 4 GiB (FP32 forward, backward/AdamW, checkpoint restore). A tiny
  synchronized probe measured 1.60 ms warm at batch 1 and 4.83 ms at batch 16;
  peak VRAM 178/114 MiB and ~1.5-2% utilization, JIT-dominated. These are smoke
  numbers, not Phase 4 throughput.
- **Next:** owner decision on a bounded reverse-curriculum training pilot
  using the verified set; no training was run here.

### Near-mate reverse-curriculum pilot (2026-11-29)

Pre-registered, 100% curriculum, 2 cycles x 16 games, 16 sims, the same frozen
Micro step-0 reference for both arms. Only the start source differs.

- **Treatment (48 verified train FENs):** **11/32 decisive**, all 11
  stronger-side wins (11 checkmates); 21 draws (9 insufficient material,
  12 threefold); mean 7.69 plies.
- **Control (D51 random KQ/KR, fraction 1.0):** **0/32 decisive**, 32 draws
  (5 insufficient material, 27 threefold); mean 17.16 plies.
- **Pre-registered rule: GO for a larger pilot.** Both decisive share and
  stronger-side conversion share are +0.34375 absolute (threshold +0.20);
  both replays audit clean, zero inference errors.
- **Caveats:** the control includes both sides to move and much harder random
  starts, so the near-mate filter and first-move advantage are confounded.
  No promotion occurred; the Micro arena was uninformative; training did not
  change self-play. This is data-quality evidence, not a strength claim.
- Report: `docs/evidence/phase4/nearmate/pilot/REPORT.md`.

### Larger matched pilot (2026-11-29)

Pre-registered, strong-side-to-move material/family matched control, fixed
64 updates/cycle (1,024 examples/cycle), 3 cycles x 32 games (96 per arm),
Micro step-0 reference, 16 sims, argmax from ply 0.

- **Treatment (48 verified near-mate starts):** **31/96 decisive**, all 31
  stronger-side wins; 65 draws (25 insufficient material, 40 threefold).
- **Control (48 random strong-side-to-move, not mate <=7):** **0/96**; 96 draws
  (15 insufficient material, 81 threefold).
- Both shares are **+0.32292 absolute** over control (pre-registered threshold
  +0.15); both replays audit clean, zero inference errors. Both arms ran 192
  updates. **Data-quality screen: GO for a larger training run.**
- **Held-out evaluation (16 near-mate positions, 16 sims):** treatment
  candidate **2/16**, control candidate **3/16**, shared reference **2/16**.
  No evidence of improved held-out conversion; this is descriptive and tiny.
- No promotion; the Micro arena was uninformative; self-play still used the
  frozen reference. This is data-quality evidence, not a strength claim.
- Report: `docs/evidence/phase4/nearmate/pilot2/REPORT.md`.

### Staged closed-loop pilot (2026-11-29)

Larger 256-per-family corpus, 8 cycles x 64 games, staged starts (mate-in-1 ->
+mate-in-3 -> all), experimental `always_candidate` self-play, fixed 64
updates/cycle. Matched strong-side random control.

- **Data-quality screen: GO.** Treatment **159/512** decisive (31.05%) vs
  control **0/512**; both shares +0.31055 (required +0.15); clean audits,
  0 inference errors, 512 updates each.
- **Held-out conversion: NO-GO.** On 128 held-out near-mate positions at 16
  sims: reference **29/128** (22.66%), treatment final **13/128** (10.16%),
  control final **14/128** (10.94%). The treatment is 12.5 points below the
  reference; the best held-out model is the frozen reference.
- The closed loop degraded: treatment cycle 0 converted 61/64, then 35, 18, 14,
  15, 9, 1, 6 as stages hardened. Narrow repeated easy data overfit the early
  stage; the fixed stage clock advanced before competence was stable; forced
  candidate self-play compounded draw drift.
- **Do not scale this design.** Next: conversion-gated, diverse, adaptive
  curriculum (validation split for gating; many more unique starts; update
  budget sized to unique positions), then F10/CUDA if Micro still fails.
- Report: `docs/evidence/phase4/nearmate/pilot3/REPORT.md`.

### Reference-gated diverse pilot (2026-11-29)

Frozen reference generates all self-play; candidate only trains. Diverse
canonically-disjoint stages (134 mate-in-1, 314 mate-in-3, 345 all), 8 cycles x
64 games, reuse-target budget, per-cycle candidates selected on 120 validation
positions; 128 held-out final test untouched.

- **Partial.** Selected candidate-000 delivered **30/128** vs reference
  **29/128** and pilot-3 control final **14/128**. It preserved conversion but
  did not reach the +10-point GO threshold (42/128).
- The best candidate is cycle 0 after 23 updates; later mate-in-3/all training
  lowered validation and final-test conversion. The model matches the reference
  on mate-in-1/3/5 and gains only one mate-in-7; 25 games truncated vs the
  reference's 3, so the one-game total difference is noise.
- Reference-gated data is safe; candidate-generated self-play without a
  conversion gate is not. Micro has reached its ceiling; more of the same data
  is unlikely to help. If the line continues, move to F10/CUDA with the same
  validation-selected design.
- Report: `docs/evidence/phase4/nearmate/pilot4/REPORT.md`.

### F10/CUDA reference-gated pilot (2026-11-30)

F10 9.8M-parameter replication of pilot 4 on the RTX 2050 4 GiB, same 134/314/345
stages and 120/128 validation/test split, frozen F10 reference generating all
self-play, 8 cycles x 64 games, 16 sims.

- **CUDA/F10 infrastructure: PASS.** F10 `cuda-smoke` passed; peak VRAM ~1.15
  GiB, GPU utilization 90-100%, temperature 67 C; 512 games in 5m24s. The
  user-space NVRTC `lib` directory must be on `PATH` for the pilot guard.
- **Data quality:** 226/512 decisive (44.14%), all stronger-side wins; clean
  audits, 0 inference errors.
- **Held-out: NO-GO.** Validation: F10 reference 20/120, best candidate 19/120;
  no candidate beat the reference. Final test: selected candidate **21/128** vs
  F10 reference **32/128**. The selected candidate loses mate-in-1/3 conversion
  and produces 51 truncated and 44 insufficient-material games.
- **Selection flaw:** the rule selected the best candidate even though all were
  below the reference. A correct gate must allow "keep the reference".
- **Training recipe:** F10 already validates below the reference after 46
  updates; 3e-4 LR and ~7k positions overfit/degrade. Model capacity was not the
  only bottleneck.
- **Next:** a bounded F10 LR/dose sweep (3e-5, 7.5e-5, 1.5e-4; 1-2 cycles; 16-32
  games/cycle; reference selectable). If no candidate beats the reference, stop
  the near-mate training line.
- Report: `docs/evidence/phase4/nearmate/pilot5/REPORT.md`.

### F10 LR/dose sweep and low-dose scaling (2026-11-30) — line closed

Six reference-gated F10 arms, 3 cycles x 32 games, LR 3e-5/7.5e-5/1.5e-4 and
8/16 updates/cycle. Validation (120): reference **20**; LR 3e-5/u8 **21**; all
others 11-16. The only above-reference arm's final test was **31/128** vs
reference **32/128** — a tie, not a gain.

Scaling the safe 3e-5/u8 recipe to 8 cycles x 64 games failed validation
**11/120** vs reference 20/120; per the pre-registered addendum, no final test
was run.

- **NO-GO. The near-mate training line is closed.** The verified data is
  retained; the learner damages the reference at every tested dose.
- A future revisit needs a different objective/data pipeline, not more of this
  recipe. F10 reference remains the best model: 32/128.
- Report: `docs/evidence/phase4/nearmate/pilot6/REPORT.md`.

## NOT RUN

- P4.6 bounded qualification and the P4.7 R10 entry decision.
- No 24h run is authorized.

## Historical evidence note

The Phase 3 F10 result above predates the seed and gradient fixes and head v2.
It is not a clean modern baseline, and its checkpoints are head v1. The HP
F15/R15 record lives on `experiment/hp-r15`; it is external evidence, not a
mainline result.
