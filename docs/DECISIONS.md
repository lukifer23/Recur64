# Recur64 — Decisions (Phase 0)

Architecture decision records. Status values: **ACCEPTED**, **PENDING**,
**REJECTED**, **DEFERRED**.

## D1 — Burn 0.21.0 stable as the framework

- **Status:** ACCEPTED
- **Decision:** Pin `burn = "=0.21.0"` (and `burn-flex`, `burn-cuda` when
  enabled). Commit `Cargo.lock` and `rust-toolchain.toml` (Rust 1.97.1).
- **Why:** 0.21.0 is the latest stable release with a stable `burn-cuda`; the
  0.22 line is prerelease. Stable pins are more reproducible.
- **Revisit if:** the graph cannot run or performs poorly and a specific 0.22
  prerelease fix is demonstrably required. Re-evaluation is a separate decision.

## D2 — Native Windows first; WSL2 as fallback

- **Status:** ACCEPTED
- **Decision:** Evaluate native Windows + Burn/CUDA first (tree A). Fall back to
  a fresh Ubuntu under WSL2 (tree B) only if native is blocked or materially
  inferior. Do not maintain both.
- **Why:** Rust builds work natively here (validated), avoiding a second
  toolchain. WSL2 remains available but its only current distro is an unfamiliar
  `BendExp`; a fresh Ubuntu would be used.
- **Evidence so far:** native Windows CPU FP32 graph passes all correctness gates.

## D3 — CUDA runtime via user-space redistributables (no admin)

- **Status:** ACCEPTED (implemented and verified)
- **Decision:** Because there are no administrator rights, do not use the CUDA
  Windows installer. Extract the CUDA **12.9.1** redistributable component
  archives (`cuda_cudart`, `cuda_nvrtc`, `cuda_nvcc`, `libnvjitlink`,
  `libcublas`) into `%LOCALAPPDATA%\Recur64\cuda\12.9.1` and set `CUDA_PATH` and
  `PATH` **for the `recur64` process only**. No PATH/registry/system changes.
- **Why:** `burn-cuda` requires CUDA 12.x on `PATH`; the display driver (596.71)
  is already present, so only user-space runtime libraries were missing.
- **Evidence:** `burn-cuda`/`cubecl-cuda`/`cudarc` compile and link against the
  extracted runtime; `recur64 cuda-smoke` passes on the RTX 2000 Ada (FP32
  forward R=1/2/4, backward, AdamW, checkpoint restore). See `BENCHMARKS.md`.
- **Result:** native Windows CUDA works; WSL2 (D2/B) is not required.

## D8 — CUDA FP32 is the accepted GPU backend

- **Status:** ACCEPTED
- **Decision:** Use `burn-cuda` (Burn 0.21.0) on native Windows for the Phase 0
  GPU path. No fallback to tch-rs or Candle was needed.
- **Evidence:** CUDA smoke PASS; synchronized R10 benchmark at batch 1–128 and
  R=1/2/4 with finite outputs; checkpoint restore on GPU.
- **Not claimed:** BF16 support, GPU bit-exact determinism, or full-training-run
  stability. BF16 remains refused until the full graph is tested.

## D4 — CPU FP32 correctness baseline via Flex

- **Status:** ACCEPTED
- **Decision:** All correctness work runs first on `Autodiff<Flex>` (pure-Rust
  CPU). GPU evidence is added only after the CPU graph passes.
- **Why:** No installs required; deterministic; isolates model/contract bugs from
  backend/GPU bugs.

## D5 — Minimal two-crate workspace

- **Status:** ACCEPTED
- **Decision:** Only `recur64-model` and `recur64-cli`. `recur64-core`,
  `recur64-search`, `recur64-runtime`, `recur64-eval` are deferred to the phases
  that need them.
- **Why:** Avoids fake scaffolding for hypothetical future needs.

## D6 — Eager parameter initialization

- **Status:** ACCEPTED
- **Decision:** `ProbeModel::new` force-initializes all parameters.
- **Why:** Burn 0.21 lazily initializes parameters; cloning an uninitialized
  module copies the deferred initializer and re-samples on first access. This
  silently broke value-preserving clones and made a resume test diverge. With
  eager init, CPU FP32 resume is bit-exact.
- **Consequence:** any future module clone in a resume path must ensure
  parameters are materialized first.

## D7 — No Python trainer, no custom autodiff, no custom CUDA kernels

- **Status:** ACCEPTED
- **Decision:** Training is Rust. Any deviation requires its own ADR.

## D9 — cozy-chess for rules and move generation

- **Status:** ACCEPTED (Phase 1)
- **Decision:** Pin `cozy-chess = "=0.3.4"` (MIT) as the sole production chess
  dependency. Do not switch to a higher-perft crate.
- **Why:** correctness, maturity, MIT license, stable API, and the `util`
  UCI converters. Its internal king-captures-rook castling is contained at the
  `uci` boundary; `Board::same_position` is the FIDE repetition authority.
- **Verified:** `crates/recur64-core/tests/cozy_api.rs` pins the exact behaviors
  Recur64 relies on.

## D10 — shakmaty as an optional, dev-only differential oracle

- **Status:** ACCEPTED (Phase 1)
- **Decision:** `shakmaty` 0.30.1 is an **optional** dependency behind the
  non-default `oracle` feature, used only in tests for legal-move-set and
  mate/stalemate comparison. It is never in the production runtime.
- **Why:** it is GPL-3.0-or-later; keeping it optional and off by default avoids
  any distribution obligation while still providing independent validation.
- **Mandatory independent validation** remains published CPW perft counts plus
  hand-verified fixtures.

## D11 — En-passant observation is FEN-style

- **Status:** ACCEPTED (Phase 1)
- **Decision:** Observation V1's EP indicator is set after any double pawn push
  (FEN semantics), regardless of whether a legal EP capture exists. The
  repetition key instead uses the stricter FIDE notion via `same_position`.
- **Why:** literal reading of the observation spec; avoids a per-position
  legality query in the encoder. The two notions are documented separately.

## D12 — Termination precedence and auto-claim draws

- **Status:** ACCEPTED (Phase 1)
- **Decision:** Precedence is checkmate, stalemate, insufficient material,
  threefold, 50-move, truncated. Threefold and 50-move are **auto-claimed on the
  current position**. `Truncated`/`Aborted` are not results.
- **Why:** checkmate must never be overwritten; the training convention must be
  identical everywhere. See `RULES_PROFILE.md`.

## D13 — `recur64-core` boundary

- **Status:** ACCEPTED (Phase 1)
- **Decision:** New CPU-only, Burn-free crate owning the chess contracts.
  Dependency direction is `core ← model ← cli` and `core ← cli`; no cycles.
- **Why:** the chess world must be testable and fast without CUDA/Burn, and
  Phase 2's self-play/replay will consume it directly.

## D14 — Model re-exports core action constants

- **Status:** ACCEPTED (Phase 1)
- **Decision:** `recur64-model::action` delegates to `recur64-core` for
  `PROMO_*`, `SQUARES`, `ACTION_SPACE`, `action_id`, `decode_action_id`, while
  preserving the Phase 0 public API. A drift-guard test checks equality over the
  full 20,480 space.
- **Why:** single source of truth; the Phase 0 test suite is the regression gate.

## D15 — Checkpoint contract metadata deferred to Phase 2

- **Status:** ACCEPTED (Phase 1)
- **Decision:** Phase 1 does not modify `CheckpointMeta`. Contract version
  constants exist in `recur64-core::schema`; Phase 2 will add optional
  `#[serde(default)]` fields and refuse to resume on a mismatch.
- **Why:** avoids Phase 0 checkpoint churn; no chess checkpoints exist yet.

## D16 — PUCT is the only Phase 2 search

- **Status:** ACCEPTED (Phase 2)
- **Decision:** Implement PUCT with an explicit formula, perspective-safe backup,
  deterministic tie-breaks, and an exact traversal budget. Gumbel is deferred.
- **Why:** correctness and system integration before search sophistication. See
  `docs/SEARCH.md`.

## D17 — One GPU inference owner; no direct CUDA from workers

- **Status:** ACCEPTED (Phase 2)
- **Decision:** A single owner thread holds the Burn backend; workers submit
  single-position requests through a bounded channel and receive exactly one
  response each. Batching is bounded by `max_inference_batch` and
  `batch_timeout`.
- **Why:** avoids intra-tree races, fills batches across independent games, and
  guarantees no caller blocks forever.

## D18 — Replay stores moves, not observations

- **Status:** ACCEPTED (Phase 2)
- **Decision:** A game stores its start FEN and selected canonical actions; every
  position and Observation V1 is reconstructed on read. Targets are sparse.
- **Why:** compact, auditable, and impossible to silently misalign: an illegal
  target action is a hard error. See `docs/REPLAY.md`.

## D19 — Truncated/aborted games are excluded from the learner

- **Status:** ACCEPTED (Phase 2)
- **Decision:** Games without a result are stored with their termination reason
  but excluded from training; they are never labelled draws.
- **Why:** the simplest safe policy; no loss change. Policy-only training is
  deferred.

## D20 — Checkpoint schema v2 records chess contracts and model identity

- **Status:** ACCEPTED (Phase 2)
- **Decision:** `SCHEMA_VERSION = 2`; `CheckpointMeta` records observation/action/
  rules/replay versions, `model_id` (SHA-256 of the saved weights), `run_id`, and
  counters. v1 probe checkpoints fail visibly; a contract mismatch is refused.
- **Why:** a checkpoint must know which chess world it belongs to.

## D21 — Self-play game loop lives in `recur64-search`

- **Status:** ACCEPTED (Phase 2)
- **Decision:** `play_game_from`/`play_game_seeded` and the sampling RNG live in
  `recur64-search`, not the runtime.
- **Why:** the arena (`recur64-eval`) must drive games without depending on the
  Burn-backed runtime; this keeps the dependency graph acyclic
  (`core → search → eval → runtime → cli`).

## D22 — Deterministic RNG, no external rand dependency

- **Status:** ACCEPTED (Phase 2)
- **Decision:** a small in-crate SplitMix64 provides reproducible move sampling.
- **Why:** exact reproducibility from a recorded seed without an extra crate.

## Version pins

| Component | Pin |
|---|---|
| Rust | 1.97.1 (`rust-toolchain.toml`) |
| burn | =0.21.0 |
| cubecl (transitive) | 0.10.0 |
| cozy-chess | =0.3.4 (MIT) |
| shakmaty | 0.30, optional `oracle` feature (GPL-3.0, dev-only) |
| proptest | 1 (dev-dependency) |
| bincode | 2 (serde feature) |
| crc32fast | 1 |
| sha2 | 0.10 |
| ctrlc | 3 |
| serde / serde_json / toml / anyhow / clap | caret, locked by `Cargo.lock` |

## D23 — F10 baseline contract (Phase 3)

- **Status:** ACCEPTED
- **Decision:** The control baseline is F10 (9,805,288 params, R=1), PUCT only,
  self-play only, random init, FP32, standard start. Frozen: `c_puct = 1.0`,
  `simulations_per_move = 64`, exploration temperature 1.0 for all plies with no
  noise. No Gumbel / R10 / diffusion / geometric bias / auxiliary heads /
  external labels / BF16.
- **Why:** a boring, trustworthy control for all later research.

## D24 — `active_games` is the concurrency

- **Status:** ACCEPTED
- **Decision:** Self-play runs one game per thread; `active_games` concurrent
  games means `active_games` threads. Phase 2 bounded concurrency by
  `cpu_workers` and produced batch size 1.
- **Why:** each game has one outstanding leaf request; concurrency is what fills
  GPU batches. Measured batch mean rose from 1.0 to 20–34.

## D25 — Streaming replay sampler + capacity archiving

- **Status:** ACCEPTED
- **Decision:** The learner samples on demand from a `ReplayStore` that keeps
  compact `GameRecord`s (no observations) and reconstructs each example by
  replaying the game to the sampled ply. Replay capacity archives oldest shards
  to `replay/archive/` (never deletes).
- **Why:** the Phase 2 learner materialized ~30 KB/example; 100k positions would
  be ~7.5 GB.

## D26 — Gradient accumulation and warmup+cosine schedule

- **Status:** ACCEPTED
- **Decision:** Effective batch = physical batch × accumulation steps
  (default 64 × 4). LR schedule: linear warmup then cosine decay over the whole
  run's `planned_updates`; schedule position is checkpointed and never reset on
  resume.
- **Why:** the master plan's effective-batch and schedule intent, with bounded
  VRAM.

## D27 — Frozen Recur64-generated opening suite

- **Status:** ACCEPTED
- **Decision:** `configs/openings-v1.toml` holds deterministic legal prefixes
  generated by Recur64 from a recorded seed, used only for evaluation (paired
  colors), never for self-play.
- **Why:** self-contained provenance; no external corpus.

## D28 — Conditional GO on the 24h baseline

- **Status:** ACCEPTED
- **Decision:** Phase 3 is **CONDITIONAL GO**. The system works end-to-end, but
  learning health is poor (unstable loss, reuse far below target, repetition-
  dominated search, raw policy ≤ random). Fix reuse/update scaling, training
  stability, and repetition-dominated search, then re-run a bounded pilot before
  any ~24h run. No ~24h run without explicit owner approval.
- **Why:** an honest negative/weak result is a valid research outcome; a
  contaminated or misleading long run is not.

## D29 — Collection semantics: games, concurrency, workers

- **Status:** ACCEPTED (Phase 4)
- **Decision:** One authoritative `collect_parallel` serves `run`, `selfplay`,
  `pilot`, and the runtime sweep. New configs set `games_per_cycle` (total
  games) and `concurrent_games` (simultaneous games); `cpu_workers` caps the
  worker threads and the game count caps concurrency. Legacy configs (neither
  new field present) keep the Phase 3 D24 semantics exactly: `active_games` is
  both the total and the concurrency and `cpu_workers` is not applied. Both
  fields must be set together; invalid FENs and failed games are hard errors.
- **Why:** removes three divergent collectors and a sequential-only
  `collect_only`, while preserving the behavior of the historical
  `configs/f10-*.toml` runs so their identities are not silently mutated.

## D30 — Example-weighted mean gradient reduction

- **Status:** ACCEPTED (Phase 4)
- **Decision:** Each microbatch loss is scaled by its example count before
  backward; the accumulated gradient is divided by the actual number of examples
  in the update; reported loss/entropy are example-weighted aggregates.
- **Why:** the Phase 3 learner summed microbatch gradients without normalizing
  and reported only the final microbatch, which inflated gradient norms and made
  loss readings misleading. The optimizer contract now states
  `grad_reduction=example_weighted_mean_over_effective_batch`.

## D31 — Optimizer continuation and accepted-trajectory promotion

- **Status:** ACCEPTED (Phase 4)
- **Decision:** The pilot loads the parent through `load_training` (weights,
  Adam moments, schedule step) into a freshly built module and continues only if
  the candidate is promoted. A held candidate leaves the accepted optimizer step
  unchanged. The content hash proves the reload preserved `ParamId`s.
- **Why:** a fresh AdamW per cycle loses the optimizer state and advances the
  "accepted" trajectory on rejected candidates; neither is scientifically
  defensible.

## D32 — Conservative-v2 promotion

- **Status:** ACCEPTED (Phase 4)
- **Decision:** `PROMOTION_RULE_VERSION = conservative-v2`. Promotion requires
  audit OK, zero inference errors, finite metrics, achieved reuse >= 0.8x target,
  at least `promotion_min_decisive_games` decisive candidate-vs-parent games, and
  a score strictly above 0.5 (and at least the configured floor). Decisions are
  `promote` or `hold` with hold reasons.
- **Why:** the old rule (score >= 0.35) could promote a draw-only 0.5 candidate.

## D33 — Scientific vs resolved identity

- **Status:** ACCEPTED (Phase 4)
- **Decision:** Every run records a `scientific_config_hash` over the experiment
  (model, recurrence, precision, reference id, seed and seed policy, search,
  games per cycle, optimizer contract, effective batch, LR schedule, reuse
  target, replay capacity and sampler, opening-suite content digest, arena
  games, promotion rule) and a `resolved_config_hash` over the entire resolved
  config. Operational scheduling (device, concurrency, cpu_workers, batch and
  timeout, labels, run id, budgets, the `max_updates` safety cap) changes only
  the resolved hash.
- **Why:** a hardware re-tune must not look like a new experiment, and a science
  change must never be hidden behind the same hash.

## D34 — Frozen reference checkpoints

- **Status:** ACCEPTED (Phase 4)
- **Decision:** `recur64 freeze-reference` writes one seeded, untrained,
  step-0 checkpoint plus `reference.json` (model id, seed, git, both hashes,
  suite digest, optimizer contract). The pilot refuses a mismatched reference id
  or config or a trained checkpoint. Scheduling cells, search cells, the T0
  baseline, smoke and qualification all start from the same checkpoint.
- **Why:** regenerating random weights per benchmark cell makes throughput and
  data incomparable.

## D35 — Build-time git provenance

- **Status:** ACCEPTED (Phase 4)
- **Decision:** `recur64-runtime/build.rs` bakes `RECUR64_GIT_SHA` /
  `RECUR64_GIT_BRANCH`, appends `-dirty` when crates/manifests differ from HEAD,
  and watches refs and sources. Run metadata and lineage record the SHA, branch
  and seed.
- **Why:** Phase 2 always wrote `git_revision: None`; a run must name its source.

## D36 — CUDA NVRTC fail-fast

- **Status:** ACCEPTED (Phase 4)
- **Decision:** Every CUDA run path refuses to start when no NVRTC shared
  library is present on `PATH` or `CUDA_PATH\bin`. The check matches any
  `nvrtc*.dll` / `libnvrtc.so*` name (cudarc tries several versioned names).
- **Why:** without NVRTC the JIT can panic on a worker thread and leave a
  misleading checkpoint behind. Matching any version avoids refusing a valid
  user-space runtime over an exact-name mismatch.

## D37 - Crash-safe replay archival

- **Status:** ACCEPTED (implemented 2026-09-25)
- **Decision:** capacity enforcement runs in this order:
  1. Copy each shard to `archive/` (write `.tmp`, fsync through a writable
     handle, rename). An existing archive copy is reused only if it passes the
     checksum.
  2. Fsync the archive directory (Unix; NTFS journals metadata).
  3. Replace the manifest atomically (temp + fsync + rename), then fsync the
     directory.
  4. Only then remove the old active files.
  - A shard that fails the checksum is never archived.
  - Recovery removes an unreferenced active shard only when a verified archive
    copy exists. Archived data is never deleted.
- **Why:** the previous rename-then-rewrite order could leave the manifest
  pointing at moved shards after a power loss. This is required before any
  long run.
- **Test:** `capacity_archival_is_crash_safe_at_every_step` simulates a crash
  after copying (before the manifest) and a crash after the manifest (before
  removal), and checks that unarchived data is never deleted.
- **Found while testing:** on Windows, `sync_all` requires write access
  (`FlushFileBuffers`), so a file opened read-only failed with "Access is
  denied".

## D38 - Deadline semantics

- **Status:** ACCEPTED (complete for learner and evaluation, 2026-09-25).
- **Decision:**
  - A configured wall budget has a soft deadline: stop starting new work at a
    safe boundary and let in-flight steps finish.
  - The learner checks the deadline at update boundaries. Self-play
    collection checks it between games.
  - Every evaluation game scheduler (`play_indexed_until`: searched arenas,
    raw-vs-random, raw-vs-parent, the pilot's T0) checks it at game
    boundaries. Once it passes, no new evaluation game starts and in-flight
    games finish.
  - An incomplete evaluation is an explicit `EvalError::DeadlineExceeded`,
    never a partial result.
  - The pilot turns it into a held cycle: reason `evaluation_deadline`,
    status `budget_exhausted_during_eval`, a partial cycle report is written,
    and the run stops.
  - A budget overrun is recorded (`budget_overrun_secs`), never hidden.
- **Why:**
  - The Phase 3 pilot checked deadlines only between cycles and could exceed
    its nominal budget during a long evaluation phase.
  - A partial arena must never inform promotion.
- **Tests:**
  - `arena_past_deadline_is_an_explicit_incomplete_error` (sequential and
    threaded schedulers)
  - `evaluation_past_the_deadline_is_a_typed_incomplete_error` (pilot
    evaluation path)

## D39 — Replay freshness control

- **Status:** PROPOSED (Phase 5)
- **Decision:** Replace the single ambiguous `replay_reuse_target` with a
  `new_data_exposure_target` (how often each newly generated position is seen)
  plus a `history_mixture_fraction`. The Phase 4 sampler recency weighting is
  unchanged; only the measurement (`current_cycle_sample_fraction`,
  `mean_sample_age_cycles`) ships now.
- **Why:** `examples_consumed / new_positions inserted` near 2 does not prove
  the new data was seen twice. Measure first, then change the sampler behind its
  own experiment.

## D40 — Readout head v2 (near-uniform policy and neutral value at init)

- **Status:** ACCEPTED (Phase 4, owner-approved 2026-09-24)
- **Decision:**
  - A final RMSNorm sits before the policy and WDL heads.
  - The bilinear policy logits are scaled by `1/sqrt(policy_dim)`.
  - The WDL head is zero-initialized.
  - Versioning: `HEAD_VERSION = 2`, recorded in every checkpoint. Checkpoints
    without the field are head v1. A mismatch is refused on every load path,
    including `model_io::load`.
  - Applies identically to F10 and R10. Unique parameters become 9,805,672
    for both.
- **Why:**
  - A fresh F10 under head v1 had policy entropy 0.50 × uniform and mean
    |value| 0.245 (MEASURED).
  - PUCT with an uninformative value head reproduces the prior, so self-play
    distilled the arbitrary initialization. Search gain fell from 8 to 64 sims
    (MEASURED).
  - The raw residual stream made the head-input scale depend on the block
    layout, a potential F10-vs-R10 confound.
  - Head v2 measures 0.999 × uniform and |value| 0.000
    (`tests/t0_prior.rs`). A fresh R10 at R1/R2/R4 measures 1.000 × uniform
    and |value| 0.000, matching F10.
- **Expected zero-init consequence:** at optimizer step 0 the WDL head
  weights are zero. The first update trains the WDL head itself, while the
  WDL gradient into the trunk is zero on that first backward pass. This is
  intended, and is changed only if measured learning shows a harmful
  value-head delay. The promotion head keeps its default init: zero-init
  there broke the existing promotion-gradient test, and no promotion
  pathology has been measured.
- **Consequence:**
  - The v1 reference (`7d1493b4…`) and all Phase 3 checkpoints are head v1
    and are refused under v2.
  - The v1 P4.4 curve is kept as superseded evidence.
  - The P4.3 hardware schedule is kept, because it is hardware-only.

## D41 — Self-play exploration: root Dirichlet noise and argmax after ply 30

- **Status:** ACCEPTED (Phase 4, owner-approved 2026-09-24). This lifts the
  earlier deferral of Dirichlet exploration for the mainline self-play
  contract.
- **Decision:**
  - Self-play mixes `Dirichlet(alpha)` noise into the **root** priors:
    `prior' = (1-eps)·prior + eps·noise`. The mainline F10 values are the
    AlphaZero chess ones: `root_dirichlet_alpha = 0.3`,
    `root_dirichlet_epsilon = 0.25`.
  - Move selection samples at `temperature` until `argmax_after_ply`
    (mainline: 30), then plays the highest-visit move.
  - Arenas are noise-free and deterministic by contract.
  - All three fields are part of scientific identity (v4).
  - The noise is drawn from the project's deterministic RNG (D22).
- **Why:** nothing broke the prior → target → prior loop (D40), and sampling
  every ply at temperature 1.0 kept games noisy to the end.
  `argmax_after_ply` also existed as a config/identity field that self-play
  never read (a dead field); it is now implemented.

## D42 — Search gain is a learning-progress metric, not a T0 gate

- **Status:** ACCEPTED (Phase 4, owner amendment A2; post-hoc, recorded as
  such)
- **Decision:**
  - `recur64 search-gain` re-evaluates replay positions with the generating
    network and reports KL(target‖prior) and the argmax-change fraction.
  - These are measured per learning cycle against that cycle's snapshot.
  - They do not gate the budget selection on an untrained reference.
- **Why:**
  - On an untrained network, search cannot improve on the prior, so no budget
    can pass such a gate.
  - Visit-count quantization also inflates KL at low budgets.
  - The metric remains the right signal once the value head learns.
- **Amendment (Phase 4 addendum A1):** under D41 root noise, the offline
  statistic compares the visit target with the **raw** network policy, so it
  includes exploration noise as well as tree-search movement.
  - It is named **`network_to_target_divergence`**. Historical JSON field
    names are kept for comparability.
  - The exact split is measured during self-play from the priors PUCT
    actually used (`root_search`): network → noisy root prior (noise alone),
    and noisy root prior → visit target (search movement after noise). It is
    aggregated before serialization, so Replay V1 is unchanged.
  - Noisy → target is the cleaner search-contribution signal. Neither metric
    is monotone by construction, and neither is a smoke gate yet.

## D43 — Inference-only commands evaluate on the inner backend

- **Status:** ACCEPTED (Phase 4)
- **Decision:** Inference-only paths (`eval-policy`, arena, pilot owners,
  sweep, search-gain) load models on `B::InnerBackend`, never on the
  autodiff backend.
- **Why:** `eval-policy` on `Autodiff<Cuda>` drove the 16 GB device to
  16,005 MiB and grew host RSS by 1.5 GB in about a minute, because every
  forward recorded graph state that no backward pass consumed (MEASURED).
  After the fix it held a flat 485 MiB.

## D44 - Inference owners release their thread's device memory on shutdown

- **Status:** ACCEPTED (Phase 4, P4.4L)
- **Decision:** `BatchedModel` calls `B::memory_cleanup(device)` in `Drop`.
  `Drop` runs on the owner thread, so it releases that thread's CubeCL stream
  memory pool.
- **Why:**
  - CubeCL 0.10 keys device streams and their memory pools by OS thread (up
    to 128 streams). Each `InferenceOwner` runs on a fresh thread that exits
    at shutdown, so its pool was orphaned.
  - MEASURED: VRAM grew 453 -> 10,459 MiB over 32 owner lifecycles, with
    stable latency and no errors.
  - After the fix, the same probe plateaus at about 0.9-1.0 GB.
- **Consequence:**
  - Long pilots no longer accumulate device memory per cycle.
  - Reusing persistent owner threads remains a possible later optimization,
    to avoid re-warming pools; it is not needed for correctness.
  - Owner residency (at most 2 resident owners) is a separate peak-memory
    item, scheduled after the smoke.

## D45 - Searched-arena exploration contract

- **Status:** ACCEPTED (2026-09-25; owner-approved Option A, selected by the
  pre-registered rule)
- **Decision:**
  - Searched arenas sample from visit counts for the first 30 plies after
    the opening (`arena_sample_plies = 30`).
  - They apply root Dirichlet noise to every move (`arena_root_dirichlet_epsilon
    = 0.25`, alpha as in self-play), with paired colours and seeded games.
  - The defaults (none / 0) reproduce the original deterministic arena, and
    the fields enter the scientific identity only when set, so earlier
    hashes are unchanged.
- **Why:**
  - The deterministic, noise-free arena was 75% threefold between
    near-identical networks, which starved conservative-v2 (3-5 decisive of
    32; both smoke cycles held).
  - Measured on the same model pair: V0 had 3 decisive and 24 threefold, V1
    (sampling only) had 8 and 19, V2 had 24 and 0.
- **Consequence:**
  - Arena scores have wider intervals (±0.15 at 32 games), so promotion needs
    a clear margin.
  - Arena games no longer measure noise-free argmax play. Both sides get
    identical exploration, so the comparison stays symmetric.

## D46 - At most two resident models during candidate evaluation

- **Status:** ACCEPTED (2026-09-25, owner-approved post-smoke item)
- **Decision:** `evaluate_candidate` keeps the candidate resident and runs
  two phases.
  - **Phase A:** parent + candidate play the searched parent arena, raw vs
    random and raw vs parent. The parent is then shut down.
  - **Phase B:** only when reference != parent, the reference is loaded for
    the longitudinal arena.
  - When parent == reference, no third model is loaded and the parent arena
    is reused (labelled).
- **Why:**
  - Three models were resident even when the third was identical to the
    parent. After D44 this no longer leaked memory; it only wasted it.
  - Each match is independent and deterministic given its seed and inputs, so
    the schedule does not change any result.
- **Test:** `two_owner_evaluation_matches_the_three_owner_sequence` checks
  identical results against the original three-owner sequence, both with
  parent == reference and with parent != reference.

## D47 - Multi-leaf PUCT with virtual loss (throughput)

- **Status:** ACCEPTED at K = 2 for the mainline F10 contract (owner
  decision 2026-09-25, after measurement).
  - The code default stays K = 1, which reproduces every earlier identity.
  - Measured on the same seeds: K = 2 gave +83% trainable positions/s
    (12.4 to 22.8), and K = 4 gave +115%, with unchanged data health.
  - K = 2 is the pre-registered pick (the smallest K clearing +10% with
    healthy data).
- **Decision:**
  - Each search round selects up to K leaves. Every edge on a selected path
    gets a provisional visit and a virtual loss (w -= 1), so later selections
    in the round prefer other lines.
  - All K leaves go to the evaluator as one `evaluate_many` submission. The
    batcher queues all of them before waiting, and the arena router splits
    them by side. They are then expanded and backed up, and each virtual visit
    becomes the real visit with the virtual loss removed.
  - An edge that is visited but has no child can only be a leaf pending in the
    same round; hitting one ends the round (collision).
  - The traversal budget is exact.
  - K = 1 runs the original recursive search unchanged.
  - K > 1 enters the scientific identity (`search_execution`) only when
    enabled, so every earlier identity stays reproducible.
- **Why:**
  - Each search thread had one evaluation in flight, so batches were capped
    by the number of games.
  - More OS threads oversubscribe the 24 cores (P4.3).
  - The forward is launch-bound (~13-15 ms almost independent of batch
    size), so larger batches should raise eval/s substantially.
- **Tests:**
  - `multi_leaf_search_keeps_budget_batches_and_clears_virtual_loss`: exact
    budget; batched submissions of at most K; all virtual loss removed; one
    evaluation per non-terminal node.
  - `multi_leaf_search_still_prefers_mate_in_one`.
  - `evaluate_many_shares_a_batch_and_answers_in_order`.
  - The pre-D47 smoke hash is still reproduced.

## D48 - Continuous trainer across held cycles

- **Status:** ACCEPTED (owner decision 2026-09-25).
  - Config: `trainer_policy = "continuous"`.
  - The default `discard_held` keeps D31, and the field enters the scientific
    identity only when set to continuous.
- **Decision:**
  - The learner trains each cycle from its own previous state
    (`checkpoints/trainer`: weights plus Adam state), whether or not the
    previous candidate was promoted.
  - The optimizer step and the LR schedule advance continuously, and the
    trajectory check follows the trainer's step.
  - Conservative-v2 promotion still decides which network generates
    self-play and serves as the arena parent. On promotion, the accepted
    step becomes the trainer's step.
- **Why:**
  - Under D31 a held candidate was discarded, and every cycle retrained from
    the last accepted model.
  - With about 40-90 updates per cycle, a single cycle rarely beats its
    parent. The D45 arena showed the 39-update candidate at exactly 0.500
    over 24 decisive games, so nothing could ever accumulate.
  - AlphaGo Zero separates the continuously trained optimizer from the gated
    self-play generator in the same way.
- **Test:** `continuous_trainer_carries_learning_across_held_cycles`. With
  every cycle forced to hold, cycle 1 starts at cycle 0's step, the parent
  and the accepted step stay at the reference, and the trainer state
  persists.

## D49 - Pilot health stops

- **Status:** ACCEPTED (2026-09-25)
- **Decision:** the pilot checks `[health_stops]` at every cycle boundary,
  after the cycle report has been written. It stops, with status
  `stopped_health: <reason>`, when any of these hold:
  - the self-play draw share reaches `draw_share_two_cycles` in two
    consecutive cycles;
  - (threefold + fifty-move) / games reaches `threefold_fifty` in any cycle;
  - truncated / games reaches `truncation` in any cycle.
  - Every check is off by default.
  - These are execution bounds, excluded from the scientific identity
    (tested).
- **Why:**
  - Smoke v2's third cycle raised the self-play draw share from 0.25 to 0.73
    once a trained value head guided search.
  - A longer run must not silently spend hours inside a draw attractor. It
    has to stop with the evidence recorded.
- **Test:** `health_stops_trigger_on_the_preregistered_conditions`.

## D50 - MCTS-solver (proven-result propagation)

- **Status:** IMPLEMENTED, NOT ADOPTED (2026-09-29). Stage 1: no conversion
  gain (every probe pair within one game; the pre-registered rule fails on both
  heavy pairs). It stays available, off by default.
- **Decision:** `search_solver = true` enables an MCTS-solver in self-play
  and arena search (`mcts_solver_v1`):
  - Proofs come only from the rules profile's terminals, never from the
    network. The tree is path-dependent, so repetition draws are exact.
  - A node is a proven win when some move reaches a proven loss for the
    opponent. It is proven once every move is proven: a draw if any move
    draws, otherwise a loss.
  - A proven node is not expanded further. Traversals reaching it back up
    its exact value, as for a terminal.
  - Selection always takes the shortest proven win and never a proven loss
    while an alternative exists.
  - Self-play and arena move choice play a proven root win (the shortest)
    regardless of temperature, and never sample a proven losing move while an
    alternative exists.
  - The default `false` is the original search, unchanged (tested). The
    identity records the solver only when it is enabled.
- **Why:** checkmate is the only signal in the system. At 64 sims a found
  mate is still averaged with network values and diluted by root noise and
  sampling, so near-horizon mates are missed. The solver makes every found
  forced result exact and decisive.
- **Limit (INFERRED):** losing the queen in K+Q vs K reaches K vs K, a
  terminal *draw*. The solver values that exactly at 0, which is what the
  network already believes of the position with the queen. The solver
  therefore cannot by itself stop material being thrown away; only a value
  head that knows material wins can. That is D51's job.
- **Tests:**
  - puct: `solver_proves_a_losing_move_and_stops_choosing_it`,
    `solver_proves_a_win_and_concentrates_visits_on_it`,
    `solver_proves_draws_and_losses_when_every_move_is_proven`
  - game_tree: `solver_proves_mate_in_one` (K = 1 and 4),
    `solver_proves_kqk_mate_in_two`
  - play: `solver_always_plays_a_found_mate`,
    `solver_avoids_proven_losses_and_is_inert_when_off`
  - config: `search_solver_is_a_new_identity_only_when_enabled`

## D51 - Endgame curriculum (generated won-material starts)

- **Status:** IMPLEMENTED; stage 2 **NO-GO** (2026-09-29). All of P1-P3
  fail, and the trained network converts heavy endgames worse (18 of 64,
  against 36 untrained). The curriculum dose was 6-10% of positions and
  mostly drawn. It stays available, off by default; see PHASE4_RESULTS for
  the analysis.
- **Decision:** `[endgame_curriculum] fraction, families` starts that share
  of self-play games from a generated endgame (`endgame_curriculum_v1`):
  - **Families:** `K<pieces>vK<pieces>`, stronger side first (e.g. `KQvK`,
    `KRRvK`, `KRPvKP`). The stronger side needs a queen, rook or pawn, and
    more material.
  - **Selection:** exactly `floor(n * fraction)` of the first n games by
    global game id, spread evenly.
  - **Generation:** positions are uniform random placements, deterministic
    from the run seed and game id. Both colours and both sides to move occur.
  - **Rejected placements:**
    - adjacent kings
    - pawns on the first or last rank
    - illegal positions (the side not to move in check)
    - terminal positions
    - the side to move in check
    - any capture available
  - **Unchanged:** moves, search targets and outcome labels all come from
    the network's own play. There is no tablebase, engine label, material
    reward, contempt or adjudication, and a drawn won-material game is
    labelled a draw.
  - **Scope:** arenas are unaffected, and `start_fen` cannot be combined
    with the curriculum.
  - **Metrics:** self-play reports `standard_start` and `curriculum` subsets
    (with stronger- and weaker-side wins). D49 health stops read the
    standard-start subset, and `draw-report` reports other starts
    separately.
- **Why:** P4.6 self-play almost never mates (1-6 of 64 K+Q vs K games), so
  won endgames are labelled draws. Games that start in simplified won
  positions put mates within reach of 64-sim search, especially with D50,
  and give the value head outcome-labelled evidence that material converts.
- **Risk (pre-registered):** if the network cannot convert even the
  simplified starts, the curriculum only adds draws. Stage 1 measures
  conversion per family before any training run.
- **Tests:**
  - curriculum: `families_parse_and_invalid_ones_are_refused`,
    `curriculum_games_are_an_exact_even_share`,
    `generated_positions_are_legal_quiet_decisive_and_reproducible`
  - coordinator:
    `curriculum_games_start_from_generated_endgames_and_are_split`
  - config:
    `endgame_curriculum_is_a_validated_new_identity_only_when_enabled`

## D52 - Pinned build-time CUDA version and a behavioral device check

- **Status:** ACCEPTED (2026-09-29; root-cause fix for an aborted stage 1
  run)
- **Found:**
  - A release build from a shell without the CUDA toolkit on PATH made
    cudarc (0.19.9, `cuda-version-from-build-system` via CubeCL) fall back
    to "latest" (CUDA 13.3).
  - The binary then searched for CUDA 13 NVRTC names. It could not load the
    pinned user-space 12.9.1 runtime (`nvrtc64_120_0.dll`) and panicked on
    the device thread in a loop.
  - The existing guard only checked that *some* `nvrtc*` file is on PATH,
    so it passed.
  - The run was stopped at once and produced no results. No earlier log
    shows this failure: every earlier GPU run was built with the CUDA
    environment set.
- **Decision:**
  1. `.cargo/config.toml` sets `CUDARC_CUDA_VERSION = "12090"`, so every
     build targets the pinned CUDA 12.9.1 runtime (D3) regardless of the
     shell.
  2. `model_io::verify_device` runs elementwise, reduction and matmul
     kernels with known results on the device, on a helper thread with a
     timeout. Every model build and load goes through it. A panic, a hang
     or a wrong result is a visible error, never a silent run.
- **Why:** AGENTS.md forbids a device claim unless the graph actually ran,
  and forbids silent failure. A file-name check cannot prove that kernels
  run; a computation with a known answer can.
- **Tests:** `device_check_passes_on_a_working_backend` (CPU). GPU: a build
  deliberately pinned to CUDA 13.3 must refuse, and the 12.9 build must
  pass (recorded in PHASE4_RESULTS).

## D53 - Throughput pass: owner pool, 48/96 schedule, flattened linears

- **Status:** ACCEPTED (2026-09-29). Execution only: no change to the
  scientific identity, and results are the same.
- **Decision:**
  - **T2:** self-play uses `inference_owners = 2`, two owner threads on one
    queue, each with its own weights copy and device stream.
  - **T3:** the self-play schedule is 48 concurrent games with batch cap 96.
  - **T4:** every rank-3 `Linear` runs as one 2-D GEMM over `b * 64` rows
    (`linear_rows`). This is bit-exact with the old code.
- **Evidence:**
  - T2 1.10x, T3 1.10x, T4 1.094x self-play and 1.20x training.
  - Cumulative self-play: 22.8 -> 31.5 trainable pos/s. Games identical.
  - T4 missed its pre-registered self-play bar by 0.6% and is kept by owner
    decision.
- **Not adopted:**
  - Burn fusion (T1, 20-40% slower).
  - Autotune (T1, below the bar, and it cannot guarantee FP32).
  - TF32 (T5): the tensor-core kernels never win autotune on this model, so
    TF32 is not achieved. The `tf32` mode and its refusal contract remain,
    tested.

## D54 - Arena players search their own trees; no hidden non-finite output

- **Status:** ACCEPTED (2026-09-29). Ported from the HP integration branch
  (its D54 and core review; `docs/HP_BRANCH_COMPARISON.md`) and verified on
  mainline code.
- **Found (mainline has the same code):**
  - `run_arena` passed a `SideRouter` into `play_game_from` as the search
    evaluator, so every tree node went to the network of that node's side to
    move.
  - Each player's search therefore evaluated half its nodes with the
    opponent's network.
  - This pulls arena scores toward 0.5. It affects every mainline searched
    arena since Phase 3, D45 included. Self-vs-self results are unaffected.
- **Decision:**
  1. `arena_tree_policy = "root_player_v1"`: each player searches its own
     tree with its own network (`play_game_per_side`), the AlphaZero
     evaluation contract.
     - The default `per_node_side_v1` reproduces every earlier identity.
     - Any other value enters the evaluation identity.
     - New runs use `root_player_v1`.
     - Earlier arena scores and promotions are **mixed-tree measurements**.
       They are labelled as such, not invalidated.
  2. `evaluate_batch` refuses non-finite or zero policy mass and non-finite
     WDL. Before, it fell back to a uniform policy and a value of 0: a
     silent fallback.
  3. The inference owner counts `completed`/`errors` before replying (a
     metrics race).
- **Tests:**
  - `per_side_play_gives_each_player_its_own_tree`: the old routing sends a
    network only its own colour's nodes; per-side play gives each network
    both parities of its own tree. With identical networks the games are
    identical.
  - `arena_tree_policy_enters_the_identity_only_when_changed`.

## D55 - Near-mate curriculum feasibility experiment (`nearmate_feasibility_v1`)

- **Status:** EXPERIMENT / data-quality only (2026-11-29). This does not
  change D51, the Phase 4 defaults, or any scientific setting.
- **Found (D51 context):** D51's uniformly generated won-material starts did
  not contain enough useful positions, and the stage 2 pilot was NO-GO.
  K+Q/K+R vs K conversion stayed at 1-2 of 64 in the target probes even
  though the positions had decisive material.
- **Decision:** add a separate experiment, not a curriculum default:
  - `recur64 near-mate` generates K+Q vs K and K+R vs K positions with the
    strong side to move, rejects illegal/terminal positions, and keeps only
    positions for which an exact adversarial minimax proves a forced mate
    within a small ply bound (default 7 plies, searched at 1/3/5/7).
  - The generator is an explicit edge-biased proposal (`edge_biased_v1`).
    Acceptance rates therefore describe the proposal, not chess-wide
    prevalence. An optional small uniform probe reports prevalence
    separately and never contributes to the accepted set.
  - Verification is `exhaustive_minimax_v1`: attacker nodes need one forcing
    move, defender nodes need every move to lose, checkmate wins, and
    stalemate/insufficient material/every other draw fails. Threefold is
    tracked along the line; the 50-move rule cannot bind at the chosen bound
    from halfmove clock 0.
  - Splits are deterministic: canonical keys take the minimum over the 8
    board symmetries after mapping the strong side to White, and SHA-256
    ranks assign held-out/train. Exact duplicates and obvious symmetry
    equivalents cannot cross the split.
  - No tablebase, engine label, material reward, adjudication, training or
    strength claim is involved.
- **Why:** this directly tests the data-quality precondition for the
  proposed reverse curriculum before spending compute on another pilot.
  It is a different identity from D51 and does not inherit its NO-GO result.
- **Evidence:** `docs/evidence/phase4/nearmate/` (config, identity,
  positions, summary, baseline and CUDA notes) and the experiment report.
- **Tests:** runtime unit tests for legal/illegal positions, mate vs
  stalemate, a known forced mate and a legal escape, insufficient material,
  deterministic generation, symmetry/split leakage, attempt/time limits,
  and empty results; CLI tests for train-only baseline selection and the
  missing-checkpoint refusal (no random fallback).

## D56 - Configured start-FEN sets and the near-mate reverse-curriculum pilot

- **Status:** EXPERIMENT (2026-11-29); pre-registered screening result **GO
  for a larger pilot**. Does not change D51 or any default.
- **Decision:** add an optional `start_fens` list plus
  `start_fens_fraction` to `RunConfig` (identity `start_fens_v1`):
  - games cycle through the list deterministically by global game id;
  - the list cannot be combined with `start_fen` or
    `endgame_curriculum`;
  - each FEN is parsed and terminal starts are refused;
  - the ordered list digest, count and fraction enter the scientific identity;
  - replay identity records the digest/count/fraction;
  - start-subset metrics treat configured-set games as curriculum.
- **Why:** the verified near-mate set needed to be usable as self-play starts
  without changing the D51 generator, and the treatment/control comparison had
  to be identifiable and reproducible.
- **Pilot (pre-registered before the run):**
  - Treatment: 100% of games from the 48 verified near-mate train FENs.
  - Control: 100% from D51 `endgame_curriculum_v1` KQvK/KRvK.
  - Same frozen Micro step-0 reference `7556657b...`, seed `20261129`,
    16 sims/move, argmax from ply 0, root noise 0, solver off, 64-ply cap,
    2 cycles x 16 games, 16 updates/cycle cap.
- **Result:** treatment **11/32 decisive** (all 11 stronger-side checkmates,
  mean 7.69 plies) versus control **0/32** (32 draws, mean 17.16 plies). Both
  replays audit clean with zero inference errors. The pre-registered rule
  (both decisive and conversion shares at least +0.20 absolute) passes;
  **GO for a larger pilot**.
- **Caveats:** the control includes both sides to move and much harder random
  starts, so the near-mate filter is confounded with the first-move advantage.
  The control under-used its larger position volume at the fixed update cap.
  No promotion occurred and the Micro arena was uninformative; this is not a
  strength or training-improvement claim.
- **Tests:** `start_fens_is_a_validated_new_identity_only_when_enabled`,
  `start_fens_games_start_from_the_configured_set_and_are_split`,
  `nearmate_pilot_configs_are_valid_and_matched`; full workspace gate
  (249 passed, 0 failed, 1 ignored).
- **Evidence:** `docs/evidence/phase4/nearmate/pilot/` including the
  pre-registration, per-cycle reports, replay audits, draw reports and the
  independent start-set audit.

## D57 - Matched strong-side near-mate control, fixed update budget, pilot 2

- **Status:** EXPERIMENT (2026-11-29); data-quality **GO for a larger training
  run**, with no held-out conversion gain at this scale. Does not change D51 or
  any default.
- **Decision:**
  - Add a matched control generator (`nearmate_random_control_v1`): uniform
    random legal KQ/KR positions with the strong side to move that are not
    forced mates within 7 plies. It fixes material, family and side to move,
    removing pilot 1's first-move confound.
  - Add `fixed_updates_per_cycle` (new identity only when enabled) so arms with
    different position counts can consume the same training-example budget.
    It is capped by `max_updates`; `None` keeps the reuse-target plan.
  - Add `--split train|held_out|all` to `near-mate-baseline` for held-out
    evaluation of candidates.
- **Pilot 2 (pre-registered; treatment vs matched control):**
  - 48 verified near-mate train FENs vs 48 matched random strong-side FENs.
  - Same frozen Micro step-0 reference `7556657b...`, seed `20261130`,
    16 sims, argmax from ply 0, no root noise, solver off, 64-ply cap,
    3 cycles x 32 games, 64 updates/cycle (192 per arm; 1,024 examples/cycle).
- **Result:** treatment **31/96 decisive** (all stronger-side checkmates) vs
  control **0/96** (96 draws: 15 insufficient, 81 threefold). Both shares are
  **+0.32292 absolute** (required +0.15), both replays audit clean, zero
  inference errors. Data-quality screen passes.
- **Held-out (descriptive):** treatment candidate **2/16**, control candidate
  **3/16**, shared reference **2/16** on the 16 held-out near-mate positions at
  16 sims. No candidate converted a held-out mate-in-5/7. The treatment did not
  beat control/reference; this is **no evidence of improved conversion**.
- **Calibration:** the first execution had the same self-play metrics but 97
  vs 181 updates; it is retained under `pilot2/calibration/` and is not the
  verdict. The amendment and fixed budget were written before the rerun.
- **Caveats:** the treatment is edge-biased near-mate; the control is uniform
  random with matched material/family/side-to-move but different geometry. No
  promotion occurred, the Micro arena was uninformative, and self-play still
  used the frozen reference. Micro 16-sim CPU is not comparable to F10 64-sim
  CUDA.
- **Tests:** `fixed_updates_per_cycle_forces_the_plan_and_is_a_new_identity`,
  `nearmate_pilot2_configs_are_matched_and_distinct`,
  `random_control_is_legal_strong_to_move_and_not_near_mate`,
  `random_control_is_deterministic`,
  `baseline_selection_can_use_the_held_out_split`; full workspace gate
  (254 passed, 0 failed, 1 ignored).
- **Evidence:** `docs/evidence/phase4/nearmate/pilot2/` including the
  pre-registration, amendment, independent control audit, start audit,
  per-cycle reports, held-out evaluations and calibration.

## D58 - Staged closed-loop near-mate pilot: data GO, held-out NO-GO

- **Status:** EXPERIMENT (2026-11-29). The data-quality screen passes; the
  held-out conversion screen fails. **Do not scale this design.**
- **Decision:**
  - Add `start_fens_stages`: stage-specific fixed starts selected by pilot
    cycle, with the sum of stage cycles equal to `cycles` (new identity
    `start_fens_stages_v1`).
  - Add `snapshot_policy = "always_candidate"`: each candidate generates the
    next cycle's self-play even when the arena is uninformative. It is
    experimental, opt-in, and recorded in the identity; it is not a mainline
    default.
  - Both are used only by the pilot 3 experiment configs.
- **Pilot 3:** 384 near-mate train positions (52 mate-in-1; 182 <=3; 384 all),
  8 cycles x 64 games, 64 updates/cycle, staged advancement, always-candidate
  loop. Matched control: 384 random strong-side KQ/KR starts, not mate <=7,
  same loop/budget. Mathematical/frozen reference `7556657b...`, seed
  `20261201`.
- **Data-quality result:** treatment **159/512** decisive (31.05%) vs control
  **0/512**; +0.31055 on both shares, clean audits, 0 errors. **GO.**
- **Held-out result (128 positions, 16 sims):** reference **29/128** (22.66%),
  treatment final **13/128** (10.16%), control final **14/128** (10.94%),
  treatment best snapshot 13. The held-out GO fails; the frozen reference is
  the best model. Treatment conversion collapsed by cycle: 61, 35, 18, 14, 15,
  9, 1, 6 of 64.
- **Why:** early-stage data was narrow and reused 7.82x; the candidate
  memorized the 52 starts (61/64) but converted 7/18 held-out mate-in-1. The
  fixed stage clock advanced before competence stabilized; later cycles
  under-used their larger position volume at the fixed 1,024-example budget;
  forced candidate self-play compounded draw drift. No candidate converted
  more than 1/37 mate-in-5 or any mate-in-7.
- **Next:** conversion-gated, diverse, adaptive curriculum. Use a separate
  validation split for gates; generate many more unique starts; size the
  update budget to unique positions; advance stages only when validation
  conversion is stable. If Micro still fails, move to F10/CUDA. Do not run the
  current design longer.
- **Tests:** `start_fens_stages_are_validated_and_new_identity`,
  `always_candidate_snapshot_is_a_new_identity_only_when_enabled`,
  `staged_start_fens_select_by_cycle`,
  `nearmate_pilot3_configs_are_valid_and_matched`; full workspace gate
  (258 passed, 0 failed, 1 ignored).
- **Evidence:** `docs/evidence/phase4/nearmate/pilot3/`.

## D59 - Reference-gated diverse near-mate pilot: PARTIAL, Micro ceiling

- **Status:** EXPERIMENT (2026-11-29). The reference-gated loop preserves
  held-out conversion but does not meaningfully improve it. **Do not scale the
  Micro near-mate curriculum further.**
- **Decision:**
  - The frozen reference generates all self-play; the candidate only trains.
    `snapshot_policy = "frozenreference"` (already existed) is the safe gate.
  - Every cycle's candidate is copied to `checkpoints/candidate-NNN`
    (execution only) so validation can select the best cycle.
  - Use a reuse-target data budget (`replay_reuse_target = 2.0`), not a fixed
    example count, so short mate-in-1 games get fewer updates.
  - Canonically filter all stage/validation sets against the untouched final
    test; validation 120, final test 128.
- **Pilot 4:** 8 cycles x 64 games, frozen Micro reference `7556657b...`,
  stages 134 mate-in-1 / 314 mate-in-3 / 345 all, 16 sims, Micro width 192,
  seed `20261206`.
- **Data quality:** 209/512 decisive (40.82%), all stronger-side wins; clean
  audits, 0 inference errors.
- **Validation:** reference 16/120; candidates 18, 17, 12, 17, 13, 11, 13, 13.
  `candidate-000` (cycle 0) selected.
- **Final test:** selected **30/128** vs reference **29/128** vs pilot-3
  control final **14/128**. The +10-point GO (42/128) fails; the
  `≥ reference` / `≥ control + 10` partial rule passes. **PARTIAL.**
- **Interpretation:** Reference-gated data is safe; candidate-generated
  self-play without a conversion gate is not. The Micro model matches the
  reference on mate-in-1/3/5 and cannot improve the deeper bands. The best
  candidate is the first cycle after 23 updates; later mate-in-3/all training
  degrades validation and final-test conversion. The +1 final game is noise
  (25 truncated vs reference 3; 19 within-bound wins vs 24).
- **Next:** stop scaling Micro near-mate training. If the line continues, move
  to F10/CUDA with the same reference-gated, validation-selected design and a
  validation/test split. Keep the 120/128 split.
- **Tests:** `nearmate_pilot4_config_is_valid_and_reference_gated`; full
  workspace gate (260 passed, 0 failed, 1 ignored).
- **Evidence:** `docs/evidence/phase4/nearmate/pilot4/`.

## D60 - F10/CUDA near-mate replication: NO-GO; capacity is not the bottleneck

- **Status:** EXPERIMENT (2026-11-30). F10/CUDA path **PASS**; training result
  **NO-GO**. Do not run this exact design longer.
- **Decision:**
  - Replicate pilot 4 on F10 (9.8M params) and CUDA, with the same 134/314/345
    stages, 120/128 validation/test split, reference-gated self-play, and
    16-sim contract.
  - The F10 step-0 reference `e581369e...` generates all self-play; the
    candidate only trains. Per-cycle candidates are saved for validation.
- **CUDA path:** F10 `cuda-smoke` PASS; pilot peak VRAM ~1.15 GiB, GPU
  utilization 90-100%, 67 C, 512 games in 5m24s, clean audit, 0 inference
  errors. The pilot NVRTC guard requires `CUDA_PATH/lib` on `PATH`; without it
  the run refuses rather than silently falling back.
- **Data quality:** 226/512 decisive (44.14%), all stronger-side wins.
- **Held-out:** F10 reference **32/128**; selected candidate-004 **21/128**;
  Micro reference 29/128; Micro selected 30/128; pilot-3 control 14/128.
  Validation: reference 20/120, best candidate 19/120. No candidate beat the
  reference; the selection rule nevertheless chose the best candidate. The
  correct gate must allow keeping the reference.
- **Why:** The F10 reference already validates below the reference after 46
  updates; 3e-4 LR and ~7k positions overfit/degrade. F10 capacity does not fix
  the training recipe. The selected candidate loses mate-in-1/3 conversion and
  produces 51 truncated and 44 insufficient-material games.
- **Next:** bounded F10 LR/dose sweep (3e-5, 7.5e-5, 1.5e-4; 1-2 cycles; 16-32
  games/cycle; reference selectable). If no candidate beats the reference on
  validation, keep the reference and stop the near-mate training line.
- **Tests:** `f10_nearmate_pilot5_config_is_valid`; full workspace gate
  (260 passed, 0 failed, 1 ignored).
- **Evidence:** `docs/evidence/phase4/nearmate/pilot5/`.

## D61 - F10 LR/dose sweep and low-dose scaling: NO-GO; close the near-mate training line

- **Status:** EXPERIMENT (2026-11-30). **The near-mate training line is
  closed.** The verified data is retained; the learner cannot improve the F10
  reference with this design.
- **Sweep:** six F10/CUDA arms, reference-gated self-play, 3 cycles x 32 games,
  stages 1/1/1, max updates 8/16, LR 3e-5/7.5e-5/1.5e-4.
  - Validation (120): reference **20**; LR 3e-5/u8 **21**; all others 11-16.
  - The only above-reference arm (3e-5/u8) final test **31/128** vs reference
    **32/128**: preservation/tie, not improvement.
- **Low-dose scaling:** the safe 3e-5/u8 recipe at 8 cycles x 64 games (64
  updates total) validated **11/120** vs reference 20/120. Per the addendum,
  no final test was run.
- **Data:** reference-generated; 226/512 decisive (44.14%) in the full run;
  clean audits, 0 inference errors. F10 GPU path: ~1.15 GiB VRAM, 90-100%
  utilization.
- **Conclusion:** the data premise is valid; the learner damages the reference
  at every tested dose. The safe corner (3e-5, 8 updates/cycle, 3 cycles) only
  ties it and does not scale. More LR/dose tuning or more of the same data is
  not justified.
- **Next:** close the line. A future revisit needs a different objective/data
  pipeline (e.g., conversion-aware validation-selected objective, only-won
  labels, or a different learner), not another run of this recipe. F10
  reference remains the best model: 32/128.
- **Tests:** `f10_nearmate_sweep_configs_are_valid`,
  `f10_nearmate_lowdose_config_is_valid`; full workspace gate
  (262 passed, 0 failed, 1 ignored).
- **Evidence:** `docs/evidence/phase4/nearmate/pilot6/`.

## Rejected / deferred

- **tch-rs**, **Candle**: deferred fallbacks (see `ARCHITECTURE.md`).
- **0.22.0-pre.x Burn**: deferred until a stable release or a demonstrated need.
- **Docker, Python trainer, custom CUDA kernels**: rejected.
