//! Phase 2/3 run configuration. Every run records its fully resolved config.

use serde::{Deserialize, Serialize};

/// Stable contract for deriving a self-play game's RNG seed from its global
/// game id. This belongs in scientific identity because changing it changes
/// every generated trajectory after the first cycle.
pub const SELFPLAY_SEED_POLICY: &str = "base_seed_plus_global_game_id_v1";

/// Identity of a fixed, configured self-play start set (e.g. the verified
/// near-mate train positions). A new identity only when enabled.
pub const START_FENS_VERSION: &str = "start_fens_v1";

/// Identity of a staged fixed start set for a reverse curriculum. Stage k is
/// selected by the pilot cycle; a new identity only when enabled.
pub const START_FENS_STAGES_VERSION: &str = "start_fens_stages_v1";

/// One stage of a fixed-start reverse curriculum.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StartFensStage {
    /// Pilot cycles covered by this stage.
    pub cycles: u32,
    /// Start FENs for those cycles.
    pub fens: Vec<String>,
}

use recur64_model::config::{DeviceKind, ModelConfig, Precision};

fn default_recurrence() -> usize {
    1
}
fn default_simulations() -> u32 {
    16
}
fn default_c_puct() -> f32 {
    1.0
}
fn default_temperature() -> f32 {
    1.0
}
fn default_active_games() -> u32 {
    32
}
fn default_cpu_workers() -> usize {
    8
}
fn default_ply_cap() -> u32 {
    256
}
fn default_max_batch() -> usize {
    32
}
fn default_batch_timeout_us() -> u64 {
    500
}
fn default_shard_max_games() -> usize {
    256
}
fn default_train_batch() -> usize {
    32
}
fn default_max_updates() -> usize {
    10
}
fn default_lr() -> f64 {
    3e-4
}
fn default_arena_games() -> u32 {
    4
}
fn default_budget_minutes() -> u64 {
    10
}
fn default_precision() -> String {
    "fp32".to_string()
}
fn default_device() -> String {
    "cpu".to_string()
}
fn default_seed() -> u64 {
    1
}
fn default_start_fens_fraction() -> f64 {
    1.0
}
fn default_cycles() -> u32 {
    1
}
fn default_replay_max_positions() -> u64 {
    100_000
}
fn default_replay_reuse_target() -> f64 {
    2.0
}
fn default_accumulation_steps() -> usize {
    4
}
fn default_min_decisive_games() -> u32 {
    4
}
fn default_root_dirichlet_alpha() -> f32 {
    0.3
}
fn default_inference_owners() -> usize {
    1
}

fn default_leaves_in_flight() -> u32 {
    1
}

/// Version of the conservative promotion rule implemented in `pilot.rs`. Part
/// of the scientific identity; bump it whenever the rule changes.
pub const PROMOTION_RULE_VERSION: &str = "conservative-v2:audit_ok,inference_errors=0,updates>0,finite_metrics,achieved_reuse>=0.8*target,decisive>=min_decisive,parent_score>0.5,parent_score>=floor";

/// How the self-play snapshot is chosen between cycles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum SnapshotPolicy {
    /// The candidate becomes the next self-play snapshot only if all health
    /// gates pass and the arena score is not below `promotion_score_floor`.
    #[default]
    Conservative,
    /// Always keep the initial reference as the self-play snapshot.
    FrozenReference,
    /// Experimental: use each cycle's candidate as the next self-play
    /// snapshot even when the arena is uninformative. The arena and health
    /// gates are still recorded, but they do not gate the snapshot. This is a
    /// new identity and is not a mainline default.
    #[serde(rename = "always_candidate")]
    AlwaysCandidate,
}

/// What happens to the learner state when a candidate is held (D48).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum TrainerPolicy {
    /// D31: a held candidate is discarded; the next cycle trains again from
    /// the last promoted snapshot's weights and optimizer state.
    #[default]
    DiscardHeld,
    /// AlphaGo Zero style: the learner keeps its weights and optimizer state
    /// across cycles whether or not the candidate is promoted. Promotion only
    /// decides which network generates self-play and is the arena parent.
    Continuous,
}

/// The D50 MCTS-solver contract recorded in the identity when enabled:
/// terminal-only proofs, win if any move wins, proven once all moves are
/// proven (draw if any draws), shortest win / longest loss.
pub const SEARCH_SOLVER_VERSION: &str = "mcts_solver_v1";

/// Self-play health thresholds that stop a pilot at a cycle boundary (D49).
/// `None` disables a check. These bound execution; they never change what a
/// cycle does, so they are excluded from the scientific identity.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
pub struct HealthStops {
    /// Stop when the self-play draw share reaches this in two consecutive
    /// cycles.
    #[serde(default)]
    pub draw_share_two_cycles: Option<f64>,
    /// Stop when (threefold + fifty-move) / games reaches this in any cycle.
    #[serde(default)]
    pub threefold_fifty: Option<f64>,
    /// Stop when truncated / games reaches this in any cycle.
    #[serde(default)]
    pub truncation: Option<f64>,
}

impl HealthStops {
    /// The reason to stop after a cycle, given this cycle's shares and
    /// whether the previous cycle's draw share already crossed the threshold.
    pub fn check(
        &self,
        draw_share: f64,
        threefold_fifty: f64,
        truncation: f64,
        previous_draw_share_high: bool,
    ) -> Option<String> {
        if let Some(t) = self.threefold_fifty.filter(|t| threefold_fifty >= *t) {
            return Some(format!("threefold_fifty {threefold_fifty:.3} >= {t}"));
        }
        if let Some(t) = self.truncation.filter(|t| truncation >= *t) {
            return Some(format!("truncation {truncation:.3} >= {t}"));
        }
        if let Some(t) = self
            .draw_share_two_cycles
            .filter(|t| draw_share >= *t && previous_draw_share_high)
        {
            return Some(format!("draw_share {draw_share:.3} >= {t} for two cycles"));
        }
        None
    }

    /// Whether this cycle's draw share crosses the two-cycle threshold.
    pub fn draw_share_high(&self, draw_share: f64) -> bool {
        self.draw_share_two_cycles.is_some_and(|t| draw_share >= t)
    }
}

/// One cycle's learner workload derived from the reuse target.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct UpdatePlan {
    pub requested_examples: f64,
    /// Updates the reuse target asks for (uncapped).
    pub requested_updates: usize,
    /// Updates actually scheduled (`min(requested, max_updates)`).
    pub scheduled_updates: usize,
    pub max_updates: usize,
    /// True when the `max_updates` safety cap reduced the requested work.
    pub cap_bound: bool,
}

/// A complete, resolved Phase 2 run configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunConfig {
    pub run_id: String,
    pub model: ModelConfig,
    #[serde(default = "default_recurrence")]
    pub recurrence: usize,
    #[serde(default = "default_precision")]
    pub precision: String,
    #[serde(default = "default_device")]
    pub device: String,

    // Self-play.
    #[serde(default = "default_simulations")]
    pub simulations_per_move: u32,
    #[serde(default = "default_c_puct")]
    pub c_puct: f32,
    #[serde(default = "default_temperature")]
    pub temperature: f32,
    /// Legacy total-game count and concurrency request. When the new pair is
    /// absent, cpu_workers caps actual concurrency; migrate configs explicitly.
    #[serde(default = "default_active_games")]
    pub active_games: u32,
    /// Total games to collect in one cycle. Must be paired with concurrent_games.
    #[serde(default)]
    pub games_per_cycle: Option<u32>,
    /// Maximum simultaneous games. Must be paired with games_per_cycle.
    #[serde(default)]
    pub concurrent_games: Option<u32>,
    /// Maximum self-play worker threads. Applies to legacy and new configs.
    #[serde(default = "default_cpu_workers")]
    pub cpu_workers: usize,
    #[serde(default = "default_ply_cap")]
    pub ply_cap: u32,
    #[serde(default = "default_seed")]
    pub seed: u64,

    // Inference batching.
    #[serde(default = "default_max_batch")]
    pub max_inference_batch: usize,
    #[serde(default = "default_batch_timeout_us")]
    pub batch_timeout_us: u64,

    // Replay.
    #[serde(default = "default_shard_max_games")]
    pub shard_max_games: usize,

    // Learner.
    #[serde(default = "default_train_batch")]
    pub train_batch: usize,
    #[serde(default = "default_max_updates")]
    pub max_updates: usize,
    /// Optional fixed learner updates per cycle. This forces a common training
    /// example budget when arms generate different position counts. It is
    /// capped by `max_updates`; `None` keeps the reuse-target plan.
    #[serde(default)]
    pub fixed_updates_per_cycle: Option<usize>,
    #[serde(default = "default_lr")]
    pub lr: f64,

    // Arena.
    #[serde(default = "default_arena_games")]
    pub arena_games: u32,

    #[serde(default = "default_budget_minutes")]
    pub run_budget_minutes: u64,

    /// Optional start position for self-play. Defaults to the standard start.
    /// A simple endgame start lets a systems smoke produce completed games.
    /// Phase 3 baselines use the standard start.
    #[serde(default)]
    pub start_fen: Option<String>,

    /// Optional fixed list of start FENs (for example the verified near-mate
    /// train positions). Games cycle through the list deterministically by
    /// global game id. `start_fens_fraction` controls the share; the rest use
    /// the standard start. Cannot be combined with `start_fen` or the D51
    /// generated-endgame curriculum. `Some` is a new identity.
    #[serde(default)]
    pub start_fens: Option<Vec<String>>,
    /// Share of games started from `start_fens`, in (0, 1]. Default 1.0.
    #[serde(default = "default_start_fens_fraction")]
    pub start_fens_fraction: f64,
    /// Optional staged fixed starts for a reverse curriculum. Stage boundaries
    /// are pilot cycles; the sum of stage `cycles` must equal `cycles`.
    /// Cannot be combined with `start_fens`, `start_fen` or `endgame_curriculum`.
    #[serde(default)]
    pub start_fens_stages: Option<Vec<StartFensStage>>,

    // --- Phase 3 ---
    /// Number of bounded collect/train/evaluate cycles in a `pilot` run.
    #[serde(default = "default_cycles")]
    pub cycles: u32,
    /// Optional total-position budget across the pilot (stop when reached).
    #[serde(default)]
    pub position_budget: Option<u64>,
    /// Bounded replay capacity. Oldest shards are archived when exceeded.
    #[serde(default = "default_replay_max_positions")]
    pub replay_max_positions: u64,
    /// Target `examples_consumed / new_positions_inserted`.
    #[serde(default = "default_replay_reuse_target")]
    pub replay_reuse_target: f64,
    /// LR warmup updates. `None` scales to the budget (`min(1000, ~10%)`).
    #[serde(default)]
    pub warmup_updates: Option<u64>,
    /// Planned total updates for the cosine schedule. `None` derives it.
    #[serde(default)]
    pub planned_updates: Option<u64>,
    /// Gradient-accumulation steps (effective batch = train_batch * this).
    #[serde(default = "default_accumulation_steps")]
    pub accumulation_steps: usize,
    /// If set, use argmax (temperature 0) after this ply. `None` = sample all
    /// plies at `temperature` (the Phase 3 baseline convention).
    #[serde(default)]
    pub argmax_after_ply: Option<u32>,
    /// Root Dirichlet noise concentration for self-play (AlphaZero chess:
    /// 0.3). Only used when `root_dirichlet_epsilon > 0`. Arenas never apply
    /// root noise.
    #[serde(default = "default_root_dirichlet_alpha")]
    pub root_dirichlet_alpha: f32,
    /// Root noise mixing weight for self-play; `0.0` (default) disables it.
    #[serde(default)]
    pub root_dirichlet_epsilon: f32,
    /// Searched-arena opening phase (D45): sample from visit counts at
    /// temperature 1 for this many plies after the opening, then argmax.
    /// `None` (default) = argmax from ply 0, the original arena contract.
    #[serde(default)]
    pub arena_sample_plies: Option<u32>,
    /// Searched-arena root noise weight (alpha = `root_dirichlet_alpha`).
    /// `0.0` (default) = noise-free, the original arena contract.
    #[serde(default)]
    pub arena_root_dirichlet_epsilon: f32,
    /// Leaves selected with virtual loss and evaluated together per search
    /// round (D47), for self-play and arenas alike. `1` (default) is the
    /// original one-leaf search; values above 1 are a new identity.
    #[serde(default = "default_leaves_in_flight")]
    pub search_leaves_in_flight: u32,
    /// MCTS-solver (D50) in self-play and arena search: proven results
    /// propagate, a proven win is always played, proven losses are avoided.
    /// `false` (default) is the original search; `true` is a new identity.
    #[serde(default)]
    pub search_solver: bool,
    /// Inference owner threads serving one self-play request queue (T2).
    /// Execution only, never in the scientific identity. 1 (default) is the
    /// original single owner.
    #[serde(default = "default_inference_owners")]
    pub inference_owners: usize,
    /// Round inference candidate widths up to fixed buckets (T6). Execution
    /// only; `false` (default) is the original exact-width batching.
    #[serde(default)]
    pub inference_candidate_buckets: bool,
    /// Arena tree ownership (D54): `root_player_v1` gives each player its
    /// own search tree. The default keeps the historical mixed routing; any
    /// other value is recorded in the evaluation identity.
    #[serde(default)]
    pub arena_tree_policy: recur64_eval::ArenaTreePolicy,
    /// Endgame curriculum (D51): a share of self-play games starts from a
    /// generated won-material endgame. `None` (default) = every game starts
    /// from `start_fen` / the standard start; `Some` is a new identity.
    /// Arenas are unaffected.
    #[serde(default)]
    pub endgame_curriculum: Option<crate::curriculum::EndgameCurriculum>,
    /// Learner continuity across held cycles (D48). The default keeps D31.
    #[serde(default)]
    pub trainer_policy: TrainerPolicy,
    /// Pilot health stops (execution bounds, not scientific identity): stop
    /// at a cycle boundary when self-play drifts into an attractor.
    #[serde(default)]
    pub health_stops: HealthStops,
    /// Path to a frozen opening suite used only for evaluation.
    #[serde(default)]
    pub opening_suite: Option<String>,
    /// Snapshot selection policy between cycles.
    #[serde(default)]
    pub snapshot_policy: SnapshotPolicy,
    /// Arena score floor (candidate) for conservative promotion. It can only
    /// tighten the rule: a score must also be strictly above 0.5.
    #[serde(default = "default_score_floor")]
    pub promotion_score_floor: f64,
    /// Decisive (won or lost) parent-arena games required before a score can
    /// promote. A diagnostic floor, not an Elo sample size.
    #[serde(default = "default_min_decisive_games")]
    pub promotion_min_decisive_games: u32,
    /// Frozen reference checkpoint directory to start the pilot from (an
    /// operational path; identity is `reference_model_id`).
    #[serde(default)]
    pub reference_checkpoint: Option<String>,
    /// Expected content-hash model id of `reference_checkpoint`. Scientific.
    #[serde(default)]
    pub reference_model_id: Option<String>,

    // --- HP experiment ---
    /// Label for the hardware scheduling profile this run resolved to
    /// (e.g. "workstation-main"). Scheduling parameters may differ per machine; the
    /// scientific parameters above must not.
    #[serde(default)]
    pub hardware_profile: Option<String>,

    /// Label for the model profile this run used (e.g. "f10", "r10").
    #[serde(default)]
    pub model_profile: Option<String>,
}

fn default_score_floor() -> f64 {
    0.35
}

impl RunConfig {
    pub fn from_toml_str(s: &str) -> anyhow::Result<Self> {
        Ok(toml::from_str(s)?)
    }

    /// Effective training batch = physical batch * accumulation steps.
    pub fn effective_batch(&self) -> usize {
        self.train_batch.max(1) * self.accumulation_steps.max(1)
    }

    /// Resolved `(games_total, concurrency)` for one collection.
    ///
    /// New configs supply `games_per_cycle` (total games) and `concurrent_games`
    /// (desired simultaneous games); `cpu_workers` caps the worker threads and
    /// the game count caps the concurrency.
    ///
    /// Legacy configs (both fields absent) keep the Phase 3 D24 semantics
    /// exactly: `active_games` is both the total and the concurrency, and
    /// `cpu_workers` is *not* applied. This preserves the behavior of the
    /// historical `configs/f10-*.toml` runs. Migrate a config explicitly by
    /// setting both new fields.
    pub fn collection_shape(&self) -> anyhow::Result<(u32, usize)> {
        let (games, concurrency) = match (self.games_per_cycle, self.concurrent_games) {
            (Some(g), Some(c)) => (g, (c as usize).min(self.cpu_workers).min(g as usize)),
            (None, None) => (self.active_games, self.active_games as usize),
            _ => anyhow::bail!("games_per_cycle and concurrent_games must be set together"),
        };
        anyhow::ensure!(
            games > 0 && concurrency > 0 && self.cpu_workers > 0,
            "collection counts and cpu_workers must be positive"
        );
        Ok((games, concurrency))
    }

    /// Reuse target schedules work from newly collected, completed-game plies.
    /// max_updates is a safety cap, never the default requested workload.
    pub fn reuse_updates(&self, new_trainable_positions: u64) -> anyhow::Result<(usize, f64)> {
        anyhow::ensure!(
            self.replay_reuse_target.is_finite() && self.replay_reuse_target > 0.0,
            "replay_reuse_target must be finite and positive"
        );
        let requested_examples = new_trainable_positions as f64 * self.replay_reuse_target;
        let requested = (requested_examples / self.effective_batch() as f64).ceil() as usize;
        Ok((requested.min(self.max_updates), requested_examples))
    }

    /// Evaluation identity. The arena exploration fields (D45) appear only
    /// when they differ from the original deterministic, noise-free arena, so
    /// every configuration recorded before D45 keeps a reproducible hash.
    fn evaluation_identity(&self) -> anyhow::Result<serde_json::Value> {
        let mut v = serde_json::json!({
            "opening_suite_digest": self.opening_suite_digest()?,
            "arena_games": self.arena_games,
        });
        // D54: recorded only when it differs from the historical routing.
        if self.arena_tree_policy != recur64_eval::ArenaTreePolicy::PerNodeSideV1 {
            v["arena_tree_policy"] = serde_json::to_value(self.arena_tree_policy)?;
        }
        if self.arena_sample_plies.is_some() || self.arena_root_dirichlet_epsilon != 0.0 {
            v["arena_exploration"] = serde_json::json!({
                "sample_plies": self.arena_sample_plies,
                "root_dirichlet_alpha": self.root_dirichlet_alpha,
                "root_dirichlet_epsilon": self.arena_root_dirichlet_epsilon,
            });
        }
        Ok(v)
    }

    /// The searched-arena configuration for one evaluation (seed offset
    /// `offset`, e.g. the cycle), from this run's search and arena contract.
    pub fn arena_config(
        &self,
        offset: u64,
        openings: Vec<String>,
        concurrency: usize,
    ) -> recur64_eval::ArenaConfig {
        recur64_eval::ArenaConfig {
            games: self.arena_games,
            simulations: self.simulations_per_move,
            c_puct: self.c_puct,
            recurrence: self.recurrence,
            ply_cap: self.ply_cap,
            seed: self.seed.wrapping_add(offset),
            openings,
            concurrency,
            sample_plies: self.arena_sample_plies,
            root_dirichlet_alpha: self.root_dirichlet_alpha,
            root_dirichlet_epsilon: self.arena_root_dirichlet_epsilon,
            deadline: None,
            leaves_in_flight: self.search_leaves_in_flight,
            solver: self.search_solver,
            tree_policy: self.arena_tree_policy,
        }
    }

    /// The full per-cycle update plan, including whether the `max_updates`
    /// safety cap binds. A binding cap means the cycle cannot reach the
    /// intended reuse target, so it must be reported, never hidden.
    pub fn update_plan(&self, new_trainable_positions: u64) -> anyhow::Result<UpdatePlan> {
        let (scheduled_updates, requested_examples) =
            self.reuse_updates(new_trainable_positions)?;
        let requested_updates =
            (requested_examples / self.effective_batch() as f64).ceil() as usize;
        let scheduled_updates = match self.fixed_updates_per_cycle {
            Some(fixed) => fixed.min(self.max_updates),
            None => scheduled_updates,
        };
        Ok(UpdatePlan {
            requested_examples,
            requested_updates,
            scheduled_updates,
            max_updates: self.max_updates,
            cap_bound: self.fixed_updates_per_cycle.is_none()
                && requested_updates > scheduled_updates,
        })
    }

    /// Resolved warmup updates for the schedule.
    pub fn resolved_warmup(&self) -> u64 {
        self.lr_schedule().0
    }

    /// Resolved planned updates for the cosine schedule.
    pub fn resolved_planned_updates(&self) -> u64 {
        self.lr_schedule().1
    }

    /// `(warmup_updates, planned_updates)` used by every learner path and by
    /// the scientific hash. An explicit `planned_updates` is used as-is. When it
    /// is unset the legacy derivation spans the pilot (`max_updates * cycles`),
    /// which makes `cycles` part of the schedule for those configs.
    pub fn lr_schedule(&self) -> (u64, u64) {
        let planned = self
            .planned_updates
            .unwrap_or(self.max_updates as u64 * self.cycles.max(1) as u64)
            .max(1);
        let warmup = self
            .warmup_updates
            .unwrap_or((planned / 10).clamp(10, 1000));
        (warmup, planned)
    }

    /// Canonical digest of the configured opening suite, or `None` for the
    /// standard start. Fails if a requested suite cannot be loaded.
    pub fn opening_suite_digest(&self) -> anyhow::Result<Option<String>> {
        self.opening_suite
            .as_ref()
            .map(|p| Ok(recur64_eval::OpeningSuite::load(std::path::Path::new(p))?.digest()))
            .transpose()
    }

    /// Stable hash of the resolved config (for provenance).
    pub fn config_hash(&self) -> String {
        use sha2::{Digest, Sha256};
        let bytes = serde_json::to_vec(self).unwrap_or_default();
        let mut hasher = Sha256::new();
        hasher.update(&bytes);
        format!("{:x}", hasher.finalize())
    }

    pub fn resolved_config_hash(&self) -> String {
        self.config_hash()
    }

    /// The fields that define the experiment. Excluded on purpose: device,
    /// concurrency, cpu_workers, inference batch/timeout, hardware/model
    /// labels, run_id, cycles, wall/position budgets and the max_updates
    /// safety cap (a binding cap is reported as a reuse shortfall).
    pub fn scientific_identity(&self) -> anyhow::Result<serde_json::Value> {
        let (warmup, planned) = self.lr_schedule();
        let mut identity = serde_json::json!({
            "identity_version": 4,
            "model": self.model,
            "model_head_version": recur64_model::model::HEAD_VERSION,
            "recurrence": self.recurrence,
            "precision": self.precision,
            "reference_model_id": self.reference_model_id,
            "seed": self.seed,
            "search": {
                "simulations_per_move": self.simulations_per_move,
                "c_puct": self.c_puct,
                "temperature": self.temperature,
                "argmax_after_ply": self.argmax_after_ply,
                "root_dirichlet_alpha": self.root_dirichlet_alpha,
                "root_dirichlet_epsilon": self.root_dirichlet_epsilon,
                "ply_cap": self.ply_cap,
                "start_fen": self.start_fen,
            },
            "collection": {
                "games_per_cycle": self.collection_shape()?.0,
                "seed_policy": SELFPLAY_SEED_POLICY,
            },
            "optimizer": recur64_model::train::OPTIMIZER_CONTRACT,
            "training": {
                "lr": self.lr,
                "effective_batch": self.effective_batch(),
                "warmup_updates": warmup,
                "planned_updates": planned,
                "replay_reuse_target": self.replay_reuse_target,
            },
            "replay": {
                "max_positions": self.replay_max_positions,
                "shard_max_games": self.shard_max_games,
                "sampler": "shard_recency_weight_index_plus_1_v1",
            },
            "evaluation": self.evaluation_identity()?,
            "promotion": {
                "snapshot_policy": self.snapshot_policy,
                "rule": PROMOTION_RULE_VERSION,
                "score_floor": self.promotion_score_floor,
                "min_decisive_games": self.promotion_min_decisive_games,
            },
        });
        // Multi-leaf search (D47) enters the identity only when enabled, so
        // every pre-D47 identity stays reproducible.
        if self.search_leaves_in_flight > 1 {
            identity["search_execution"] = serde_json::json!({
                "leaves_in_flight": self.search_leaves_in_flight,
                "virtual_loss": 1.0,
            });
        }
        // The MCTS-solver (D50) applies to self-play and arenas alike; it is
        // recorded only when enabled, so every pre-D50 identity stays
        // reproducible.
        if self.search_solver {
            identity["search_solver"] = serde_json::json!(SEARCH_SOLVER_VERSION);
        }
        // The endgame curriculum (D51) is recorded only when enabled.
        if let Some(c) = &self.endgame_curriculum {
            identity["endgame_curriculum"] = serde_json::json!({
                "version": crate::curriculum::ENDGAME_CURRICULUM_VERSION,
                "fraction": c.fraction,
                "families": c.families,
            });
        }
        // A fixed configured start set (e.g. verified near-mate train
        // positions) is a new identity only when enabled.
        if let Some(fens) = &self.start_fens {
            identity["start_fens"] = serde_json::json!({
                "version": START_FENS_VERSION,
                "count": fens.len(),
                "digest": self.start_fens_digest()?,
                "fraction": self.start_fens_fraction,
            });
        }
        if let Some(stages) = &self.start_fens_stages {
            identity["start_fens_stages"] = serde_json::json!({
                "version": START_FENS_STAGES_VERSION,
                "count": stages.len(),
                "cycles": self.cycles,
                "digest": self.start_fens_stages_digest()?,
                "stages": stages.iter().map(|s| serde_json::json!({
                    "cycles": s.cycles,
                    "count": s.fens.len(),
                })).collect::<Vec<_>>(),
            });
        }
        // A fixed update budget is a new identity only when enabled.
        if let Some(fixed) = self.fixed_updates_per_cycle {
            identity["training"]["fixed_updates_per_cycle"] = serde_json::json!(fixed);
        }
        // Continuous training (D48) is recorded only when enabled, so every
        // pre-D48 identity stays reproducible.
        if self.trainer_policy != TrainerPolicy::DiscardHeld {
            identity["trainer_policy"] = serde_json::to_value(self.trainer_policy)?;
        }
        Ok(identity)
    }

    /// Experiment identity hash (see [`Self::scientific_identity`]).
    pub fn scientific_config_hash(&self) -> anyhow::Result<String> {
        use sha2::{Digest, Sha256};
        Ok(format!(
            "{:x}",
            Sha256::digest(serde_json::to_vec(&self.scientific_identity()?)?)
        ))
    }

    /// Parse the device string into a typed device kind.
    pub fn device_kind(&self) -> anyhow::Result<DeviceKind> {
        match self.device.as_str() {
            "cpu" => Ok(DeviceKind::Cpu),
            "cuda" => Ok(DeviceKind::Cuda),
            other => anyhow::bail!("unknown device '{other}' (expected cpu or cuda)"),
        }
    }

    /// Parse the precision string into a typed precision.
    pub fn precision_kind(&self) -> anyhow::Result<Precision> {
        match self.precision.as_str() {
            "fp32" => Ok(Precision::Fp32),
            "tf32" => Ok(Precision::Tf32),
            "bf16" => Ok(Precision::Bf16),
            "fp16" => Ok(Precision::Fp16),
            other => {
                anyhow::bail!("unknown precision '{other}' (expected fp32, tf32, bf16 or fp16)")
            }
        }
    }

    /// Parse the configured fixed start FENs. Empty when not enabled.
    pub fn start_fens_positions(&self) -> anyhow::Result<Vec<recur64_core::GameState>> {
        let Some(fens) = &self.start_fens else {
            return Ok(Vec::new());
        };
        fens.iter()
            .enumerate()
            .map(|(i, fen)| {
                recur64_core::GameState::from_fen(fen)
                    .map_err(|e| anyhow::anyhow!("start_fens[{i}] {fen:?}: {e}"))
            })
            .collect()
    }

    /// Stable digest of the ordered start-FEN list (part of the identity).
    pub fn start_fens_digest(&self) -> anyhow::Result<String> {
        use sha2::{Digest, Sha256};
        let Some(fens) = &self.start_fens else {
            anyhow::bail!("start_fens is not enabled");
        };
        let mut h = Sha256::new();
        h.update(START_FENS_VERSION.as_bytes());
        for fen in fens {
            h.update(b"\n");
            h.update(fen.as_bytes());
        }
        Ok(format!("{:x}", h.finalize()))
    }

    /// Parse the staged fixed start FENs. Empty when not enabled.
    pub fn start_fens_stages_positions(&self) -> anyhow::Result<Vec<Vec<recur64_core::GameState>>> {
        let Some(stages) = &self.start_fens_stages else {
            return Ok(Vec::new());
        };
        stages
            .iter()
            .enumerate()
            .map(|(stage, s)| {
                s.fens
                    .iter()
                    .enumerate()
                    .map(|(i, fen)| {
                        recur64_core::GameState::from_fen(fen).map_err(|e| {
                            anyhow::anyhow!("start_fens_stages[{stage}].fens[{i}] {fen:?}: {e}")
                        })
                    })
                    .collect()
            })
            .collect()
    }

    /// Stable digest of the ordered staged start sets (part of the identity).
    pub fn start_fens_stages_digest(&self) -> anyhow::Result<String> {
        use sha2::{Digest, Sha256};
        let Some(stages) = &self.start_fens_stages else {
            anyhow::bail!("start_fens_stages is not enabled");
        };
        let mut h = Sha256::new();
        h.update(START_FENS_STAGES_VERSION.as_bytes());
        for stage in stages {
            h.update(b"\ncycles=");
            h.update(stage.cycles.to_le_bytes());
            for fen in &stage.fens {
                h.update(b"\n");
                h.update(fen.as_bytes());
            }
        }
        Ok(format!("{:x}", h.finalize()))
    }

    /// Stage index for pilot `cycle`; clamps to the last stage at the end.
    pub fn fens_stage_for_cycle(&self, cycle: u64) -> usize {
        let Some(stages) = &self.start_fens_stages else {
            return 0;
        };
        let mut end = 0u64;
        for (i, stage) in stages.iter().enumerate() {
            end += stage.cycles as u64;
            if cycle < end {
                return i;
            }
        }
        stages.len().saturating_sub(1)
    }

    /// Whether global game `game_id` starts from the configured start set.
    pub fn is_start_fens_game(&self, game_id: u64) -> bool {
        if self.start_fens_stages.is_some() {
            return true;
        }
        if self.start_fens.is_none() {
            return false;
        }
        let f = self.start_fens_fraction;
        ((game_id + 1) as f64 * f).floor() > (game_id as f64 * f).floor()
    }

    /// Whether `game_id` is a curriculum game: either a D51 generated endgame
    /// or one drawn from the configured fixed start set.
    pub fn is_curriculum_game(&self, game_id: u64) -> bool {
        self.endgame_curriculum
            .as_ref()
            .is_some_and(|c| c.is_curriculum_game(game_id))
            || self.is_start_fens_game(game_id)
    }

    /// Refuse a device/precision combination that has not been tested end-to-end.
    /// This is called on every run path (not only `bench`) so a BF16/FP16 request
    /// fails visibly instead of silently running something else.
    pub fn ensure_supported(&self) -> anyhow::Result<()> {
        recur64_model::precision::ensure_supported(self.precision_kind()?, self.device_kind()?)?;
        if self.device_kind()? == DeviceKind::Cuda {
            ensure_nvrtc_on_path()?;
        }
        anyhow::ensure!(
            self.search_leaves_in_flight >= 1,
            "search_leaves_in_flight must be >= 1"
        );
        if let Some(fixed) = self.fixed_updates_per_cycle {
            anyhow::ensure!(
                fixed > 0 && fixed <= self.max_updates,
                "fixed_updates_per_cycle must be in 1..=max_updates ({}), got {fixed}",
                self.max_updates
            );
        }
        anyhow::ensure!(
            (1..=8).contains(&self.inference_owners),
            "inference_owners must be in 1..=8"
        );
        anyhow::ensure!(
            (0.0..=1.0).contains(&self.root_dirichlet_epsilon)
                && (0.0..=1.0).contains(&self.arena_root_dirichlet_epsilon),
            "root_dirichlet_epsilon and arena_root_dirichlet_epsilon must be in [0, 1]"
        );
        anyhow::ensure!(
            (self.root_dirichlet_epsilon == 0.0 && self.arena_root_dirichlet_epsilon == 0.0)
                || (self.root_dirichlet_alpha > 0.0 && self.root_dirichlet_alpha.is_finite()),
            "root_dirichlet_alpha must be finite and > 0 when root noise is enabled"
        );
        if let Some(c) = &self.endgame_curriculum {
            c.validate()?;
            anyhow::ensure!(
                self.start_fen.is_none(),
                "endgame_curriculum mixes generated endgames with the standard start; \
                 it cannot be combined with start_fen"
            );
            anyhow::ensure!(
                self.start_fens.is_none(),
                "endgame_curriculum cannot be combined with start_fens"
            );
            anyhow::ensure!(
                self.start_fens_stages.is_none(),
                "endgame_curriculum cannot be combined with start_fens_stages"
            );
        }
        if let Some(stages) = &self.start_fens_stages {
            anyhow::ensure!(!stages.is_empty(), "start_fens_stages must not be empty");
            let total: u32 = stages.iter().map(|s| s.cycles).sum();
            anyhow::ensure!(
                total == self.cycles,
                "start_fens_stages cycles sum to {total}, expected cycles = {}",
                self.cycles
            );
            for (i, stage) in stages.iter().enumerate() {
                anyhow::ensure!(
                    stage.cycles > 0,
                    "start_fens_stages[{i}].cycles must be > 0"
                );
                anyhow::ensure!(
                    !stage.fens.is_empty(),
                    "start_fens_stages[{i}].fens must not be empty"
                );
            }
            anyhow::ensure!(
                self.start_fen.is_none(),
                "start_fens_stages cannot be combined with start_fen"
            );
            anyhow::ensure!(
                self.start_fens.is_none(),
                "start_fens_stages cannot be combined with start_fens"
            );
            anyhow::ensure!(
                self.endgame_curriculum.is_none(),
                "start_fens_stages cannot be combined with endgame_curriculum"
            );
            for (stage, positions) in self.start_fens_stages_positions()?.iter().enumerate() {
                for (i, state) in positions.iter().enumerate() {
                    anyhow::ensure!(
                        state.termination().is_none(),
                        "start_fens_stages[{stage}].fens[{i}] is terminal ({:?})",
                        state.termination()
                    );
                }
            }
        }
        if let Some(fens) = &self.start_fens {
            anyhow::ensure!(!fens.is_empty(), "start_fens must not be empty");
            anyhow::ensure!(
                self.start_fens_fraction > 0.0 && self.start_fens_fraction <= 1.0,
                "start_fens_fraction must be in (0, 1], got {}",
                self.start_fens_fraction
            );
            anyhow::ensure!(
                self.start_fen.is_none(),
                "start_fens cannot be combined with start_fen"
            );
            anyhow::ensure!(
                self.endgame_curriculum.is_none(),
                "start_fens cannot be combined with endgame_curriculum"
            );
            anyhow::ensure!(
                self.start_fens_stages.is_none(),
                "start_fens cannot be combined with start_fens_stages"
            );
            for (i, state) in self.start_fens_positions()?.iter().enumerate() {
                anyhow::ensure!(
                    state.termination().is_none(),
                    "start_fens[{i}] is terminal ({:?})",
                    state.termination()
                );
            }
        }
        Ok(())
    }
}

/// cudarc loads NVRTC lazily on a worker thread. When it is missing, the
/// panic is confined to that thread and JIT kernels silently do nothing, so a
/// "CUDA" run can finish and write garbage. Refuse to start instead.
/// True when a file name is any NVRTC shared library, across the versioned
/// names cudarc may try (`nvrtc.dll`, `nvrtc64_12.dll`, `nvrtc64_120_0.dll`,
/// `libnvrtc.so.12`, ...). Matching any NVRTC library avoids refusing a valid
/// user-space runtime over an exact-name mismatch.
fn is_nvrtc_library_name(name: &str) -> bool {
    let name = name.to_ascii_lowercase();
    name.contains("nvrtc") && (name.ends_with(".dll") || name.contains(".so"))
}

fn ensure_nvrtc_on_path() -> anyhow::Result<()> {
    let mut dirs: Vec<std::path::PathBuf> = std::env::var_os("PATH")
        .map(|p| std::env::split_paths(&p).collect())
        .unwrap_or_default();
    if let Some(cuda) = std::env::var_os("CUDA_PATH") {
        dirs.push(std::path::Path::new(&cuda).join("bin"));
    }
    let found = dirs.iter().any(|d| {
        std::fs::read_dir(d).is_ok_and(|entries| {
            entries
                .filter_map(Result::ok)
                .any(|e| is_nvrtc_library_name(&e.file_name().to_string_lossy()))
        })
    });
    anyhow::ensure!(
        found,
        "CUDA requested but NVRTC (nvrtc*.dll / libnvrtc.so*) is not on PATH or \
         CUDA_PATH\\bin. Set CUDA_PATH and PATH for this process (see \
         docs/HARDWARE.md and docs/DECISIONS.md D3, user-space CUDA 12.9.1). \
         Refusing to run: without NVRTC the JIT kernels silently no-op."
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base_toml() -> &'static str {
        r#"
run_id = "t"
device = "cpu"
precision = "fp32"
[model]
width = 32
heads = 4
ffn = 64
input_blocks = 0
core_blocks = 1
output_blocks = 0
"#
    }

    fn f10_toml() -> &'static str {
        r#"
run_id = "t"
device = "cuda"
recurrence = 1
simulations_per_move = 64
temperature = 1.0
cycles = 4
replay_max_positions = 100000
replay_reuse_target = 2.0
train_batch = 64
accumulation_steps = 4
max_updates = 200
arena_games = 50
snapshot_policy = "conservative"

[model]
width = 384
heads = 12
ffn = 768
input_blocks = 0
core_blocks = 8
output_blocks = 0
"#
    }

    #[test]
    fn parses_phase3_fields_and_defaults() {
        let cfg = RunConfig::from_toml_str(f10_toml()).unwrap();
        assert_eq!(cfg.cycles, 4);
        assert_eq!(cfg.replay_max_positions, 100_000);
        assert_eq!(cfg.effective_batch(), 256);
        assert_eq!(cfg.snapshot_policy, SnapshotPolicy::Conservative);
        // Omitted -> defaults.
        assert_eq!(cfg.precision, "fp32");
        assert!(cfg.start_fen.is_none());
        assert!(cfg.argmax_after_ply.is_none());
        // Legacy schedule spans the pilot: max_updates=200 x cycles=4 = 800
        // planned updates (what pilot.rs trained with), warmup ~10% = 80.
        assert_eq!(cfg.resolved_planned_updates(), 800);
        assert_eq!(cfg.resolved_warmup(), 80);
        assert!(!cfg.config_hash().is_empty());
    }

    #[test]
    fn warmup_scaling_is_bounded() {
        let mut cfg = RunConfig::from_toml_str(f10_toml()).unwrap();
        cfg.max_updates = 100_000;
        assert_eq!(cfg.resolved_warmup(), 1000); // capped
        cfg.max_updates = 10;
        assert_eq!(cfg.resolved_warmup(), 10); // floored
    }

    #[test]
    fn device_and_precision_parse() {
        let mut cfg = RunConfig::from_toml_str(base_toml()).unwrap();
        assert_eq!(cfg.device_kind().unwrap(), DeviceKind::Cpu);
        assert_eq!(cfg.precision_kind().unwrap(), Precision::Fp32);
        cfg.device = "cuda".into();
        assert_eq!(cfg.device_kind().unwrap(), DeviceKind::Cuda);
        cfg.device = "bogus".into();
        assert!(cfg.device_kind().is_err());
    }

    #[test]
    fn gate_rejects_untested_precision_visibly() {
        let mut cfg = RunConfig::from_toml_str(base_toml()).unwrap();
        assert!(cfg.ensure_supported().is_ok(), "fp32 must be accepted");
        cfg.precision = "bf16".into();
        assert!(cfg.ensure_supported().is_err(), "bf16 must be refused");
        cfg.precision = "fp16".into();
        assert!(cfg.ensure_supported().is_err(), "fp16 must be refused");
    }

    #[test]
    fn schedule_override_fields_round_trip() {
        let cfg = RunConfig::from_toml_str(base_toml()).unwrap();
        assert_eq!(cfg.active_games, 32);
        assert_eq!(cfg.cpu_workers, 8);
        assert_eq!(cfg.max_inference_batch, 32);
        assert_eq!(cfg.batch_timeout_us, 500);
    }

    #[test]
    fn collection_counts_and_scientific_hash_are_independent_of_scheduling() {
        let mut cfg = RunConfig::from_toml_str(base_toml()).unwrap();
        cfg.games_per_cycle = Some(64);
        cfg.concurrent_games = Some(12);
        cfg.cpu_workers = 12;
        assert_eq!(cfg.collection_shape().unwrap(), (64, 12));
        let scientific = cfg.scientific_config_hash().unwrap();
        let resolved = cfg.resolved_config_hash();
        cfg.concurrent_games = Some(8);
        cfg.cpu_workers = 8;
        cfg.max_inference_batch = 64;
        cfg.batch_timeout_us = 2000;
        cfg.device = "cuda".into();
        cfg.hardware_profile = Some("other-machine".into());
        cfg.run_budget_minutes = 90;
        cfg.position_budget = Some(1234);
        cfg.run_id = "renamed".into();
        assert_eq!(cfg.scientific_config_hash().unwrap(), scientific);
        assert_ne!(cfg.resolved_config_hash(), resolved);
        cfg.concurrent_games = None;
        assert!(cfg.collection_shape().is_err());
    }

    #[test]
    fn scientific_hash_tracks_search_training_promotion_and_suite_content() {
        let mut base = RunConfig::from_toml_str(base_toml()).unwrap();
        base.games_per_cycle = Some(16);
        base.concurrent_games = Some(12);
        base.planned_updates = Some(200);
        base.warmup_updates = Some(20);
        let h = base.scientific_config_hash().unwrap();

        // Explicit schedule: cycles is run length only.
        let mut c = base.clone();
        c.cycles = 4;
        assert_eq!(c.scientific_config_hash().unwrap(), h);

        type Mutation = Box<dyn Fn(&mut RunConfig)>;
        let mutations: Vec<(&str, Mutation)> = vec![
            ("sims", Box::new(|c| c.simulations_per_move = 32)),
            ("c_puct", Box::new(|c| c.c_puct = 1.5)),
            ("ply_cap", Box::new(|c| c.ply_cap = 300)),
            ("lr", Box::new(|c| c.lr = 1e-4)),
            ("effective_batch", Box::new(|c| c.accumulation_steps = 8)),
            ("planned", Box::new(|c| c.planned_updates = Some(300))),
            ("reuse", Box::new(|c| c.replay_reuse_target = 3.0)),
            (
                "games_per_cycle",
                Box::new(|c| c.games_per_cycle = Some(24)),
            ),
            ("shard_max_games", Box::new(|c| c.shard_max_games = 64)),
            (
                "min_decisive",
                Box::new(|c| c.promotion_min_decisive_games = 2),
            ),
            (
                "snapshot",
                Box::new(|c| c.snapshot_policy = SnapshotPolicy::FrozenReference),
            ),
            (
                "reference",
                Box::new(|c| c.reference_model_id = Some("abc".into())),
            ),
        ];
        for (name, mutate) in mutations {
            let mut c = base.clone();
            mutate(&mut c);
            assert_ne!(
                c.scientific_config_hash().unwrap(),
                h,
                "{name} must change identity"
            );
        }
        // Equal effective batch from a different physical split is hardware.
        let mut c = base.clone();
        c.train_batch = 16;
        c.accumulation_steps = 8;
        assert_eq!(c.scientific_config_hash().unwrap(), h);

        // Same suite path, different contents -> different identity.
        let path =
            std::env::temp_dir().join(format!("recur64-suite-id-{}.toml", std::process::id()));
        let start = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
        let e4 = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1";
        std::fs::write(
            &path,
            format!(
                "version = 1
provenance = 'a'
openings = ['{start}']
"
            ),
        )
        .unwrap();
        let mut c = base.clone();
        c.opening_suite = Some(path.to_string_lossy().into_owned());
        let h1 = c.scientific_config_hash().unwrap();
        std::fs::write(
            &path,
            format!(
                "version = 1
provenance = 'b'
openings = ['{start}']
"
            ),
        )
        .unwrap();
        assert_eq!(
            c.scientific_config_hash().unwrap(),
            h1,
            "provenance text is not content"
        );
        std::fs::write(
            &path,
            format!(
                "version = 1
provenance = 'a'
openings = ['{e4}']
"
            ),
        )
        .unwrap();
        assert_ne!(
            c.scientific_config_hash().unwrap(),
            h1,
            "suite content must change identity"
        );
        std::fs::remove_file(&path).unwrap();
        assert!(
            c.scientific_config_hash().is_err(),
            "missing suite must fail identity"
        );
    }

    #[test]
    fn reuse_target_schedules_updates_and_cap_is_explicit() {
        let mut cfg = RunConfig::from_toml_str(base_toml()).unwrap();
        cfg.train_batch = 8;
        cfg.accumulation_steps = 4;
        cfg.replay_reuse_target = 2.0;
        cfg.max_updates = 100;
        assert_eq!(cfg.reuse_updates(65).unwrap(), (5, 130.0));
        cfg.max_updates = 3;
        assert_eq!(cfg.reuse_updates(65).unwrap().0, 3);
    }

    #[test]
    fn arena_tree_policy_enters_the_identity_only_when_changed() {
        let base = RunConfig::from_toml_str(base_toml()).unwrap();
        assert_eq!(
            base.arena_tree_policy,
            recur64_eval::ArenaTreePolicy::PerNodeSideV1
        );
        assert!(
            base.scientific_identity().unwrap()["evaluation"]
                .get("arena_tree_policy")
                .is_none()
        );
        let toml = format!(
            "arena_tree_policy = \"root_player_v1\"
{}",
            base_toml()
        );
        let own = RunConfig::from_toml_str(&toml).unwrap();
        assert_eq!(
            own.arena_config(0, Vec::new(), 1).tree_policy,
            recur64_eval::ArenaTreePolicy::RootPlayerV1
        );
        assert_eq!(
            own.scientific_identity().unwrap()["evaluation"]["arena_tree_policy"],
            "root_player_v1"
        );
        assert_ne!(
            base.scientific_config_hash().unwrap(),
            own.scientific_config_hash().unwrap()
        );
    }

    #[test]
    fn search_solver_is_a_new_identity_only_when_enabled() {
        let base = RunConfig::from_toml_str(base_toml()).unwrap();
        assert!(!base.search_solver);
        assert!(
            base.scientific_identity()
                .unwrap()
                .get("search_solver")
                .is_none()
        );
        assert!(!base.arena_config(0, Vec::new(), 1).solver);
        let mut on = base.clone();
        on.search_solver = true;
        assert_eq!(
            on.scientific_identity().unwrap()["search_solver"],
            SEARCH_SOLVER_VERSION
        );
        assert_ne!(
            base.scientific_config_hash().unwrap(),
            on.scientific_config_hash().unwrap()
        );
        assert!(
            on.arena_config(0, Vec::new(), 1).solver,
            "arenas use it too"
        );
    }

    #[test]
    fn endgame_curriculum_is_a_validated_new_identity_only_when_enabled() {
        let base = RunConfig::from_toml_str(base_toml()).unwrap();
        assert!(base.endgame_curriculum.is_none());
        assert!(
            base.scientific_identity()
                .unwrap()
                .get("endgame_curriculum")
                .is_none()
        );
        let toml = format!(
            "{}\n[endgame_curriculum]\nfraction = 0.25\nfamilies = [\"KQvK\", \"KRvK\"]\n",
            base_toml()
        );
        let on = RunConfig::from_toml_str(&toml).unwrap();
        let id = on.scientific_identity().unwrap();
        assert_eq!(id["endgame_curriculum"]["fraction"], 0.25);
        assert_eq!(
            id["endgame_curriculum"]["version"],
            crate::curriculum::ENDGAME_CURRICULUM_VERSION
        );
        assert_ne!(
            base.scientific_config_hash().unwrap(),
            on.scientific_config_hash().unwrap()
        );
        on.ensure_supported().unwrap();
        let mut bad = on.clone();
        bad.endgame_curriculum.as_mut().unwrap().families = vec!["KBvK".into()];
        assert!(bad.ensure_supported().is_err());
        let mut both = on.clone();
        both.start_fen = Some("8/8/8/4k3/8/8/8/3QK3 w - - 0 1".into());
        assert!(both.ensure_supported().is_err());
    }

    #[test]
    fn start_fens_is_a_validated_new_identity_only_when_enabled() {
        let base = RunConfig::from_toml_str(base_toml()).unwrap();
        assert!(base.start_fens.is_none());
        assert!(
            base.scientific_identity()
                .unwrap()
                .get("start_fens")
                .is_none()
        );
        let kq = "8/8/8/4k3/8/8/3Q4/4K3 w - - 0 1";
        let kr = "8/8/8/4k3/8/8/3R4/4K3 w - - 0 1";
        let toml = base_toml().replace(
            "[model]",
            &format!("start_fens = [\"{kq}\", \"{kr}\"]\nstart_fens_fraction = 1.0\n[model]"),
        );
        let on = RunConfig::from_toml_str(&toml).unwrap();
        let id = on.scientific_identity().unwrap();
        assert_eq!(id["start_fens"]["count"], 2);
        assert_eq!(id["start_fens"]["version"], START_FENS_VERSION);
        assert_eq!(id["start_fens"]["fraction"], 1.0);
        assert_ne!(
            base.scientific_config_hash().unwrap(),
            on.scientific_config_hash().unwrap()
        );
        on.ensure_supported().unwrap();
        assert_eq!(on.start_fens_positions().unwrap().len(), 2);
        assert_eq!(
            on.start_fens_digest().unwrap(),
            on.start_fens_digest().unwrap()
        );
        assert!(on.is_start_fens_game(0));

        let mut half = on.clone();
        half.start_fens_fraction = 0.5;
        assert!(!half.is_start_fens_game(0));
        assert!(half.is_start_fens_game(1));

        let mut bad = on.clone();
        bad.start_fens = Some(vec!["not a FEN".into()]);
        assert!(bad.ensure_supported().is_err());
        let mut bad = on.clone();
        bad.start_fens = Some(Vec::new());
        assert!(bad.ensure_supported().is_err());
        let mut bad = on.clone();
        bad.start_fen = Some(kq.into());
        assert!(bad.ensure_supported().is_err());
        let mut bad = on.clone();
        bad.endgame_curriculum = Some(crate::curriculum::EndgameCurriculum {
            fraction: 0.5,
            families: vec!["KQvK".into()],
        });
        assert!(bad.ensure_supported().is_err());
        let mut bad = on.clone();
        bad.start_fens_fraction = 0.0;
        assert!(bad.ensure_supported().is_err());
        let mut bad = on.clone();
        bad.start_fens = Some(vec!["k7/1QK5/8/8/8/8/8/8 b - - 0 1".into()]);
        assert!(
            bad.ensure_supported().is_err(),
            "a terminal start must be refused"
        );
    }

    #[test]
    fn fixed_updates_per_cycle_forces_the_plan_and_is_a_new_identity() {
        let base = RunConfig::from_toml_str(base_toml()).unwrap();
        assert!(base.fixed_updates_per_cycle.is_none());
        assert!(
            base.scientific_identity()
                .unwrap()
                .get("training")
                .and_then(|t| t.get("fixed_updates_per_cycle"))
                .is_none()
        );
        let toml = base_toml().replace(
            "[model]",
            "max_updates = 64\nreplay_reuse_target = 2.0\nfixed_updates_per_cycle = 64\n[model]",
        );
        let on = RunConfig::from_toml_str(&toml).unwrap();
        on.ensure_supported().unwrap();
        let plan = on.update_plan(100).unwrap();
        assert_eq!(plan.scheduled_updates, 64);
        assert_eq!(plan.requested_updates, 2);
        assert!(!plan.cap_bound);
        assert_eq!(
            on.scientific_identity().unwrap()["training"]["fixed_updates_per_cycle"],
            64
        );
        assert_ne!(
            base.scientific_config_hash().unwrap(),
            on.scientific_config_hash().unwrap()
        );

        let mut bad = on.clone();
        bad.fixed_updates_per_cycle = Some(0);
        assert!(bad.ensure_supported().is_err());
        let mut bad = on.clone();
        bad.fixed_updates_per_cycle = Some(65);
        assert!(bad.ensure_supported().is_err());
    }

    #[test]
    fn health_stops_trigger_on_the_preregistered_conditions() {
        let h = HealthStops {
            draw_share_two_cycles: Some(0.85),
            threefold_fifty: Some(0.60),
            truncation: Some(0.25),
        };
        assert_eq!(
            h.check(0.73, 0.33, 0.01, false),
            None,
            "smoke v2 cycle 3 is healthy"
        );
        assert_eq!(
            h.check(0.90, 0.10, 0.0, false),
            None,
            "one high-draw cycle is not enough"
        );
        assert!(
            h.check(0.90, 0.10, 0.0, true)
                .unwrap()
                .contains("two cycles")
        );
        assert!(
            h.check(0.5, 0.61, 0.0, false)
                .unwrap()
                .contains("threefold_fifty")
        );
        assert!(
            h.check(0.5, 0.1, 0.30, false)
                .unwrap()
                .contains("truncation")
        );
        assert!(h.draw_share_high(0.85) && !h.draw_share_high(0.84));
        assert_eq!(
            HealthStops::default().check(1.0, 1.0, 1.0, true),
            None,
            "off by default"
        );
        // Health stops are execution bounds: they never enter the identity.
        let base = RunConfig::from_toml_str(base_toml()).unwrap();
        let mut with = base.clone();
        with.health_stops = h;
        assert_eq!(
            base.scientific_config_hash().unwrap(),
            with.scientific_config_hash().unwrap()
        );
    }

    #[test]
    fn update_plan_reports_a_binding_cap() {
        let mut cfg = RunConfig::from_toml_str(base_toml()).unwrap();
        cfg.train_batch = 8;
        cfg.accumulation_steps = 4;
        cfg.replay_reuse_target = 2.0;
        cfg.max_updates = 5;
        let fits = cfg.update_plan(65).unwrap();
        assert_eq!((fits.requested_updates, fits.scheduled_updates), (5, 5));
        assert!(!fits.cap_bound, "cap equal to the request does not bind");
        cfg.max_updates = 3;
        let capped = cfg.update_plan(65).unwrap();
        assert_eq!((capped.requested_updates, capped.scheduled_updates), (5, 3));
        assert!(capped.cap_bound);
        assert_eq!(capped.requested_examples, 130.0);
    }

    /// Legacy configs (no explicit pair) keep the Phase 3 D24 behavior:
    /// `active_games` is both the total and the concurrency, and `cpu_workers`
    /// is not applied. New explicit pairs are capped by `cpu_workers`.
    #[test]
    fn legacy_collection_shape_preserves_d24_and_new_pair_is_capped() {
        let mut cfg = RunConfig::from_toml_str(base_toml()).unwrap();
        cfg.active_games = 64;
        cfg.cpu_workers = 8;
        assert_eq!(
            cfg.collection_shape().unwrap(),
            (64, 64),
            "legacy configs must not be silently shrunk to cpu_workers"
        );
        cfg.games_per_cycle = Some(64);
        cfg.concurrent_games = Some(64);
        assert_eq!(
            cfg.collection_shape().unwrap(),
            (64, 8),
            "explicit concurrency is capped by cpu_workers"
        );
    }

    /// The frozen mainline reference config must parse and freeze its science.
    #[test]
    fn f10_reference_config_is_frozen_and_valid() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../configs/phase4/f10-reference.toml");
        let mut cfg = RunConfig::from_toml_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        cfg.opening_suite = Some(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../configs/openings-v1.toml")
                .to_string_lossy()
                .into_owned(),
        );
        assert_eq!(cfg.model.unique_blocks(), 8);
        assert_eq!(cfg.recurrence, 1);
        assert_eq!(
            cfg.collection_shape().unwrap().0,
            cfg.games_per_cycle.unwrap()
        );
        assert!(!cfg.scientific_config_hash().unwrap().is_empty());
        assert!(!cfg.resolved_config_hash().is_empty());
    }

    /// The corrected Phase 4 smoke realizes the measured 32-way schedule
    /// (cpu_workers must not silently cap it) and its max_updates safety cap
    /// does not bind at the pre-registered expected workload.
    #[test]
    fn f10_smoke_config_realizes_schedule_and_cap_does_not_bind() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../configs/phase4/f10-smoke.toml");
        let cfg = RunConfig::from_toml_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(cfg.collection_shape().unwrap(), (32, 32));
        assert_eq!(cfg.effective_batch(), 256);
        assert_eq!(cfg.simulations_per_move, 64);
        assert_eq!(cfg.argmax_after_ply, Some(30));
        assert_eq!(cfg.root_dirichlet_epsilon, 0.25);
        assert_eq!(cfg.lr_schedule(), (10, 90));
        assert!(cfg.reference_model_id.is_some() && cfg.reference_checkpoint.is_some());
        // Pre-registered expectation: ~5,685 new trainable positions/cycle.
        let plan = cfg.update_plan(5685).unwrap();
        assert_eq!(plan.requested_updates, 45);
        assert!(!plan.cap_bound);
        // Even a 3x larger cycle would still fit under the cap.
        assert!(!cfg.update_plan(3 * 5685).unwrap().cap_bound);
    }

    /// Smoke v2 realizes the adopted post-smoke contract (D45 arena, D47
    /// K = 2, D48 continuous trainer) and its safety cap does not bind.
    #[test]
    fn f10_smoke_v2_config_is_the_adopted_contract() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../configs/phase4/f10-smoke-v2.toml");
        let cfg = RunConfig::from_toml_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(cfg.collection_shape().unwrap(), (64, 32));
        assert_eq!(cfg.search_leaves_in_flight, 2);
        assert_eq!(cfg.max_inference_batch, 64);
        assert_eq!(cfg.trainer_policy, TrainerPolicy::Continuous);
        assert_eq!(cfg.arena_sample_plies, Some(30));
        assert_eq!(cfg.arena_root_dirichlet_epsilon, 0.25);
        assert_eq!(cfg.lr_schedule(), (27, 267));
        let plan = cfg.update_plan(11_370).unwrap();
        assert_eq!(plan.requested_updates, 89);
        assert!(!plan.cap_bound && !cfg.update_plan(3 * 11_370).unwrap().cap_bound);
        let arena = cfg.arena_config(0, Vec::new(), 32);
        assert_eq!(arena.leaves_in_flight, 2);
    }

    /// The near-mate treatment and control are matched on every scientific
    /// setting except the start source; both are valid and new identities.
    #[test]
    fn nearmate_pilot_configs_are_valid_and_matched() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let mut treat = RunConfig::from_toml_str(
            &std::fs::read_to_string(root.join("configs/experiments/nearmate-pilot-treat.toml"))
                .unwrap(),
        )
        .unwrap();
        let mut control = RunConfig::from_toml_str(
            &std::fs::read_to_string(root.join("configs/experiments/nearmate-pilot-control.toml"))
                .unwrap(),
        )
        .unwrap();
        // The configs use repo-root-relative paths (they are run from the
        // repository root). Tests run from the crate directory, so resolve the
        // opening suite for the identity hash.
        let openings = root
            .join("configs/openings-v1.toml")
            .to_string_lossy()
            .into_owned();
        treat.opening_suite = Some(openings.clone());
        control.opening_suite = Some(openings);
        treat.ensure_supported().unwrap();
        control.ensure_supported().unwrap();
        assert_eq!(treat.start_fens.as_ref().unwrap().len(), 48);
        assert_eq!(treat.start_fens_fraction, 1.0);
        assert!(treat.endgame_curriculum.is_none());
        assert!(control.start_fens.is_none());
        assert_eq!(control.endgame_curriculum.as_ref().unwrap().fraction, 1.0);
        assert_eq!(
            control.endgame_curriculum.as_ref().unwrap().families,
            vec!["KQvK".to_string(), "KRvK".to_string()]
        );
        // Matched scientific settings; only the start source differs.
        assert_eq!(treat.seed, control.seed);
        assert_eq!(treat.simulations_per_move, control.simulations_per_move);
        assert_eq!(treat.games_per_cycle, control.games_per_cycle);
        assert_eq!(treat.concurrent_games, control.concurrent_games);
        assert_eq!(treat.cycles, control.cycles);
        assert_eq!(treat.argmax_after_ply, control.argmax_after_ply);
        assert_eq!(treat.root_dirichlet_epsilon, control.root_dirichlet_epsilon);
        assert_eq!(
            serde_json::to_value(&treat.model).unwrap(),
            serde_json::to_value(&control.model).unwrap()
        );
        assert_eq!(treat.reference_model_id, control.reference_model_id);
        assert_ne!(
            treat.scientific_config_hash().unwrap(),
            control.scientific_config_hash().unwrap()
        );
        let id = treat.scientific_identity().unwrap();
        assert_eq!(id["start_fens"]["count"], 48);
        assert_eq!(id["start_fens"]["version"], START_FENS_VERSION);
        let cid = control.scientific_identity().unwrap();
        assert!(cid.get("start_fens").is_none());
        assert_eq!(
            cid["endgame_curriculum"]["version"],
            crate::curriculum::ENDGAME_CURRICULUM_VERSION
        );
    }

    /// Pilot 2: treatment and matched strong-side-to-move random control use
    /// the same settings and differ only in the configured start-FEN set.
    #[test]
    fn nearmate_pilot2_configs_are_matched_and_distinct() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let mut treat = RunConfig::from_toml_str(
            &std::fs::read_to_string(root.join("configs/experiments/nearmate-pilot2-treat.toml"))
                .unwrap(),
        )
        .unwrap();
        let mut control = RunConfig::from_toml_str(
            &std::fs::read_to_string(root.join("configs/experiments/nearmate-pilot2-control.toml"))
                .unwrap(),
        )
        .unwrap();
        let openings = root
            .join("configs/openings-v1.toml")
            .to_string_lossy()
            .into_owned();
        treat.opening_suite = Some(openings.clone());
        control.opening_suite = Some(openings);
        treat.ensure_supported().unwrap();
        control.ensure_supported().unwrap();
        assert_eq!(treat.start_fens.as_ref().unwrap().len(), 48);
        assert_eq!(control.start_fens.as_ref().unwrap().len(), 48);
        assert_eq!(treat.start_fens_fraction, 1.0);
        assert_eq!(control.start_fens_fraction, 1.0);
        assert_ne!(
            treat.start_fens_digest().unwrap(),
            control.start_fens_digest().unwrap()
        );
        // Matched settings; only the start set (and run id) differ.
        assert_eq!(treat.seed, control.seed);
        assert_eq!(treat.simulations_per_move, control.simulations_per_move);
        assert_eq!(treat.games_per_cycle, control.games_per_cycle);
        assert_eq!(treat.concurrent_games, control.concurrent_games);
        assert_eq!(treat.cycles, control.cycles);
        assert_eq!(treat.max_updates, control.max_updates);
        assert_eq!(treat.fixed_updates_per_cycle, Some(64));
        assert_eq!(
            treat.fixed_updates_per_cycle,
            control.fixed_updates_per_cycle
        );
        assert_eq!(treat.train_batch, control.train_batch);
        assert_eq!(treat.accumulation_steps, control.accumulation_steps);
        assert_eq!(treat.argmax_after_ply, control.argmax_after_ply);
        assert_eq!(treat.root_dirichlet_epsilon, control.root_dirichlet_epsilon);
        assert_eq!(
            serde_json::to_value(&treat.model).unwrap(),
            serde_json::to_value(&control.model).unwrap()
        );
        assert_eq!(treat.reference_model_id, control.reference_model_id);
        assert_ne!(
            treat.scientific_config_hash().unwrap(),
            control.scientific_config_hash().unwrap()
        );
    }

    #[test]
    fn start_fens_stages_are_validated_and_new_identity() {
        let kq = "8/8/8/4k3/8/8/3Q4/4K3 w - - 0 1";
        let kr = "8/8/8/4k3/8/8/3R4/4K3 w - - 0 1";
        let toml = format!(
            "{}\n[[start_fens_stages]]\ncycles = 1\nfens = [\"{kq}\"]\n\
             [[start_fens_stages]]\ncycles = 1\nfens = [\"{kr}\"]\n",
            base_toml().replace("[model]", "cycles = 2\n[model]")
        );
        let on = RunConfig::from_toml_str(&toml).unwrap();
        on.ensure_supported().unwrap();
        assert_eq!(on.fens_stage_for_cycle(0), 0);
        assert_eq!(on.fens_stage_for_cycle(1), 1);
        assert_eq!(on.fens_stage_for_cycle(2), 1);
        assert!(on.is_start_fens_game(0));
        assert_eq!(on.start_fens_stages_positions().unwrap().len(), 2);
        assert_eq!(
            on.start_fens_stages_digest().unwrap(),
            on.start_fens_stages_digest().unwrap()
        );
        let id = on.scientific_identity().unwrap();
        assert_eq!(id["start_fens_stages"]["count"], 2);
        assert_eq!(
            id["start_fens_stages"]["version"],
            START_FENS_STAGES_VERSION
        );
        assert_eq!(id["start_fens_stages"]["stages"][0]["count"], 1);
        assert!(id.get("start_fens").is_none());

        let bad_sum = format!(
            "{}\n[[start_fens_stages]]\ncycles = 1\nfens = [\"{kq}\"]\n\
             [[start_fens_stages]]\ncycles = 2\nfens = [\"{kr}\"]\n",
            base_toml().replace("[model]", "cycles = 2\n[model]")
        );
        let bad = RunConfig::from_toml_str(&bad_sum).unwrap();
        assert!(
            bad.ensure_supported().is_err(),
            "stage cycle sum must match"
        );
        let mut bad = on.clone();
        bad.start_fens = Some(vec![kq.into()]);
        assert!(bad.ensure_supported().is_err());
        let mut bad = on.clone();
        bad.endgame_curriculum = Some(crate::curriculum::EndgameCurriculum {
            fraction: 0.5,
            families: vec!["KQvK".into()],
        });
        assert!(bad.ensure_supported().is_err());
        let mut bad = on.clone();
        bad.start_fens_stages.as_mut().unwrap()[0].fens.clear();
        assert!(bad.ensure_supported().is_err());
    }

    #[test]
    fn always_candidate_snapshot_is_a_new_identity_only_when_enabled() {
        let base = RunConfig::from_toml_str(base_toml()).unwrap();
        assert_eq!(base.snapshot_policy, SnapshotPolicy::Conservative);
        let toml =
            base_toml().replace("[model]", "snapshot_policy = \"always_candidate\"\n[model]");
        let on = RunConfig::from_toml_str(&toml).unwrap();
        assert_eq!(on.snapshot_policy, SnapshotPolicy::AlwaysCandidate);
        on.ensure_supported().unwrap();
        assert_eq!(
            on.scientific_identity().unwrap()["promotion"]["snapshot_policy"],
            "always_candidate"
        );
        assert_ne!(
            base.scientific_config_hash().unwrap(),
            on.scientific_config_hash().unwrap()
        );
    }

    #[test]
    fn nearmate_pilot3_configs_are_valid_and_matched() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let mut treat = RunConfig::from_toml_str(
            &std::fs::read_to_string(root.join("configs/experiments/nearmate-pilot3-treat.toml"))
                .unwrap(),
        )
        .unwrap();
        let mut control = RunConfig::from_toml_str(
            &std::fs::read_to_string(root.join("configs/experiments/nearmate-pilot3-control.toml"))
                .unwrap(),
        )
        .unwrap();
        let openings = root
            .join("configs/openings-v1.toml")
            .to_string_lossy()
            .into_owned();
        treat.opening_suite = Some(openings.clone());
        control.opening_suite = Some(openings);
        treat.ensure_supported().unwrap();
        control.ensure_supported().unwrap();
        let stages = treat.start_fens_stages.as_ref().unwrap();
        assert_eq!(stages.len(), 3);
        assert_eq!(stages.iter().map(|s| s.cycles).sum::<u32>(), treat.cycles);
        assert_eq!(stages[0].fens.len(), 52);
        assert_eq!(stages[1].fens.len(), 182);
        assert_eq!(stages[2].fens.len(), 384);
        assert_eq!(control.start_fens.as_ref().unwrap().len(), 384);
        assert_eq!(treat.fens_stage_for_cycle(0), 0);
        assert_eq!(treat.fens_stage_for_cycle(2), 1);
        assert_eq!(treat.fens_stage_for_cycle(5), 2);
        assert_eq!(treat.snapshot_policy, SnapshotPolicy::AlwaysCandidate);
        assert_eq!(control.snapshot_policy, SnapshotPolicy::AlwaysCandidate);
        assert_eq!(treat.fixed_updates_per_cycle, Some(64));
        assert_eq!(control.fixed_updates_per_cycle, Some(64));
        assert_eq!(treat.games_per_cycle, control.games_per_cycle);
        assert_eq!(treat.cycles, control.cycles);
        assert_eq!(treat.seed, control.seed);
        assert_eq!(treat.max_updates, control.max_updates);
        assert_ne!(
            treat.scientific_config_hash().unwrap(),
            control.scientific_config_hash().unwrap()
        );
        let id = treat.scientific_identity().unwrap();
        assert_eq!(id["start_fens_stages"]["count"], 3);
        assert!(id.get("start_fens").is_none());
        let cid = control.scientific_identity().unwrap();
        assert_eq!(cid["start_fens"]["count"], 384);
        assert!(cid.get("start_fens_stages").is_none());
    }

    #[test]
    fn nearmate_pilot4_config_is_valid_and_reference_gated() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let mut cfg = RunConfig::from_toml_str(
            &std::fs::read_to_string(root.join("configs/experiments/nearmate-pilot4-treat.toml"))
                .unwrap(),
        )
        .unwrap();
        cfg.opening_suite = Some(
            root.join("configs/openings-v1.toml")
                .to_string_lossy()
                .into_owned(),
        );
        cfg.ensure_supported().unwrap();
        let stages = cfg.start_fens_stages.as_ref().unwrap();
        assert_eq!(stages.len(), 3);
        assert_eq!(stages[0].fens.len(), 134);
        assert_eq!(stages[1].fens.len(), 314);
        assert_eq!(stages[2].fens.len(), 345);
        assert_eq!(stages.iter().map(|s| s.cycles).sum::<u32>(), cfg.cycles);
        assert_eq!(cfg.snapshot_policy, SnapshotPolicy::FrozenReference);
        assert!(cfg.fixed_updates_per_cycle.is_none());
        assert_eq!(cfg.replay_reuse_target, 2.0);
        assert_eq!(cfg.max_updates, 64);
        let id = cfg.scientific_identity().unwrap();
        assert_eq!(id["start_fens_stages"]["count"], 3);
        assert_eq!(id["promotion"]["snapshot_policy"], "frozenreference");
    }

    #[test]
    fn f10_nearmate_pilot5_config_is_valid() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let cfg = RunConfig::from_toml_str(
            &std::fs::read_to_string(root.join("configs/experiments/f10-nearmate-pilot5.toml"))
                .unwrap(),
        )
        .unwrap();
        assert_eq!(cfg.device, "cuda");
        assert_eq!(cfg.model.width, 384);
        assert_eq!(cfg.model.core_blocks, 8);
        assert_eq!(cfg.recurrence, 1);
        assert_eq!(cfg.snapshot_policy, SnapshotPolicy::FrozenReference);
        assert_eq!(
            cfg.reference_model_id.as_deref(),
            Some("e581369ed4756126691b301f27d97b43a536eebc08687ad3aa44d7a755b8eb8f")
        );
        let stages = cfg.start_fens_stages.as_ref().unwrap();
        assert_eq!(
            stages.iter().map(|s| s.fens.len()).collect::<Vec<_>>(),
            vec![134, 314, 345]
        );
        assert_eq!(stages.iter().map(|s| s.cycles).sum::<u32>(), cfg.cycles);
        let eval = RunConfig::from_toml_str(
            &std::fs::read_to_string(root.join("configs/experiments/f10-nearmate-eval.toml"))
                .unwrap(),
        )
        .unwrap();
        assert_eq!(eval.device, "cuda");
        assert_eq!(eval.model.width, 384);
        assert_eq!(eval.simulations_per_move, 16);
    }

    #[test]
    fn f10_nearmate_lowdose_config_is_valid() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let cfg = RunConfig::from_toml_str(
            &std::fs::read_to_string(root.join("configs/experiments/f10-nearmate-lowdose.toml"))
                .unwrap(),
        )
        .unwrap();
        assert_eq!(cfg.device, "cuda");
        assert_eq!(cfg.model.width, 384);
        assert_eq!(cfg.cycles, 8);
        assert_eq!(cfg.games_per_cycle, Some(64));
        assert_eq!(cfg.max_updates, 8);
        assert_eq!(cfg.lr, 3e-5);
        assert_eq!(cfg.snapshot_policy, SnapshotPolicy::FrozenReference);
        let stages = cfg.start_fens_stages.as_ref().unwrap();
        assert_eq!(
            stages.iter().map(|s| s.cycles).collect::<Vec<_>>(),
            vec![3, 3, 2]
        );
        assert_eq!(stages.iter().map(|s| s.cycles).sum::<u32>(), cfg.cycles);
    }

    #[test]
    fn f10_nearmate_sweep_configs_are_valid() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let configs = root.join("configs/experiments");
        let mut seen = 0;
        for entry in std::fs::read_dir(&configs).unwrap() {
            let path = entry.unwrap().path();
            let name = path.file_name().unwrap().to_string_lossy();
            if !name.starts_with("f10-nearmate-sweep-") {
                continue;
            }
            let cfg = RunConfig::from_toml_str(&std::fs::read_to_string(&path).unwrap())
                .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            assert_eq!(cfg.device, "cuda");
            assert_eq!(cfg.model.width, 384);
            assert_eq!(cfg.model.core_blocks, 8);
            assert_eq!(cfg.cycles, 3);
            assert_eq!(cfg.games_per_cycle, Some(32));
            assert!(matches!(cfg.max_updates, 8 | 16));
            assert_eq!(cfg.snapshot_policy, SnapshotPolicy::FrozenReference);
            let stages = cfg.start_fens_stages.as_ref().unwrap();
            assert_eq!(stages.iter().map(|s| s.cycles).sum::<u32>(), 3);
            assert_eq!(
                stages.iter().map(|s| s.fens.len()).collect::<Vec<_>>(),
                vec![134, 314, 345]
            );
            seen += 1;
        }
        assert_eq!(seen, 6, "expected six F10 LR/dose sweep configs");
    }

    /// P4.6 qualification: the smoke v2 contract over 10 cycles with the
    /// pre-registered health stops parsed and a non-binding cap.
    #[test]
    fn f10_qual_config_is_smoke_v2_contract_with_health_stops() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../configs/phase4");
        let qual =
            RunConfig::from_toml_str(&std::fs::read_to_string(dir.join("f10-qual.toml")).unwrap())
                .unwrap();
        let smoke = RunConfig::from_toml_str(
            &std::fs::read_to_string(dir.join("f10-smoke-v2.toml")).unwrap(),
        )
        .unwrap();
        assert_eq!(qual.cycles, 10);
        assert_eq!(qual.health_stops.draw_share_two_cycles, Some(0.85));
        assert_eq!(qual.health_stops.threefold_fifty, Some(0.60));
        assert_eq!(qual.health_stops.truncation, Some(0.25));
        assert_eq!(qual.lr_schedule(), (110, 1100));
        assert!(!qual.update_plan(3 * 16_215).unwrap().cap_bound);
        // Same search, arena, learner and trainer contract as smoke v2.
        assert_eq!(qual.search_leaves_in_flight, smoke.search_leaves_in_flight);
        assert_eq!(qual.trainer_policy, smoke.trainer_policy);
        assert_eq!(qual.arena_sample_plies, smoke.arena_sample_plies);
        assert_eq!(qual.simulations_per_move, smoke.simulations_per_move);
        assert_eq!(
            qual.collection_shape().unwrap(),
            smoke.collection_shape().unwrap()
        );
        assert_eq!(qual.reference_model_id, smoke.reference_model_id);
    }

    /// D45 must not change any identity recorded before it: the original
    /// deterministic, noise-free arena reproduces the smoke's recorded
    /// scientific hash exactly, while an arena exploration variant is a new
    /// identity.
    #[test]
    fn arena_exploration_is_a_new_identity_and_default_is_unchanged() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let mut cfg = RunConfig::from_toml_str(
            &std::fs::read_to_string(root.join("configs/phase4/f10-smoke.toml")).unwrap(),
        )
        .unwrap();
        cfg.opening_suite = Some(
            root.join("configs/openings-v1.toml")
                .to_string_lossy()
                .into_owned(),
        );
        assert_eq!(
            cfg.scientific_config_hash().unwrap(),
            "5548bfaf796a4a3da88da03407ef6ee0e7198b572d30de022d6dae018fa723a3",
            "recorded P4.5 smoke identity must be reproducible"
        );
        let mut sampled = cfg.clone();
        sampled.arena_sample_plies = Some(8);
        assert_ne!(
            sampled.scientific_config_hash().unwrap(),
            cfg.scientific_config_hash().unwrap()
        );
        let arena = sampled.arena_config(3, Vec::new(), 32);
        assert_eq!(arena.sample_plies, Some(8));
        assert_eq!(arena.seed, cfg.seed + 3);
        assert_eq!(arena.root_dirichlet_epsilon, 0.0);
    }

    /// The CUDA fail-fast must accept every versioned NVRTC shared library name
    /// cudarc may try, not just one exact name.
    #[test]
    fn nvrtc_library_names_are_recognized_across_versions() {
        assert!(is_nvrtc_library_name("nvrtc.dll"));
        assert!(is_nvrtc_library_name("nvrtc64.dll"));
        assert!(is_nvrtc_library_name("nvrtc64_12.dll"));
        assert!(is_nvrtc_library_name("nvrtc64_120_0.dll"));
        assert!(is_nvrtc_library_name("libnvrtc.so.12"));
        assert!(is_nvrtc_library_name("libnvrtc.so"));
        assert!(!is_nvrtc_library_name("cudart64_12.dll"));
        assert!(!is_nvrtc_library_name("cublas64_12.dll"));
        assert!(!is_nvrtc_library_name("nvJitLink_120_0.dll"));
    }
}
