//! Bounded run coordinator: COLLECT → AUDIT → TRAIN → EVALUATE → REPORT.
//!
//! One GPU owner is used for self-play; training and arena run after it is shut
//! down, so the single accelerator is never fought over. Every phase is bounded
//! by the config and the wall-clock budget, and interruption leaves a truthful
//! status and a recoverable checkpoint.

use std::collections::BTreeMap;
use std::path::Path;
use std::time::{Duration, Instant};

use burn::prelude::*;
use burn::tensor::backend::AutodiffBackend;

use recur64_core::{GameState, StandardMove};
use recur64_eval::{ArenaResult, OpeningSuite, run_arena};
use recur64_model::checkpoint::{CheckpointMeta, save_training};
use recur64_model::train::adamw;

use crate::SyncEvaluator;
use crate::cancel::CancelToken;
use crate::config::RunConfig;
use crate::inference::{BatchedModel, InferenceConfig, InferenceOwner, MetricsSnapshot};
use crate::learner::{LearnerConfig, TrainReport, train_from_games};
use crate::model_io;
use crate::replay::{GameRecord, ReplayHeader, ReplayWriter, SearchRecord, audit_dir};
use crate::run_dir::{RunDir, RunStatus};
use recur64_search::{Evaluator, SelfPlayConfig, play_game_from};

/// Self-play concurrency and data-health metrics. `peak_in_flight_evaluations`
/// is the direct evidence that games executed *concurrently* rather than
/// sequentially: a configured `active_games`/`cpu_workers` only counts if this
/// rises above 1. The termination/outcome fields are the data-health record
/// required before trusting a learning run.
///
/// Illegal selected actions are impossible by construction: `play_game_from`
/// only applies moves returned by the rules engine's legal-action list, and the
/// replay audit re-verifies legality on read.
#[derive(Debug, Clone, serde::Serialize)]
pub struct SelfPlayMetrics {
    pub games_requested: u64,
    pub games_completed: u64,
    pub failed_games: u64,
    pub concurrent_games: usize,
    pub requested_active_games: u32,
    pub cpu_workers: usize,
    pub games: u64,
    pub plies: u64,
    pub mean_game_plies: f64,
    pub peak_in_flight_evaluations: usize,
    /// Termination label -> count (checkmate, stalemate, threefold_repetition,
    /// fifty_move_rule, insufficient_material, truncated, aborted).
    pub terminations: BTreeMap<String, u64>,
    /// Completed-game results from the board's perspective.
    pub white_wins: u64,
    pub draws: u64,
    pub black_wins: u64,
    /// Games without a terminal result (truncated/aborted); excluded by the
    /// learner and never labelled as draws.
    pub truncated: u64,
    pub draw_share: f64,
    pub repetition_share: f64,
    /// Plies in games with a result (the learner's reuse denominator).
    pub trainable_positions: u64,
    pub trainable_games: u64,
    /// Search-target health over every generated ply and over trainable plies.
    pub target_health: TargetHealth,
    /// Games from the configured start (all games without a curriculum).
    /// Health stops and cross-run comparisons read this subset.
    pub standard_start: StartSubset,
    /// Games from a curriculum start (D51 generated endgames or a configured
    /// fixed start set); `None` without a curriculum.
    pub curriculum: Option<StartSubset>,
    pub inference: MetricsSnapshot,
}

/// Outcome summary for the games of one start kind.
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct StartSubset {
    pub games: u64,
    pub draws: u64,
    pub decisive: u64,
    pub truncated: u64,
    pub draw_share: f64,
    pub mean_game_plies: f64,
    pub terminations: BTreeMap<String, u64>,
    /// Wins by the side with more material at the start, and by the other
    /// side (curriculum conversion; both 0 for balanced starts).
    pub stronger_side_wins: u64,
    pub weaker_side_wins: u64,
}

impl StartSubset {
    fn push(&mut self, r: &GameRecord) {
        self.games += 1;
        *self.terminations.entry(r.termination.clone()).or_insert(0) += 1;
        self.mean_game_plies += r.plies.len() as f64;
        match r.outcome {
            Some(1) => self.draws += 1,
            Some(o) => {
                self.decisive += 1;
                let balance = GameState::from_fen(&r.start_fen)
                    .map(|s| recur64_core::material_balance(s.board()))
                    .unwrap_or(0);
                let white_won = o == 0;
                if balance != 0 {
                    if (balance > 0) == white_won {
                        self.stronger_side_wins += 1;
                    } else {
                        self.weaker_side_wins += 1;
                    }
                }
            }
            None => self.truncated += 1,
        }
    }

    fn finish(mut self) -> Self {
        let n = self.games.max(1) as f64;
        self.draw_share = self.draws as f64 / n;
        self.mean_game_plies /= n;
        self
    }

    /// `(threefold + fifty-move) / games`.
    pub fn threefold_fifty_share(&self) -> f64 {
        let t = |k: &str| self.terminations.get(k).copied().unwrap_or(0);
        (t("threefold_repetition") + t("fifty_move_rule")) as f64 / self.games.max(1) as f64
    }

    pub fn truncation_share(&self) -> f64 {
        self.truncated as f64 / self.games.max(1) as f64
    }
}

/// Split records into standard-start and curriculum games (by game id).
fn start_subsets(cfg: &RunConfig, records: &[GameRecord]) -> (StartSubset, Option<StartSubset>) {
    let mut standard = StartSubset::default();
    let mut curriculum = StartSubset::default();
    for r in records {
        if cfg.is_curriculum_game(r.game_id) {
            curriculum.push(r);
        } else {
            standard.push(r);
        }
    }
    let enabled = cfg.endgame_curriculum.is_some()
        || cfg.start_fens.is_some()
        || cfg.start_fens_stages.is_some();
    (standard.finish(), enabled.then(|| curriculum.finish()))
}

/// Mean visit-target entropy and top-1 share over a set of plies.
#[derive(Debug, Clone, Copy, Default, serde::Serialize)]
pub struct TargetStats {
    pub positions: u64,
    pub mean_entropy: f64,
    pub mean_top1_visit_share: f64,
}

/// Target health for all generated plies and for the plies the learner can
/// actually use (games with a result). Computed post hoc from records.
#[derive(Debug, Clone, Copy, Default, serde::Serialize)]
pub struct TargetHealth {
    pub all: TargetStats,
    pub trainable: TargetStats,
}

/// Compute [`TargetHealth`] from game records (no search hot-loop cost).
pub fn target_health(records: &[GameRecord]) -> TargetHealth {
    let mut sums = [(0u64, 0f64, 0f64); 2];
    for game in records {
        for ply in &game.plies {
            let entropy = -ply
                .target
                .iter()
                .map(|(_, p)| {
                    let p = *p as f64;
                    if p > 0.0 { p * p.ln() } else { 0.0 }
                })
                .sum::<f64>();
            let top1 = ply
                .target
                .iter()
                .map(|(_, p)| *p as f64)
                .fold(0.0, f64::max);
            let slots: &[usize] = if game.outcome.is_some() {
                &[0, 1]
            } else {
                &[0]
            };
            for &i in slots {
                sums[i].0 += 1;
                sums[i].1 += entropy;
                sums[i].2 += top1;
            }
        }
    }
    let stats = |(n, e, t): (u64, f64, f64)| TargetStats {
        positions: n,
        mean_entropy: e / n.max(1) as f64,
        mean_top1_visit_share: t / n.max(1) as f64,
    };
    TargetHealth {
        all: stats(sums[0]),
        trainable: stats(sums[1]),
    }
}

/// Build self-play metrics from collected game records.
pub(crate) fn selfplay_metrics(
    cfg: &RunConfig,
    records: &[GameRecord],
    inference: MetricsSnapshot,
) -> SelfPlayMetrics {
    let mut terminations: BTreeMap<String, u64> = BTreeMap::new();
    let (mut white_wins, mut draws, mut black_wins, mut truncated) = (0u64, 0u64, 0u64, 0u64);
    for r in records {
        *terminations.entry(r.termination.clone()).or_insert(0) += 1;
        match r.outcome {
            Some(0) => white_wins += 1,
            Some(1) => draws += 1,
            Some(2) => black_wins += 1,
            _ => truncated += 1,
        }
    }
    let plies: u64 = records.iter().map(|r| r.plies.len() as u64).sum();
    let games = records.len() as u64;
    let (standard_start, curriculum) = start_subsets(cfg, records);
    let repetition_share = terminations
        .get("threefold_repetition")
        .copied()
        .unwrap_or(0) as f64
        / games.max(1) as f64;
    SelfPlayMetrics {
        games_requested: cfg.collection_shape().map(|s| s.0 as u64).unwrap_or(0),
        games_completed: games,
        failed_games: 0,
        concurrent_games: cfg.collection_shape().map(|s| s.1).unwrap_or(0),
        requested_active_games: cfg.active_games,
        cpu_workers: cfg.cpu_workers,
        games,
        plies,
        mean_game_plies: if games == 0 {
            0.0
        } else {
            plies as f64 / games as f64
        },
        peak_in_flight_evaluations: inference.peak_in_flight,
        terminations,
        white_wins,
        draws,
        black_wins,
        truncated,
        draw_share: draws as f64 / games.max(1) as f64,
        repetition_share,
        trainable_positions: records
            .iter()
            .filter(|g| g.outcome.is_some())
            .map(|g| g.plies.len() as u64)
            .sum(),
        trainable_games: games - truncated,
        target_health: target_health(records),
        standard_start,
        curriculum,
        inference,
    }
}

/// Outcome of a bounded run.
#[derive(Debug, Clone, serde::Serialize)]
pub struct RunReport {
    pub run_id: String,
    pub status: String,
    pub games_collected: u64,
    pub audit_ok: bool,
    pub audit_errors: Vec<String>,
    pub train: Option<TrainReport>,
    pub arena: Option<ArenaResult>,
    pub reference_model_id: String,
    pub candidate_model_id: String,
    pub inference: Option<MetricsSnapshot>,
    pub selfplay: Option<SelfPlayMetrics>,
    pub elapsed_secs: f64,
}

fn read_model_id(dir: &Path) -> String {
    let path = dir.join("meta.json");
    std::fs::read(path)
        .ok()
        .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
        .and_then(|v| {
            v.get("model_id")
                .and_then(|m| m.as_str())
                .map(|s| s.to_string())
        })
        .unwrap_or_default()
}

/// Play `cfg.active_games` games with `cfg.active_games` concurrent worker
/// threads, pulling game indices from a shared atomic queue. `active_games` is
/// therefore the real concurrency: many leaf requests are in flight and the
/// batcher can coalesce them.
///
/// Both `run` and `collect_only` use this single path, so a configured
/// concurrency value always means real concurrent execution. (The Phase 2
/// `collect_only` played games sequentially, and the Phase 2 coordinator
/// bounded concurrency by `cpu_workers`, producing tiny batches.)
pub(crate) fn collect_parallel(
    cfg: &RunConfig,
    evaluator: &dyn Evaluator,
    cancel: &CancelToken,
    deadline: Instant,
    game_id_base: u64,
) -> anyhow::Result<Vec<GameRecord>> {
    collect_parallel_diag(cfg, evaluator, cancel, deadline, game_id_base).map(|(r, _)| r)
}

/// Root-search diagnostics for one collection, from the exact priors used
/// during self-play (see [`recur64_search::RootSearchDiag`]). Aggregated
/// before serialization; Replay V1 is unchanged.
#[derive(Debug, Clone, Copy, Default, serde::Serialize)]
pub struct RootSearchStats {
    pub plies: u64,
    /// Exploration noise alone: KL(noisy root prior || network policy).
    pub mean_kl_noisy_vs_network: f64,
    pub argmax_changed_by_noise: f64,
    /// Tree-search movement after noise: KL(visit target || noisy root prior).
    pub mean_kl_target_vs_noisy: f64,
    pub argmax_changed_by_search: f64,
    /// Total: KL(visit target || network policy) (noise + search).
    pub mean_kl_target_vs_network: f64,
    pub argmax_changed_total: f64,
    /// Mean |network value| and |backed-up root value| at searched roots.
    pub mean_abs_network_value: f64,
    pub mean_abs_root_value: f64,
    /// D50 solver engagement (counts; always 0 without the solver).
    pub roots_with_proven_move: u64,
    pub roots_proven_win: u64,
    pub moves_by_proven_win: u64,
}

impl RootSearchStats {
    fn from_sums(d: &recur64_search::RootSearchDiag) -> Self {
        let n = d.plies.max(1) as f64;
        Self {
            plies: d.plies,
            mean_kl_noisy_vs_network: d.kl_noisy_vs_network / n,
            argmax_changed_by_noise: d.argmax_changed_by_noise as f64 / n,
            mean_kl_target_vs_noisy: d.kl_target_vs_noisy / n,
            argmax_changed_by_search: d.argmax_changed_by_search as f64 / n,
            mean_kl_target_vs_network: d.kl_target_vs_network / n,
            argmax_changed_total: d.argmax_changed_total as f64 / n,
            mean_abs_network_value: d.abs_network_value / n,
            mean_abs_root_value: d.abs_root_value / n,
            roots_with_proven_move: d.roots_with_proven_move,
            roots_proven_win: d.roots_proven_win,
            moves_by_proven_win: d.moves_by_proven_win,
        }
    }
}

/// Root-search diagnostics over all searched plies and over plies of games
/// with a result (trainable).
#[derive(Debug, Clone, Copy, Default, serde::Serialize)]
pub struct RootSearchSummary {
    pub all: RootSearchStats,
    pub trainable: RootSearchStats,
}

/// [`collect_parallel`] that also returns root-search diagnostics.
/// Salt mixed into the start-set index so it has its own stream.
const START_FENS_SEED_SALT: u64 = 0x4E4D_5354_0000_0001;

fn start_fens_index(seed: u64, game_id: u64, len: usize) -> usize {
    debug_assert!(len > 0);
    let mut rng = recur64_search::Rng::new(seed ^ START_FENS_SEED_SALT ^ game_id);
    (rng.next_u64() % len as u64) as usize
}

pub(crate) fn collect_parallel_diag(
    cfg: &RunConfig,
    evaluator: &dyn Evaluator,
    cancel: &CancelToken,
    deadline: Instant,
    game_id_base: u64,
) -> anyhow::Result<(Vec<GameRecord>, RootSearchSummary)> {
    let diag_all = std::sync::Mutex::new(recur64_search::RootSearchDiag::default());
    let diag_trainable = std::sync::Mutex::new(recur64_search::RootSearchDiag::default());
    let sp = SelfPlayConfig {
        simulations_per_move: cfg.simulations_per_move,
        c_puct: cfg.c_puct,
        temperature: cfg.temperature,
        ply_cap: cfg.ply_cap,
        recurrence: cfg.recurrence,
        argmax_after_ply: cfg.argmax_after_ply,
        root_dirichlet_alpha: cfg.root_dirichlet_alpha,
        root_dirichlet_epsilon: cfg.root_dirichlet_epsilon,
        search_leaves_in_flight: cfg.search_leaves_in_flight,
        search_solver: cfg.search_solver,
    };
    let search_record = SearchRecord {
        simulations: cfg.simulations_per_move,
        c_puct: cfg.c_puct,
        temperature: cfg.temperature,
        recurrence: cfg.recurrence,
    };

    let (games_total, concurrency) = cfg.collection_shape()?;
    let games_total = games_total as usize;
    let start_state = match &cfg.start_fen {
        Some(f) => GameState::from_fen(f)
            .map_err(|e| anyhow::anyhow!("invalid configured start_fen: {e}"))?,
        None => GameState::startpos(),
    };
    let start_fens = match &cfg.start_fens {
        Some(_) => {
            let positions = cfg.start_fens_positions()?;
            anyhow::ensure!(!positions.is_empty(), "start_fens must not be empty");
            Some(std::sync::Arc::new(positions))
        }
        None => None,
    };
    let start_fens_stages = match &cfg.start_fens_stages {
        Some(_) => {
            let stages = cfg.start_fens_stages_positions()?;
            anyhow::ensure!(!stages.is_empty(), "start_fens_stages must not be empty");
            Some(std::sync::Arc::new(stages))
        }
        None => None,
    };
    let cycle = if games_total > 0 {
        game_id_base / games_total as u64
    } else {
        0
    };
    let next = std::sync::atomic::AtomicU64::new(0);
    let mut records: Vec<GameRecord> = Vec::new();

    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for _ in 0..concurrency {
            let ev = evaluator;
            let cancel = cancel.clone();
            let search_record = search_record.clone();
            let seed = cfg.seed;
            let start_state = start_state.clone();
            let start_fens = start_fens.clone();
            let start_fens_stages = start_fens_stages.clone();
            let next = &next;
            let (diag_all, diag_trainable) = (&diag_all, &diag_trainable);
            handles.push(scope.spawn(move || {
                let mut out = Vec::new();
                let mut failures = Vec::new();
                loop {
                    if cancel.is_cancelled() || Instant::now() > deadline {
                        break;
                    }
                    let game_index =
                        next.fetch_add(1, std::sync::atomic::Ordering::SeqCst) as usize;
                    if game_index >= games_total {
                        break;
                    }
                    // `game_id_base` advances between pilot cycles. Derive the
                    // RNG seed from the global id as well, otherwise every
                    // cycle deterministically repeats the first cycle's games.
                    let game_id = game_id_base.wrapping_add(game_index as u64);
                    let game_seed = selfplay_game_seed(seed, game_id);
                    let mut rng = recur64_search::Rng::new(game_seed);
                    // Curriculum starts: D51 generated endgames or a fixed
                    // configured set (e.g. verified near-mate train positions).
                    let start = if let Some(c) = &cfg.endgame_curriculum {
                        if c.is_curriculum_game(game_id) {
                            match c.start_position(seed, game_id) {
                                Ok(s) => s,
                                Err(e) => {
                                    failures.push(format!("game {game_id}: curriculum: {e}"));
                                    continue;
                                }
                            }
                        } else {
                            start_state.clone()
                        }
                    } else if let Some(stages) = &start_fens_stages {
                        if cfg.is_start_fens_game(game_id) {
                            let stage = cfg.fens_stage_for_cycle(cycle);
                            let fens = &stages[stage];
                            fens[start_fens_index(seed, game_id, fens.len())].clone()
                        } else {
                            start_state.clone()
                        }
                    } else if let Some(fens) = &start_fens {
                        if cfg.is_start_fens_game(game_id) {
                            fens[start_fens_index(seed, game_id, fens.len())].clone()
                        } else {
                            start_state.clone()
                        }
                    } else {
                        start_state.clone()
                    };
                    match play_game_from(ev, &sp, &mut rng, start) {
                        Ok(mut g) => {
                            g.seed = game_seed;
                            diag_all.lock().expect("diag mutex").add(&g.root_diag);
                            if g.outcome.is_some() {
                                diag_trainable.lock().expect("diag mutex").add(&g.root_diag);
                            }
                            out.push(GameRecord::from_selfplay(
                                game_id,
                                &g,
                                search_record.clone(),
                            ));
                        }
                        Err(e) => failures.push(format!("game {game_id}: {e}")),
                    }
                }
                (out, failures)
            }));
        }
        let mut errors = Vec::new();
        for h in handles {
            match h.join() {
                Ok((mut v, mut failures)) => {
                    records.append(&mut v);
                    errors.append(&mut failures);
                }
                Err(_) => errors.push("self-play worker panicked".to_string()),
            }
        }
        if !errors.is_empty() {
            return Err(anyhow::anyhow!(
                "{} self-play games failed: {}",
                errors.len(),
                errors
                    .iter()
                    .take(4)
                    .cloned()
                    .collect::<Vec<_>>()
                    .join("; ")
            ));
        }
        Ok(())
    })?;
    let summary = RootSearchSummary {
        all: RootSearchStats::from_sums(&diag_all.into_inner().expect("diag mutex")),
        trainable: RootSearchStats::from_sums(&diag_trainable.into_inner().expect("diag mutex")),
    };
    Ok((records, summary))
}

fn selfplay_game_seed(base_seed: u64, global_game_id: u64) -> u64 {
    base_seed.wrapping_add(global_game_id)
}

/// Run the bounded vertical slice.
pub fn run<B: AutodiffBackend>(
    cfg: &RunConfig,
    run_dir: &RunDir,
    cancel: &CancelToken,
) -> anyhow::Result<RunReport> {
    let started = Instant::now();
    let deadline = started + Duration::from_secs(cfg.run_budget_minutes.max(1) * 60);
    run_dir.write_config_and_metadata(cfg)?;

    let b_device: B::Device = Default::default();
    let inner_device: Device<B::InnerBackend> = Default::default();
    B::seed(&b_device, cfg.seed);

    // --- Save the reference checkpoint (fresh Micro weights). ---
    let reference_model = model_io::build::<B>(&cfg.model, &b_device)?;
    let reference_optim = adamw::<B, _>();
    let meta = CheckpointMeta::new(
        cfg.model.clone(),
        cfg.recurrence,
        false,
        0,
        cfg.lr,
        cfg.seed,
        0,
        format!("{} ({})", cfg.device, cfg.precision),
        cfg.precision.clone(),
    );
    let mut meta = meta;
    meta.run_id = cfg.run_id.clone();
    meta.git_revision = option_env!("RECUR64_GIT_SHA").map(str::to_owned);
    save_training(
        &run_dir.reference_ckpt(),
        &reference_model,
        &reference_optim,
        &meta,
    )?;
    let reference_model_id = read_model_id(&run_dir.reference_ckpt());

    if cancel.is_cancelled() {
        run_dir.update_status(
            cfg,
            RunStatus::Interrupted,
            Some("cancelled before collect".into()),
        )?;
        return Ok(interrupted_report(cfg, started, reference_model_id));
    }

    // --- COLLECT ---
    let mut header = ReplayHeader::new(
        cfg.run_id.clone(),
        reference_model_id.clone(),
        format!("{} ({})", cfg.device, cfg.precision),
        cfg.precision.clone(),
    );
    header.git_revision = option_env!("RECUR64_GIT_SHA").map(str::to_owned);
    let inference_model =
        model_io::load::<B::InnerBackend>(&run_dir.reference_ckpt(), &cfg.model, &inner_device)?;
    let batched = BatchedModel::new(inference_model, cfg.recurrence, inner_device.clone());
    let owner = InferenceOwner::spawn(
        batched,
        InferenceConfig {
            max_batch: cfg.max_inference_batch,
            batch_timeout: Duration::from_micros(cfg.batch_timeout_us),
            ..InferenceConfig::default()
        },
    );
    let evaluator = owner.evaluator();

    let records = collect_parallel(cfg, &evaluator, cancel, deadline, 0)?;

    let inference_metrics = owner.metrics().snapshot();
    owner.shutdown();
    let selfplay = selfplay_metrics(cfg, &records, inference_metrics.clone());

    let mut writer = ReplayWriter::new(&run_dir.replay(), header, cfg.shard_max_games)?;
    for r in records {
        writer.push(r)?;
    }
    let manifest = writer.finish()?;
    let games_collected = manifest.games;

    if cancel.is_cancelled() {
        run_dir.update_status(
            cfg,
            RunStatus::Interrupted,
            Some(format!(
                "cancelled during collect; {games_collected} games published"
            )),
        )?;
        let mut report = interrupted_report(cfg, started, reference_model_id);
        report.games_collected = games_collected;
        report.inference = Some(inference_metrics);
        report.selfplay = Some(selfplay);
        return Ok(report);
    }

    // --- AUDIT ---
    let audit = audit_dir(&run_dir.replay())?;
    if !audit.ok() {
        run_dir.update_status(cfg, RunStatus::Failed, Some("replay audit failed".into()))?;
        anyhow::bail!("replay audit failed: {:?}", audit.errors);
    }

    // --- TRAIN ---
    let all_games = crate::replay::ReplayReader::open(&run_dir.replay())?.read_all_games()?;
    let new_trainable_positions: u64 = all_games
        .iter()
        .filter(|g| g.outcome.is_some())
        .map(|g| g.plies.len() as u64)
        .sum();
    let (scheduled_updates, _) = cfg.reuse_updates(new_trainable_positions)?;
    let (warmup_updates, planned_updates) = cfg.lr_schedule();
    let train_model = model_io::load::<B>(&run_dir.reference_ckpt(), &cfg.model, &b_device)?;
    let mut optim = adamw::<B, _>();
    let learner_cfg = LearnerConfig {
        batch_size: cfg.train_batch,
        accumulation_steps: cfg.accumulation_steps,
        max_updates: scheduled_updates,
        lr: cfg.lr,
        warmup_updates,
        planned_updates,
        start_update: 0,
        recurrence: cfg.recurrence,
        seed: cfg.seed,
        deadline: Some(deadline),
        current_cycle_first_game_id: Some(0),
        games_per_cycle: cfg.collection_shape()?.0 as u64,
    };
    let (train_report, candidate_model_id) =
        match train_from_games(train_model, &mut optim, &all_games, &learner_cfg, &b_device) {
            Ok((trained, report)) => {
                let mut cand_meta = CheckpointMeta::new(
                    cfg.model.clone(),
                    cfg.recurrence,
                    false,
                    report.updates as u64,
                    cfg.lr,
                    cfg.seed,
                    0,
                    format!("{} ({})", cfg.device, cfg.precision),
                    cfg.precision.clone(),
                );
                cand_meta.run_id = cfg.run_id.clone();
                cand_meta.git_revision = option_env!("RECUR64_GIT_SHA").map(str::to_owned);
                cand_meta.update_counter = report.updates as u64;
                save_training(&run_dir.candidate_ckpt(), &trained, &optim, &cand_meta)?;
                (Some(report), read_model_id(&run_dir.candidate_ckpt()))
            }
            Err(e) if e.contains("no trainable examples") => {
                // No completed games produced a result; publish the reference as
                // the candidate and report that no training occurred.
                let reference_model =
                    model_io::load::<B>(&run_dir.reference_ckpt(), &cfg.model, &b_device)?;
                let mut cand_meta = CheckpointMeta::new(
                    cfg.model.clone(),
                    cfg.recurrence,
                    false,
                    0,
                    cfg.lr,
                    cfg.seed,
                    0,
                    format!("{} ({})", cfg.device, cfg.precision),
                    cfg.precision.clone(),
                );
                cand_meta.run_id = cfg.run_id.clone();
                cand_meta.git_revision = option_env!("RECUR64_GIT_SHA").map(str::to_owned);
                save_training(
                    &run_dir.candidate_ckpt(),
                    &reference_model,
                    &optim,
                    &cand_meta,
                )?;
                (None, read_model_id(&run_dir.candidate_ckpt()))
            }
            Err(e) => return Err(anyhow::anyhow!(e)),
        };

    // --- EVALUATE ---
    let ref_infer =
        model_io::load::<B::InnerBackend>(&run_dir.reference_ckpt(), &cfg.model, &inner_device)?;
    let cand_infer =
        model_io::load::<B::InnerBackend>(&run_dir.candidate_ckpt(), &cfg.model, &inner_device)?;
    let ref_ev = SyncEvaluator::new(ref_infer, cfg.recurrence, inner_device.clone());
    let cand_ev = SyncEvaluator::new(cand_infer, cfg.recurrence, inner_device);
    let openings = match &cfg.opening_suite {
        Some(p) => OpeningSuite::load(std::path::Path::new(p))?.openings,
        None => Vec::new(),
    };
    let arena_cfg = cfg.arena_config(0, openings, 1);
    let arena = run_arena(
        &ref_ev,
        &cand_ev,
        &reference_model_id,
        &candidate_model_id,
        &arena_cfg,
    )?;

    // --- REPORT ---
    let report = RunReport {
        run_id: cfg.run_id.clone(),
        status: "completed".to_string(),
        games_collected,
        audit_ok: true,
        audit_errors: Vec::new(),
        train: train_report,
        arena: Some(arena),
        reference_model_id,
        candidate_model_id,
        inference: Some(inference_metrics),
        selfplay: Some(selfplay),
        elapsed_secs: started.elapsed().as_secs_f64(),
    };
    write_report(run_dir, &report)?;
    run_dir.update_status(cfg, RunStatus::Completed, None)?;
    Ok(report)
}

fn interrupted_report(cfg: &RunConfig, started: Instant, reference_model_id: String) -> RunReport {
    RunReport {
        run_id: cfg.run_id.clone(),
        status: "interrupted".to_string(),
        games_collected: 0,
        audit_ok: false,
        audit_errors: Vec::new(),
        train: None,
        arena: None,
        reference_model_id,
        candidate_model_id: String::new(),
        inference: None,
        selfplay: None,
        elapsed_secs: started.elapsed().as_secs_f64(),
    }
}

/// Write `report/report.json` and `report/report.md`.
pub fn write_report(run_dir: &RunDir, report: &RunReport) -> anyhow::Result<()> {
    std::fs::create_dir_all(run_dir.report())?;
    std::fs::write(
        run_dir.report().join("report.json"),
        serde_json::to_vec_pretty(report)?,
    )?;

    let mut md = String::from("# Recur64 run report\n\n");
    md.push_str(&format!("- run_id: {}\n", report.run_id));
    md.push_str(&format!("- status: {}\n", report.status));
    md.push_str(&format!("- games collected: {}\n", report.games_collected));
    md.push_str(&format!("- audit ok: {}\n", report.audit_ok));
    md.push_str(&format!(
        "- reference model: {}\n- candidate model: {}\n",
        report.reference_model_id, report.candidate_model_id
    ));
    if let Some(t) = &report.train {
        md.push_str(&format!(
            "- train: {} examples, {} updates, loss {:.4} -> {:.4}\n",
            t.examples, t.updates, t.first_loss, t.last_loss
        ));
    }
    if let Some(a) = &report.arena {
        md.push_str(&format!(
            "- arena: {} games, W/D/L {}/{}/{}, truncated {}, candidate score {:.3}\n",
            a.games, a.candidate_wins, a.draws, a.reference_wins, a.truncated, a.candidate_score
        ));
    }
    if let Some(m) = &report.inference {
        md.push_str(&format!(
            "- inference: {} requests, {} batches, mean batch {:.2} (p95 {}), queue wait p95 {} us\n",
            m.submitted, m.batches, m.batch_size_mean, m.batch_size_p95, m.queue_wait_us_p95
        ));
    }
    if let Some(s) = &report.selfplay {
        md.push_str(&format!(
            "- selfplay: {} games, {} plies, mean {:.1} plies/game, active_games {} / workers {}, peak in-flight evals {}\n",
            s.games,
            s.plies,
            s.mean_game_plies,
            s.requested_active_games,
            s.cpu_workers,
            s.peak_in_flight_evaluations
        ));
        md.push_str(&format!(
            "- results: W/D/L {}/{}/{}, truncated {}\n",
            s.white_wins, s.draws, s.black_wins, s.truncated
        ));
        let terms: Vec<String> = s
            .terminations
            .iter()
            .map(|(k, v)| format!("{k}={v}"))
            .collect();
        md.push_str(&format!("- terminations: {}\n", terms.join(", ")));
        md.push_str(&format!(
            "- concurrency: batch mean {:.2} / p50 {} / p95 {} / max {}\n",
            s.inference.batch_size_mean,
            s.inference.batch_size_p50,
            s.inference.batch_size_p95,
            s.inference.batch_size_max
        ));
    }
    md.push_str(&format!("- elapsed: {:.1}s\n", report.elapsed_secs));
    std::fs::write(run_dir.report().join("report.md"), md)?;
    Ok(())
}

/// Helper for the `selfplay` CLI: play games and write replay without training.
/// Uses the same parallel collect path as `run`, so `active_games`/`cpu_workers`
/// reflect real concurrent execution.
pub fn collect_only<B: AutodiffBackend>(
    cfg: &RunConfig,
    replay_dir: &Path,
    cancel: &CancelToken,
) -> anyhow::Result<SelfPlayMetrics> {
    let inner_device: Device<B::InnerBackend> = Default::default();
    let b_device: B::Device = Default::default();
    let reference_model = model_io::build::<B>(&cfg.model, &b_device)?;
    let reference_optim = adamw::<B, _>();
    let mut meta = CheckpointMeta::new(
        cfg.model.clone(),
        cfg.recurrence,
        false,
        0,
        cfg.lr,
        cfg.seed,
        0,
        format!("{} ({})", cfg.device, cfg.precision),
        cfg.precision.clone(),
    );
    meta.run_id = cfg.run_id.clone();
    meta.git_revision = option_env!("RECUR64_GIT_SHA").map(str::to_owned);
    let tmp_ckpt = replay_dir.join("_ref");
    save_training(&tmp_ckpt, &reference_model, &reference_optim, &meta)?;
    let model_id = read_model_id(&tmp_ckpt);
    let header = ReplayHeader::new(
        cfg.run_id.clone(),
        model_id,
        format!("{} ({})", cfg.device, cfg.precision),
        cfg.precision.clone(),
    );

    let inference_model = model_io::load::<B::InnerBackend>(&tmp_ckpt, &cfg.model, &inner_device)?;
    let batched = BatchedModel::new(inference_model, cfg.recurrence, inner_device.clone());
    let owner = InferenceOwner::spawn(
        batched,
        InferenceConfig {
            max_batch: cfg.max_inference_batch,
            batch_timeout: Duration::from_micros(cfg.batch_timeout_us),
            ..InferenceConfig::default()
        },
    );
    let ev = owner.evaluator();
    let deadline = Instant::now() + Duration::from_secs(cfg.run_budget_minutes.max(1) * 60);
    let records = collect_parallel(cfg, &ev, cancel, deadline, 0)?;
    let inference_metrics = owner.metrics().snapshot();
    owner.shutdown();

    let metrics = selfplay_metrics(cfg, &records, inference_metrics);
    let mut writer = ReplayWriter::new(replay_dir, header, cfg.shard_max_games)?;
    for r in records {
        writer.push(r)?;
    }
    let manifest = writer.finish()?;
    let _ = std::fs::remove_dir_all(&tmp_ckpt);
    Ok(SelfPlayMetrics {
        games: manifest.games,
        ..metrics
    })
}

/// Reconstruct a game's UCI move list (used by tests and diagnostics).
pub fn game_uci_moves(record: &GameRecord) -> anyhow::Result<Vec<String>> {
    let mut state = GameState::from_fen(&record.start_fen)?;
    let mut out = Vec::new();
    for ply in &record.plies {
        let id = recur64_core::ActionId::from_index(ply.selected as u32)?;
        let perspective = state.perspective();
        let (from, to, promo) = id.to_physical(perspective);
        let promotion = if promo.is_none() { None } else { Some(promo) };
        let mv = StandardMove::new(from, to, promotion);
        out.push(mv.to_uci());
        state.apply(mv)?;
    }
    Ok(out)
}

#[cfg(test)]
mod collection_tests {
    use super::*;
    use recur64_search::{EvalError, EvalRequest, EvalResult};
    struct Failing;
    impl Evaluator for Failing {
        fn evaluate(&self, _: EvalRequest<'_>) -> Result<EvalResult, EvalError> {
            Err(EvalError::Backend("injected failure".into()))
        }
    }
    fn cfg() -> RunConfig {
        RunConfig::from_toml_str("run_id = 'test'\ngames_per_cycle = 2\nconcurrent_games = 2\n[model]\nwidth = 32\nheads = 4\nffn = 64\ninput_blocks = 0\ncore_blocks = 1\noutput_blocks = 0\n").unwrap()
    }
    #[test]
    fn start_fens_games_start_from_the_configured_set_and_are_split() {
        let mut config = cfg();
        config.games_per_cycle = Some(8);
        config.concurrent_games = Some(4);
        config.cpu_workers = 4;
        config.simulations_per_move = 4;
        config.ply_cap = 16;
        let kq = "8/8/8/4k3/8/8/3Q4/4K3 w - - 0 1";
        let kr = "8/8/8/4k3/8/8/3R4/4K3 w - - 0 1";
        config.start_fens = Some(vec![kq.into(), kr.into()]);
        config.start_fens_fraction = 0.5;
        let set: std::collections::HashSet<String> = config
            .start_fens
            .as_ref()
            .unwrap()
            .iter()
            .cloned()
            .collect();
        let ev = recur64_search::FixedEvaluator::uniform(0.0);
        let deadline = Instant::now() + Duration::from_secs(60);
        let (records, _) =
            collect_parallel_diag(&config, &ev, &CancelToken::new(), deadline, 8).unwrap();
        assert_eq!(records.len(), 8);
        let startpos = GameState::startpos().to_fen();
        let mut curriculum_games = 0;
        for r in &records {
            if config.is_start_fens_game(r.game_id) {
                assert!(set.contains(&r.start_fen), "{}", r.start_fen);
                curriculum_games += 1;
            } else {
                assert_eq!(r.start_fen, startpos);
            }
        }
        assert_eq!(curriculum_games, 4);
        let m = selfplay_metrics(
            &config,
            &records,
            crate::inference::InferenceMetrics::default().snapshot(),
        );
        assert_eq!(m.standard_start.games, 4);
        assert_eq!(m.curriculum.expect("curriculum subset").games, 4);

        // Fraction 1.0: every game comes from the set.
        config.start_fens_fraction = 1.0;
        let (records, _) =
            collect_parallel_diag(&config, &ev, &CancelToken::new(), deadline, 16).unwrap();
        assert_eq!(records.len(), 8);
        assert!(records.iter().all(|r| set.contains(&r.start_fen)));
        let m = selfplay_metrics(
            &config,
            &records,
            crate::inference::InferenceMetrics::default().snapshot(),
        );
        assert_eq!(m.standard_start.games, 0);
        assert_eq!(m.curriculum.expect("curriculum subset").games, 8);
    }

    #[test]
    fn staged_start_fens_select_by_cycle() {
        let mut config = cfg();
        config.cycles = 2;
        config.games_per_cycle = Some(2);
        config.concurrent_games = Some(2);
        config.cpu_workers = 2;
        config.simulations_per_move = 4;
        config.ply_cap = 16;
        let kq = "8/8/8/4k3/8/8/3Q4/4K3 w - - 0 1";
        let kr = "8/8/8/4k3/8/8/3R4/4K3 w - - 0 1";
        config.start_fens_stages = Some(vec![
            crate::config::StartFensStage {
                cycles: 1,
                fens: vec![kq.into()],
            },
            crate::config::StartFensStage {
                cycles: 1,
                fens: vec![kr.into()],
            },
        ]);
        let ev = recur64_search::FixedEvaluator::uniform(0.0);
        let deadline = Instant::now() + Duration::from_secs(60);
        let (cycle0, _) =
            collect_parallel_diag(&config, &ev, &CancelToken::new(), deadline, 0).unwrap();
        let (cycle1, _) =
            collect_parallel_diag(&config, &ev, &CancelToken::new(), deadline, 2).unwrap();
        assert_eq!(cycle0.len(), 2);
        assert_eq!(cycle1.len(), 2);
        assert!(cycle0.iter().all(|r| r.start_fen == kq));
        assert!(cycle1.iter().all(|r| r.start_fen == kr));
        let m = selfplay_metrics(
            &config,
            &cycle0,
            crate::inference::InferenceMetrics::default().snapshot(),
        );
        assert_eq!(m.standard_start.games, 0);
        assert_eq!(m.curriculum.expect("curriculum subset").games, 2);
    }

    #[test]
    fn invalid_fen_and_failed_game_are_visible() {
        let mut config = cfg();
        config.start_fen = Some("not a FEN".into());
        let deadline = Instant::now() + Duration::from_secs(2);
        let err =
            collect_parallel(&config, &Failing, &CancelToken::new(), deadline, 0).unwrap_err();
        assert!(err.to_string().contains("invalid configured start_fen"));
        config.start_fen = None;
        let err =
            collect_parallel(&config, &Failing, &CancelToken::new(), deadline, 0).unwrap_err();
        assert!(err.to_string().contains("2 self-play games failed"));
    }

    /// D51: curriculum games start from generated endgames at the scheduled
    /// game ids (across cycles), the rest from the standard start, and the
    /// metrics split them.
    #[test]
    fn curriculum_games_start_from_generated_endgames_and_are_split() {
        let mut config = cfg();
        config.games_per_cycle = Some(8);
        config.concurrent_games = Some(4);
        config.cpu_workers = 4;
        config.simulations_per_move = 4;
        config.ply_cap = 16;
        config.endgame_curriculum = Some(crate::curriculum::EndgameCurriculum {
            fraction: 0.5,
            families: vec!["KQvK".into(), "KRvK".into()],
        });
        let ev = recur64_search::FixedEvaluator::uniform(0.0);
        let deadline = Instant::now() + Duration::from_secs(60);
        let (records, _) =
            collect_parallel_diag(&config, &ev, &CancelToken::new(), deadline, 8).unwrap();
        assert_eq!(records.len(), 8);
        let startpos = GameState::startpos().to_fen();
        let c = config.endgame_curriculum.as_ref().unwrap();
        for r in &records {
            if c.is_curriculum_game(r.game_id) {
                assert_eq!(
                    r.start_fen,
                    c.start_position(config.seed, r.game_id).unwrap().to_fen()
                );
            } else {
                assert_eq!(r.start_fen, startpos);
            }
        }
        let m = selfplay_metrics(
            &config,
            &records,
            crate::inference::InferenceMetrics::default().snapshot(),
        );
        assert_eq!(m.standard_start.games, 4);
        let cur = m.curriculum.expect("curriculum subset");
        assert_eq!(cur.games, 4);
        assert_eq!(cur.games, cur.draws + cur.decisive + cur.truncated);
        assert_eq!(cur.decisive, cur.stronger_side_wins + cur.weaker_side_wins);
        // Without a curriculum the standard subset is every game.
        config.endgame_curriculum = None;
        let m = selfplay_metrics(
            &config,
            &records,
            crate::inference::InferenceMetrics::default().snapshot(),
        );
        assert_eq!(m.standard_start.games, 8);
        assert!(m.curriculum.is_none());
    }

    #[test]
    fn game_seed_uses_global_game_id_across_cycles() {
        let base_seed = 17u64;
        let games_per_cycle = 24u64;
        let first_cycle: Vec<_> = (0..games_per_cycle)
            .map(|index| selfplay_game_seed(base_seed, index))
            .collect();
        let second_cycle: Vec<_> = (0..games_per_cycle)
            .map(|index| selfplay_game_seed(base_seed, games_per_cycle + index))
            .collect();
        assert!(first_cycle.iter().all(|seed| !second_cycle.contains(seed)));
        assert_eq!(second_cycle[0], 41);
    }
}
