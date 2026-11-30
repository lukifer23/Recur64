//! `recur64 near-mate` and `recur64 near-mate-baseline`.
//!
//! The first command is the `nearmate_feasibility_v1` data-quality experiment:
//! generate legal K+Q/K+R vs K positions, verify an exact forced mate, split
//! deterministically, and write machine-readable evidence. It never trains and
//! never changes a scientific default.
//!
//! The second command is a bounded, clearly labelled instrumentation baseline.
//! It loads one checkpoint through the existing loader (no random fallback),
//! starts the existing PUCT from generated positions, and records whether the
//! search delivers the verified mate. It is not a Phase 4 strength run.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use anyhow::Context;
use burn::tensor::backend::AutodiffBackend;
use clap::Args;

use recur64_core::{GameState, Outcome, Termination};
use recur64_model::checkpoint::CheckpointMeta;
use recur64_runtime::near_mate::{
    ControlPosition, ExperimentIdentity, Family, FamilyResult, NearMateConfig, NearMateRun, Split,
    Totals, UniformProbeResult, VerifiedPosition, generate, generate_random_control,
};
use recur64_runtime::{Rng, RunConfig, SelfPlayConfig, SyncEvaluator, model_io, play_game_from};

type CpuTrain = burn::backend::Autodiff<burn::backend::Flex>;

#[derive(Args, Debug)]
pub struct NearMateArgs {
    /// Checked-in experiment config (see `configs/experiments/nearmate-v1.toml`).
    #[arg(long)]
    pub config: PathBuf,
    /// Output directory for config, identity, positions, summary and report.
    #[arg(long)]
    pub output: PathBuf,
    /// Reuse an existing output directory.
    #[arg(long, default_value_t = false)]
    pub force: bool,
    /// Disable the optional uniform-placement prevalence probe.
    #[arg(long, default_value_t = false)]
    pub skip_uniform_probe: bool,
}

#[derive(Args, Debug)]
pub struct NearMateControlArgs {
    /// Output directory for control-positions.jsonl and per-family summaries.
    #[arg(long)]
    pub output: PathBuf,
    /// Positions per family (KQvK and KRvK each).
    #[arg(long, default_value_t = 24)]
    pub per_family: usize,
    /// Odd bound searched and NOT proven for each control position.
    #[arg(long, default_value_t = 7)]
    pub max_mate_plies: u32,
    /// Deterministic control-generation seed.
    #[arg(long, default_value_t = 20261130)]
    pub seed: u64,
    #[arg(long, default_value_t = 200_000)]
    pub max_attempts: u64,
}

#[derive(Args, Debug)]
pub struct NearMateBaselineArgs {
    /// `positions.jsonl` from a `near-mate` run.
    #[arg(long)]
    pub positions: PathBuf,
    /// RunConfig whose model/recurrence/search contract is matched.
    #[arg(long)]
    pub config: PathBuf,
    /// Checkpoint directory. The loader refuses a config/head mismatch.
    #[arg(long)]
    pub checkpoint: PathBuf,
    #[arg(long)]
    pub output: PathBuf,
    /// Human label recorded in the report (e.g. "micro-smoke-step4").
    #[arg(long)]
    pub label: String,
    /// `train`, `held_out` (`held-out`) or `all`.
    #[arg(long, default_value = "train")]
    pub split: String,
    /// Positions per family, selected deterministically by split rank.
    #[arg(long, default_value_t = 8)]
    pub positions_per_family: usize,
    /// Administrative ply cap for one baseline game.
    #[arg(long, default_value_t = 32)]
    pub ply_cap: u32,
    /// Baseline RNG seed (separate from the generator seed).
    #[arg(long, default_value_t = 0)]
    pub seed: u64,
}

#[derive(Debug, Clone, serde::Serialize)]
struct MachineInfo {
    os: &'static str,
    arch: &'static str,
    cpu_model: Option<String>,
    cpu_threads: Option<usize>,
    mem_total_kb: Option<u64>,
    rustc: Option<String>,
    cargo: Option<String>,
    git_revision: Option<String>,
    git_branch: Option<String>,
    git_dirty: Option<bool>,
    recur64_version: &'static str,
}

#[derive(Debug, Clone, Default, serde::Serialize)]
struct ProcessUsage {
    wall_secs: f64,
    user_cpu_secs: Option<f64>,
    system_cpu_secs: Option<f64>,
    cpu_cores_used: Option<f64>,
    peak_rss_kb: Option<u64>,
    current_rss_kb: Option<u64>,
}

#[derive(Debug, Clone, serde::Serialize)]
struct NearMateSummary {
    experiment: ExperimentIdentity,
    config: NearMateConfig,
    families: Vec<FamilyResult>,
    uniform_probe: Vec<UniformProbeResult>,
    totals: Totals,
    process: ProcessUsage,
    machine: MachineInfo,
    generated_at_unix: u64,
    command: Vec<String>,
    artifacts: BTreeMap<String, String>,
}

#[derive(Debug, Clone, serde::Serialize)]
struct BaselineGame {
    family: String,
    fen: String,
    mate_ply_bound: u32,
    termination: String,
    outcome: String,
    plies: u32,
    delivered: bool,
    delivered_within_verified_bound: bool,
    elapsed_secs: f64,
}

#[derive(Debug, Clone, serde::Serialize)]
struct BaselineFamily {
    family: String,
    positions: usize,
    checkmates: usize,
    delivered: usize,
    delivered_within_verified_bound: usize,
    draws: usize,
    truncated: usize,
    other: usize,
    mean_plies: f64,
    elapsed_secs: f64,
    games: Vec<BaselineGame>,
}

#[derive(Debug, Clone, serde::Serialize)]
struct BaselineReport {
    label: String,
    disclaimer: String,
    checkpoint: String,
    model_id: String,
    checkpoint_step: u64,
    head_version: u32,
    checkpoint_backend: String,
    config: String,
    recurrence: usize,
    simulations_per_move: u32,
    c_puct: f32,
    temperature: f32,
    argmax_after_ply: Option<u32>,
    root_dirichlet_epsilon: f32,
    search_solver: bool,
    ply_cap: u32,
    seed: u64,
    split: String,
    selection: String,
    positions_total: usize,
    families: Vec<BaselineFamily>,
    elapsed_secs: f64,
    machine: MachineInfo,
    command: Vec<String>,
}

pub fn run_near_mate(args: NearMateArgs) -> anyhow::Result<()> {
    let mut config = NearMateConfig::from_toml_str(
        &std::fs::read_to_string(&args.config)
            .with_context(|| format!("read config {}", args.config.display()))?,
    )
    .with_context(|| format!("parse config {}", args.config.display()))?;
    if args.skip_uniform_probe {
        config.uniform_probe_attempts_per_family = 0;
    }
    // Validate before creating anything: a bad config must not leave a
    // half-written run directory.
    config.validate()?;

    prepare_output(&args.output, args.force)?;
    let process_start = Instant::now();
    let cpu_before = read_proc_cpu_secs();
    let run = generate(&config)?;
    let cpu_after = read_proc_cpu_secs();
    let process = process_usage(process_start, cpu_before, cpu_after);

    let machine = machine_info();
    let summary = NearMateSummary {
        experiment: run.identity.clone(),
        config: run.config.clone(),
        families: run.families.clone(),
        uniform_probe: run.uniform_probe.clone(),
        totals: run.totals.clone(),
        process: process.clone(),
        machine: machine.clone(),
        generated_at_unix: SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0),
        command: std::env::args().collect(),
        artifacts: artifacts(&args.output),
    };

    write_config(&args.output, &run.config)?;
    write_json(&args.output.join("identity.json"), &run.identity)?;
    write_positions(&args.output.join("positions.jsonl"), &run.positions)?;
    write_json(&args.output.join("summary.json"), &summary)?;
    std::fs::write(args.output.join("report.md"), render_report(&summary, &run))?;

    println!(
        "near-mate: {} positions (train {}, held-out {}), {} attempts, {:.1}s",
        summary.totals.accepted,
        summary.totals.train,
        summary.totals.heldout,
        summary.totals.attempts,
        summary.totals.elapsed_secs
    );
    for family in &summary.families {
        println!(
            "  {:<5} attempts={:<7} legal={:<6} accepted={:<3} rate={:.4} depth={:?} split={}/{} stop={:?}",
            family.family,
            family.attempts,
            family.legal,
            family.accepted,
            family.acceptance_rate,
            family.mate_depth_histogram,
            family.train,
            family.heldout,
            family.stopped_by
        );
    }
    for probe in &summary.uniform_probe {
        println!(
            "  uniform {}: attempts={} legal={} verified={} prevalence={:.6}",
            probe.family, probe.attempts, probe.legal, probe.verified, probe.prevalence
        );
    }
    println!("wrote {}", args.output.display());
    Ok(())
}

pub fn run_near_mate_control(args: NearMateControlArgs) -> anyhow::Result<()> {
    anyhow::ensure!(args.per_family > 0, "per_family must be > 0");
    std::fs::create_dir_all(&args.output)?;
    let mut all = Vec::<ControlPosition>::new();
    let mut summaries = Vec::new();
    for family in [Family::KQvK, Family::KRvK] {
        let set = generate_random_control(
            family,
            args.per_family,
            args.max_mate_plies,
            args.seed,
            args.max_attempts,
        )?;
        println!(
            "control {}: accepted={} attempts={} illegal={} near_mate={} duplicate={}",
            set.family,
            set.accepted,
            set.attempts,
            set.rejected_illegal,
            set.rejected_near_mate,
            set.rejected_duplicate
        );
        all.extend(set.positions.iter().cloned());
        let summary = serde_json::json!({
            "family": set.family,
            "requested": set.requested,
            "attempts": set.attempts,
            "accepted": set.accepted,
            "rejected_illegal": set.rejected_illegal,
            "rejected_near_mate": set.rejected_near_mate,
            "rejected_duplicate": set.rejected_duplicate,
            "max_mate_plies": set.max_mate_plies,
            "seed": set.seed,
        });
        summaries.push(summary);
    }
    let positions_path = args.output.join("control-positions.jsonl");
    let file = File::create(&positions_path)?;
    let mut writer = BufWriter::new(file);
    for p in &all {
        serde_json::to_writer(&mut writer, p)?;
        writer.write_all(b"\n")?;
    }
    writer.flush()?;
    let summary = serde_json::json!({
        "experiment": "nearmate_random_control_v1",
        "seed": args.seed,
        "per_family": args.per_family,
        "max_mate_plies": args.max_mate_plies,
        "positions": all.len(),
        "families": summaries,
    });
    write_json(&args.output.join("summary.json"), &summary)?;
    println!(
        "wrote {} ({} positions) and {}",
        positions_path.display(),
        all.len(),
        args.output.join("summary.json").display()
    );
    Ok(())
}

pub fn run_near_mate_baseline(args: NearMateBaselineArgs) -> anyhow::Result<()> {
    anyhow::ensure!(
        args.positions_per_family > 0,
        "positions_per_family must be > 0"
    );
    let positions = read_positions(&args.positions)?;
    anyhow::ensure!(
        !positions.is_empty(),
        "no positions in {}",
        args.positions.display()
    );
    let cfg = RunConfig::from_toml_str(
        &std::fs::read_to_string(&args.config)
            .with_context(|| format!("read config {}", args.config.display()))?,
    )
    .with_context(|| format!("parse config {}", args.config.display()))?;
    cfg.ensure_supported()?;
    let split = parse_baseline_split(&args.split)?;
    let start = Instant::now();
    let report = match cfg.device.as_str() {
        "cpu" => baseline_impl::<CpuTrain>(&cfg, &args, &positions, split)?,
        "cuda" => {
            #[cfg(feature = "cuda")]
            {
                baseline_impl::<burn::backend::Autodiff<burn::backend::Cuda>>(
                    &cfg, &args, &positions, split,
                )?
            }
            #[cfg(not(feature = "cuda"))]
            {
                anyhow::bail!(
                    "baseline config requests CUDA but this binary was built without --features cuda; refusing to fall back to CPU"
                )
            }
        }
        other => anyhow::bail!("unknown device {other:?}"),
    };
    let mut report = report;
    report.elapsed_secs = start.elapsed().as_secs_f64();
    write_json(&args.output, &report)?;
    println!(
        "baseline {}: {} positions, {} delivered, {:.1}s -> {}",
        report.label,
        report.positions_total,
        report.families.iter().map(|f| f.delivered).sum::<usize>(),
        report.elapsed_secs,
        args.output.display()
    );
    Ok(())
}

fn parse_baseline_split(s: &str) -> anyhow::Result<Option<Split>> {
    match s {
        "train" => Ok(Some(Split::Train)),
        "held_out" | "held-out" => Ok(Some(Split::HeldOut)),
        "all" => Ok(None),
        other => anyhow::bail!("split must be train, held_out or all, got {other:?}"),
    }
}

fn baseline_impl<B: AutodiffBackend>(
    cfg: &RunConfig,
    args: &NearMateBaselineArgs,
    positions: &[VerifiedPosition],
    split: Option<Split>,
) -> anyhow::Result<BaselineReport> {
    use burn::tensor::backend::BackendTypes;

    let meta: CheckpointMeta = serde_json::from_slice(
        &std::fs::read(args.checkpoint.join("meta.json")).with_context(|| {
            format!(
                "checkpoint {} has no readable meta.json",
                args.checkpoint.display()
            )
        })?,
    )?;
    let device: <B::InnerBackend as BackendTypes>::Device = Default::default();
    let model = model_io::load::<B::InnerBackend>(&args.checkpoint, &cfg.model, &device)
        .with_context(|| {
            format!(
                "failed to load checkpoint {} with config {}. No fallback weights are used.",
                args.checkpoint.display(),
                args.config.display()
            )
        })?;
    let evaluator = SyncEvaluator::new(model, cfg.recurrence, device);
    let search = SelfPlayConfig {
        simulations_per_move: cfg.simulations_per_move,
        c_puct: cfg.c_puct,
        temperature: 0.0,
        ply_cap: args.ply_cap,
        recurrence: cfg.recurrence,
        argmax_after_ply: Some(0),
        root_dirichlet_alpha: cfg.root_dirichlet_alpha,
        root_dirichlet_epsilon: 0.0,
        search_leaves_in_flight: 1,
        search_solver: false,
    };

    let selected = select_baseline_positions(positions, args.positions_per_family, split);
    let mut families: BTreeMap<String, Vec<VerifiedPosition>> = BTreeMap::new();
    for p in selected {
        families.entry(p.family.clone()).or_default().push(p);
    }
    let mut family_reports = Vec::new();
    let mut total = 0usize;
    for (family, games) in families {
        let mut out = Vec::with_capacity(games.len());
        let family_start = Instant::now();
        for (i, p) in games.iter().enumerate() {
            let state = GameState::from_fen(&p.fen)
                .with_context(|| format!("invalid generated FEN {}", p.fen))?;
            let strong = state.side_to_move();
            let mut rng = Rng::new(args.seed ^ p.split_rank ^ i as u64);
            let game_start = Instant::now();
            let game = play_game_from(&evaluator, &search, &mut rng, state)
                .with_context(|| format!("baseline game failed for {}", p.fen))?;
            let delivered = matches!(game.termination, Termination::Checkmate)
                && game.outcome == Some(Outcome::Win(strong));
            out.push(BaselineGame {
                family: p.family.clone(),
                fen: p.fen.clone(),
                mate_ply_bound: p.mate_ply_bound,
                termination: game.termination.label().to_string(),
                outcome: match game.outcome {
                    Some(Outcome::Win(c)) => format!("win_{c:?}").to_lowercase(),
                    Some(Outcome::Draw) => "draw".to_string(),
                    None => "no_result".to_string(),
                },
                plies: game.plies.len() as u32,
                delivered,
                delivered_within_verified_bound: delivered
                    && (game.plies.len() as u32) <= p.mate_ply_bound,
                elapsed_secs: game_start.elapsed().as_secs_f64(),
            });
        }
        let checkmates = out.iter().filter(|g| g.termination == "checkmate").count();
        let delivered = out.iter().filter(|g| g.delivered).count();
        let within = out
            .iter()
            .filter(|g| g.delivered_within_verified_bound)
            .count();
        let draws = out
            .iter()
            .filter(|g| {
                matches!(
                    g.termination.as_str(),
                    "stalemate"
                        | "insufficient_material"
                        | "threefold_repetition"
                        | "fifty_move_rule"
                )
            })
            .count();
        let truncated = out.iter().filter(|g| g.termination == "truncated").count();
        let other = out.len() - checkmates - draws - truncated;
        let mean_plies = if out.is_empty() {
            0.0
        } else {
            out.iter().map(|g| g.plies as f64).sum::<f64>() / out.len() as f64
        };
        total += out.len();
        family_reports.push(BaselineFamily {
            family,
            positions: out.len(),
            checkmates,
            delivered,
            delivered_within_verified_bound: within,
            draws,
            truncated,
            other,
            mean_plies,
            elapsed_secs: family_start.elapsed().as_secs_f64(),
            games: out,
        });
    }

    Ok(BaselineReport {
        label: args.label.clone(),
        disclaimer: "Micro/small-checkpoint instrumentation baseline, not F10/Phase 4 strength evidence and not comparable to the D51 64-sim conversion probes.".to_string(),
        checkpoint: args.checkpoint.display().to_string(),
        model_id: meta.model_id,
        checkpoint_step: meta.step,
        head_version: meta.head_version,
        checkpoint_backend: meta.backend,
        config: args.config.display().to_string(),
        recurrence: cfg.recurrence,
        simulations_per_move: cfg.simulations_per_move,
        c_puct: cfg.c_puct,
        temperature: search.temperature,
        argmax_after_ply: search.argmax_after_ply,
        root_dirichlet_epsilon: search.root_dirichlet_epsilon,
        search_solver: search.search_solver,
        ply_cap: args.ply_cap,
        seed: args.seed,
        split: args.split.clone(),
        selection: format!(
            "up to {} {} positions per family, round-robin over mate depth then deterministic split_rank",
            args.positions_per_family, args.split
        ),
        positions_total: total,
        families: family_reports,
        elapsed_secs: 0.0,
        machine: machine_info(),
        command: std::env::args().collect(),
    })
}

fn select_baseline_positions(
    positions: &[VerifiedPosition],
    per_family: usize,
    split: Option<Split>,
) -> Vec<VerifiedPosition> {
    // Round-robin over mate depths so the baseline is not dominated by the
    // shallowest positions. Within each depth, split rank is the deterministic
    // order. `split = None` means all positions.
    let mut by_family: BTreeMap<&str, BTreeMap<u32, Vec<&VerifiedPosition>>> = BTreeMap::new();
    for p in positions
        .iter()
        .filter(|p| split.is_none_or(|s| p.split == s))
    {
        by_family
            .entry(p.family.as_str())
            .or_default()
            .entry(p.mate_ply_bound)
            .or_default()
            .push(p);
    }
    let mut out = Vec::new();
    for depths in by_family.values_mut() {
        for list in depths.values_mut() {
            list.sort_by_key(|p| (p.split_rank, p.canonical_key.clone()));
        }
        let mut selected = 0usize;
        let mut indices: BTreeMap<u32, usize> = depths.keys().map(|d| (*d, 0)).collect();
        while selected < per_family {
            let mut progressed = false;
            for (depth, list) in depths.iter() {
                if selected >= per_family {
                    break;
                }
                let index = indices.get_mut(depth).expect("depth key exists");
                if *index < list.len() {
                    out.push(list[*index].clone());
                    *index += 1;
                    selected += 1;
                    progressed = true;
                }
            }
            if !progressed {
                break;
            }
        }
    }
    out
}

fn read_positions(path: &Path) -> anyhow::Result<Vec<VerifiedPosition>> {
    let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let reader = BufReader::new(file);
    let mut out = Vec::new();
    for (line_no, line) in reader.lines().enumerate() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let p: VerifiedPosition = serde_json::from_str(&line).with_context(|| {
            format!(
                "{}:{}: invalid position record",
                path.display(),
                line_no + 1
            )
        })?;
        out.push(p);
    }
    Ok(out)
}

fn write_positions(path: &Path, positions: &[VerifiedPosition]) -> anyhow::Result<()> {
    let file = File::create(path).with_context(|| format!("create {}", path.display()))?;
    let mut writer = BufWriter::new(file);
    for p in positions {
        serde_json::to_writer(&mut writer, p)?;
        writer.write_all(b"\n")?;
    }
    writer.flush()?;
    Ok(())
}

fn write_config(dir: &Path, config: &NearMateConfig) -> anyhow::Result<()> {
    let text = toml::to_string_pretty(config).context("serialize resolved near-mate config")?;
    std::fs::write(dir.join("config.toml"), text)?;
    Ok(())
}

fn write_json<T: serde::Serialize>(path: &Path, value: &T) -> anyhow::Result<()> {
    let bytes = serde_json::to_vec_pretty(value)?;
    std::fs::write(path, bytes).with_context(|| format!("write {}", path.display()))?;
    Ok(())
}

fn prepare_output(dir: &Path, force: bool) -> anyhow::Result<()> {
    if dir.exists() {
        anyhow::ensure!(
            force,
            "output directory {} already exists; pass --force to reuse it",
            dir.display()
        );
    }
    std::fs::create_dir_all(dir)?;
    Ok(())
}

fn artifacts(dir: &Path) -> BTreeMap<String, String> {
    [
        "config.toml",
        "identity.json",
        "positions.jsonl",
        "summary.json",
        "report.md",
    ]
    .into_iter()
    .map(|name| (name.to_string(), dir.join(name).display().to_string()))
    .collect()
}

fn render_report(summary: &NearMateSummary, run: &NearMateRun) -> String {
    let mut s = String::new();
    writeln!(
        s,
        "# Near-mate curriculum feasibility — {}",
        summary.experiment.experiment
    )
    .ok();
    writeln!(s).ok();
    writeln!(
        s,
        "Data-quality experiment only. No training, no strength claim, no tablebase or engine labels."
    )
    .ok();
    writeln!(s).ok();
    writeln!(s, "## Identity").ok();
    writeln!(s, "- generator: `{}`", summary.experiment.generator).ok();
    writeln!(s, "- verifier: `{}`", summary.experiment.verifier).ok();
    writeln!(s, "- split: `{}`", summary.experiment.split).ok();
    writeln!(s, "- seed: `{}`", summary.experiment.seed).ok();
    writeln!(
        s,
        "- max mate bound: {} plies",
        summary.experiment.max_mate_plies
    )
    .ok();
    writeln!(s, "- families: {}", summary.experiment.families.join(", ")).ok();
    writeln!(
        s,
        "- rules/action/observation: {}/{}/{}",
        summary.experiment.rules_profile_version,
        summary.experiment.action_version,
        summary.experiment.observation_version
    )
    .ok();
    writeln!(s).ok();
    writeln!(s, "## Per-family result").ok();
    writeln!(s, "| family | attempts | legal | accepted | acceptance | verified/legal | train | held-out | stopped by | depth histogram (plies:count) | nodes | seconds |").ok();
    writeln!(
        s,
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|"
    )
    .ok();
    for f in &summary.families {
        writeln!(
            s,
            "| {} | {} | {} | {} | {:.4} | {:.4} | {} | {} | {:?} | {} | {} | {:.2} |",
            f.family,
            f.attempts,
            f.legal,
            f.accepted,
            f.acceptance_rate,
            f.verified_among_legal,
            f.train,
            f.heldout,
            f.stopped_by,
            depth(&f.mate_depth_histogram),
            f.verification_nodes,
            f.elapsed_secs
        )
        .ok();
    }
    writeln!(s).ok();
    writeln!(s, "## Totals").ok();
    writeln!(
        s,
        "- positions: {} (train {}, held-out {})",
        summary.totals.accepted, summary.totals.train, summary.totals.heldout
    )
    .ok();
    writeln!(s, "- attempts: {}", summary.totals.attempts).ok();
    writeln!(
        s,
        "- verification nodes: {}",
        summary.totals.verification_nodes
    )
    .ok();
    writeln!(
        s,
        "- family generation wall time: {:.2}s",
        summary.totals.elapsed_secs
    )
    .ok();
    writeln!(
        s,
        "- uniform-probe wall time: {:.2}s",
        summary.totals.probe_secs
    )
    .ok();
    writeln!(
        s,
        "- depth histogram: {}",
        depth(&summary.totals.mate_depth_histogram)
    )
    .ok();
    writeln!(s).ok();
    if !summary.uniform_probe.is_empty() {
        writeln!(s, "## Uniform-placement prevalence probe (secondary)").ok();
        writeln!(s, "| family | requested | attempts | legal | verified | prevalence | prevalence/legal | depth | stopped by | seconds |").ok();
        writeln!(s, "|---|---:|---:|---:|---:|---:|---:|---|---:|---:|").ok();
        for p in &summary.uniform_probe {
            writeln!(
                s,
                "| {} | {} | {} | {} | {} | {:.6} | {:.6} | {} | {:?} | {:.2} |",
                p.family,
                p.requested,
                p.attempts,
                p.legal,
                p.verified,
                p.prevalence,
                p.prevalence_among_legal,
                depth(&p.mate_depth_histogram),
                p.stopped_by,
                p.elapsed_secs
            )
            .ok();
        }
        writeln!(s).ok();
    }
    writeln!(s, "## Process / machine").ok();
    writeln!(s, "- wall: {:.2}s", summary.process.wall_secs).ok();
    writeln!(
        s,
        "- CPU: user={:?}s system={:?}s cores={:?}",
        summary.process.user_cpu_secs,
        summary.process.system_cpu_secs,
        summary.process.cpu_cores_used
    )
    .ok();
    writeln!(
        s,
        "- peak RSS: {:?} kB, current RSS: {:?} kB",
        summary.process.peak_rss_kb, summary.process.current_rss_kb
    )
    .ok();
    writeln!(
        s,
        "- host: {} {}; CPU {:?}; threads {:?}; RAM {:?} kB",
        summary.machine.os,
        summary.machine.arch,
        summary.machine.cpu_model,
        summary.machine.cpu_threads,
        summary.machine.mem_total_kb
    )
    .ok();
    writeln!(
        s,
        "- toolchain: rustc {:?}, cargo {:?}",
        summary.machine.rustc, summary.machine.cargo
    )
    .ok();
    writeln!(
        s,
        "- git: {:?} branch {:?} dirty {:?}",
        summary.machine.git_revision, summary.machine.git_branch, summary.machine.git_dirty
    )
    .ok();
    writeln!(s).ok();
    writeln!(s, "## Method notes").ok();
    writeln!(
        s,
        "- The proposal is edge-biased (`{}`), so the acceptance rate is a property of the proposal, not a uniform prevalence estimate.",
        summary.experiment.generator
    )
    .ok();
    writeln!(
        s,
        "- Every accepted position was checked by exact adversarial minimax (`{}`) up to {} plies; stalemate and every draw fail.",
        summary.experiment.verifier, summary.experiment.max_mate_plies
    )
    .ok();
    writeln!(
        s,
        "- Canonical keys are the minimum over the 8 board symmetries after mapping the strong side to White; split ranks are SHA-256 based, so symmetry equivalents cannot cross the split."
    )
    .ok();
    writeln!(
        s,
        "- The held-out set is `round(n * heldout_fraction)` = the lowest split ranks; train is the remainder."
    )
    .ok();
    writeln!(s).ok();
    writeln!(s, "## Positions").ok();
    writeln!(
        s,
        "`positions.jsonl` contains every accepted position with family, FEN, side to move, mate bound, canonical key, split rank, split and verification nodes. Total points: {}.",
        run.positions.len()
    )
    .ok();
    s
}

fn depth(histogram: &BTreeMap<u32, u64>) -> String {
    if histogram.is_empty() {
        return "none".to_string();
    }
    histogram
        .iter()
        .map(|(k, v)| format!("{k}:{v}"))
        .collect::<Vec<_>>()
        .join(", ")
}

fn process_usage(
    start: Instant,
    cpu_before: Option<(f64, f64)>,
    cpu_after: Option<(f64, f64)>,
) -> ProcessUsage {
    let wall = start.elapsed().as_secs_f64();
    let (user, system) = match (cpu_before, cpu_after) {
        (Some((u0, s0)), Some((u1, s1))) => (Some((u1 - u0).max(0.0)), Some((s1 - s0).max(0.0))),
        _ => (None, None),
    };
    let cores = match (user, system) {
        (Some(u), Some(s)) if wall > 0.0 => Some((u + s) / wall),
        _ => None,
    };
    let (peak_rss_kb, current_rss_kb) = read_proc_rss().unwrap_or((None, None));
    ProcessUsage {
        wall_secs: wall,
        user_cpu_secs: user,
        system_cpu_secs: system,
        cpu_cores_used: cores,
        peak_rss_kb,
        current_rss_kb,
    }
}

#[cfg(target_os = "linux")]
fn read_proc_cpu_secs() -> Option<(f64, f64)> {
    let stat = std::fs::read_to_string("/proc/self/stat").ok()?;
    let close = stat.rfind(')')?;
    let fields: Vec<&str> = stat[close + 1..].split_whitespace().collect();
    // After ")" the first field is state (field 3); utime is field 14 and
    // stime field 15, i.e. indices 11 and 12 here.
    let utime: u64 = fields.get(11)?.parse().ok()?;
    let stime: u64 = fields.get(12)?.parse().ok()?;
    let ticks = clock_ticks();
    Some((utime as f64 / ticks, stime as f64 / ticks))
}

#[cfg(not(target_os = "linux"))]
fn read_proc_cpu_secs() -> Option<(f64, f64)> {
    None
}

#[cfg(target_os = "linux")]
fn clock_ticks() -> f64 {
    static TICKS: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *TICKS.get_or_init(|| {
        Command::new("getconf")
            .arg("CLK_TCK")
            .output()
            .ok()
            .and_then(|o| String::from_utf8(o.stdout).ok())
            .and_then(|s| s.trim().parse::<f64>().ok())
            .filter(|v| *v > 0.0)
            .unwrap_or(100.0)
    })
}

#[cfg(target_os = "linux")]
fn read_proc_rss() -> Option<(Option<u64>, Option<u64>)> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let mut peak = None;
    let mut current = None;
    for line in status.lines() {
        if let Some(v) = line.strip_prefix("VmHWM:") {
            peak = v.split_whitespace().next()?.parse().ok();
        } else if let Some(v) = line.strip_prefix("VmRSS:") {
            current = v.split_whitespace().next()?.parse().ok();
        }
    }
    Some((peak, current))
}

#[cfg(not(target_os = "linux"))]
fn read_proc_rss() -> Option<(Option<u64>, Option<u64>)> {
    None
}

fn machine_info() -> MachineInfo {
    MachineInfo {
        os: std::env::consts::OS,
        arch: std::env::consts::ARCH,
        cpu_model: read_cpu_model(),
        cpu_threads: std::thread::available_parallelism().ok().map(|n| n.get()),
        mem_total_kb: read_mem_total_kb(),
        rustc: command_version("rustc"),
        cargo: command_version("cargo"),
        git_revision: git(&["rev-parse", "HEAD"]),
        git_branch: git(&["rev-parse", "--abbrev-ref", "HEAD"]),
        git_dirty: git(&[
            "status",
            "--porcelain",
            "--",
            "crates",
            "Cargo.toml",
            "Cargo.lock",
        ])
        .map(|s| !s.is_empty()),
        recur64_version: recur64_runtime::VERSION,
    }
}

fn command_version(program: &str) -> Option<String> {
    let out = Command::new(program).arg("--version").output().ok()?;
    if !out.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

fn git(args: &[&str]) -> Option<String> {
    let out = Command::new("git").args(args).output().ok()?;
    if !out.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

#[cfg(target_os = "linux")]
fn read_cpu_model() -> Option<String> {
    let text = std::fs::read_to_string("/proc/cpuinfo").ok()?;
    text.lines()
        .find(|line| line.starts_with("model name"))
        .and_then(|line| line.split_once(':'))
        .map(|(_, v)| v.trim().to_string())
}

#[cfg(not(target_os = "linux"))]
fn read_cpu_model() -> Option<String> {
    None
}

#[cfg(target_os = "linux")]
fn read_mem_total_kb() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    text.lines()
        .find(|line| line.starts_with("MemTotal:"))
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|v| v.parse().ok())
}

#[cfg(not(target_os = "linux"))]
fn read_mem_total_kb() -> Option<u64> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn position(family: &str, split: Split, rank: u64, bound: u32) -> VerifiedPosition {
        VerifiedPosition {
            family: family.to_string(),
            fen: "8/8/8/4k3/8/8/3Q4/4K3 w - - 0 1".to_string(),
            side_to_move: "white".to_string(),
            strong_side: "white".to_string(),
            mate_ply_bound: bound,
            mate_in_moves: bound.div_ceil(2),
            canonical_key: format!("key-{rank}"),
            split_rank: rank,
            split,
            attempt_index: 0,
            verification_nodes: 1,
        }
    }

    #[test]
    fn baseline_selection_uses_train_only_and_limits_each_family() {
        let positions = vec![
            position("KQvK", Split::Train, 1, 1),
            position("KQvK", Split::Train, 2, 1),
            position("KQvK", Split::HeldOut, 3, 1),
            position("KRvK", Split::Train, 4, 1),
        ];
        let selected = select_baseline_positions(&positions, 1, Some(Split::Train));
        assert_eq!(selected.len(), 2);
        assert!(selected.iter().all(|p| p.split == Split::Train));
        assert_eq!(selected.iter().filter(|p| p.family == "KQvK").count(), 1);
        assert_eq!(selected.iter().filter(|p| p.family == "KRvK").count(), 1);
    }

    #[test]
    fn baseline_selection_round_robins_over_mate_depth() {
        let positions = vec![
            position("KQvK", Split::Train, 1, 1),
            position("KQvK", Split::Train, 2, 3),
            position("KQvK", Split::Train, 3, 5),
            position("KQvK", Split::Train, 4, 7),
        ];
        let selected = select_baseline_positions(&positions, 3, Some(Split::Train));
        assert_eq!(selected.len(), 3);
        let depths: Vec<u32> = selected.iter().map(|p| p.mate_ply_bound).collect();
        assert_eq!(depths, vec![1, 3, 5]);
    }

    #[test]
    fn baseline_selection_can_use_the_held_out_split() {
        let positions = vec![
            position("KQvK", Split::Train, 1, 1),
            position("KQvK", Split::HeldOut, 2, 1),
            position("KQvK", Split::HeldOut, 3, 3),
            position("KRvK", Split::HeldOut, 4, 1),
        ];
        let selected = select_baseline_positions(&positions, 8, Some(Split::HeldOut));
        assert_eq!(selected.len(), 3);
        assert!(selected.iter().all(|p| p.split == Split::HeldOut));
    }

    #[test]
    fn baseline_refuses_missing_checkpoint_without_fallback() {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "recur64-nearmate-cli-test-{}-{stamp}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let positions = dir.join("positions.jsonl");
        std::fs::write(
            &positions,
            serde_json::to_string(&position("KQvK", Split::Train, 1, 1)).unwrap() + "\n",
        )
        .unwrap();
        let config = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../configs/smoke.toml");
        let args = NearMateBaselineArgs {
            positions,
            config,
            checkpoint: dir.join("missing-checkpoint"),
            output: dir.join("baseline.json"),
            label: "test".to_string(),
            split: "train".to_string(),
            positions_per_family: 1,
            ply_cap: 8,
            seed: 0,
        };
        let err = run_near_mate_baseline(args).unwrap_err().to_string();
        assert!(
            err.contains("meta.json") || err.contains("checkpoint"),
            "unexpected error: {err}"
        );
        assert!(!dir.join("baseline.json").exists());
        std::fs::remove_dir_all(&dir).ok();
    }
}
