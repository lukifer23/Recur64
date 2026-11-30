//! Recur64 Phase 0 CLI. Systems probe only: no chess rules, search, or runtime.

use std::path::PathBuf;

use clap::{Parser, Subcommand};

mod bench;
mod bench_core;
mod bench_lifecycle;
mod bench_runtime;
mod bench_train;
#[cfg(feature = "cuda")]
mod cuda_smoke;
mod doctor;
mod draw_report;
mod eval_arena;
mod forward_probe;
mod inspect;
mod model_info;
mod near_mate;
mod perft;
mod phase2;
mod phase3;
mod search_gain;
mod value_diag;

#[derive(Parser)]
#[command(
    name = "recur64",
    version,
    about = "Recur64 Phase 0 probe CLI (systems test only; not a chess engine)"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Read-only environment report (DETECTED vs TESTED).
    Doctor,
    /// Exact parameter counts and executed-block accounting for a config.
    ModelInfo {
        #[arg(long)]
        config: PathBuf,
    },
    /// Bounded benchmark matrix; writes raw data to --output.
    Bench(bench::BenchArgs),
    /// Count legal move tree nodes from a FEN (validates move generation).
    Perft(perft::PerftArgs),
    /// Print termination/rules/legal-candidate facts for a FEN.
    ValidatePosition(inspect::ValidateArgs),
    /// Encode a FEN as Observation V1 and list canonical legal actions.
    Encode(inspect::EncodeArgs),
    /// Phase 1 CPU baselines: movegen/apply/encode/perft throughput.
    BenchCore(bench_core::BenchCoreArgs),
    /// Generate self-play games with PUCT and write replay shards.
    Selfplay(phase2::SelfplayArgs),
    /// Verify a replay directory (checksums, legality, targets, provenance).
    ReplayAudit(phase2::ReplayAuditArgs),
    /// Train the Micro model from replay into a candidate checkpoint.
    Train(phase2::TrainArgs),
    /// Run a candidate-vs-reference systems arena.
    Arena(phase2::ArenaArgs),
    /// Bounded collect -> audit -> train -> evaluate -> report cycle.
    Run(phase2::RunArgs),
    /// Print a run's metadata and report.
    Report(phase2::ReportArgs),
    /// Stage A: CUDA warmup + batching/active-game sweep.
    BenchRuntime(bench_runtime::BenchRuntimeArgs),
    /// Learner throughput for physical-batch layouts at one effective batch.
    BenchTrain(bench_train::BenchTrainArgs),
    /// GPU inference-owner lifecycle probe (create/evaluate/shutdown/reload).
    BenchLifecycle(bench_lifecycle::BenchLifecycleArgs),
    /// Prior vs visit-target divergence of a replay (search policy improvement).
    SearchGain(search_gain::SearchGainArgs),
    /// Batched searched arena between two checkpoints (evaluation-contract probe).
    EvalArena(eval_arena::EvalArenaArgs),
    /// Classify self-play draws per cycle (failed conversion vs balanced).
    DrawReport(draw_report::DrawReportArgs),
    /// Raw network outputs (parity) and forward latency vs batch size.
    ForwardProbe(forward_probe::ForwardProbeArgs),
    /// Training-only value-head diagnostic: train through phases, evaluate
    /// held-out WDL CE and value by material along the way.
    ValueDiag(value_diag::ValueDiagArgs),
    /// Generate the frozen evaluation opening suite.
    GenOpenings(phase3::GenOpeningsArgs),
    /// Evaluate a checkpoint's raw policy (no search) vs random legal play.
    EvalPolicy(phase3::EvalPolicyArgs),
    /// Bounded multi-cycle F10 pilot (collect/train/evaluate).
    Pilot(phase3::PilotArgs),
    /// Freeze a seeded initial full training checkpoint without self-play.
    FreezeReference(phase3::FreezeReferenceArgs),
    /// Generate and exactly verify a near-mate K+Q/K+R vs K feasibility set.
    NearMate(near_mate::NearMateArgs),
    /// Generate a matched strong-side-to-move random KQ/KR control set.
    NearMateControl(near_mate::NearMateControlArgs),
    /// Run a bounded, labelled model/search baseline on generated positions.
    NearMateBaseline(near_mate::NearMateBaselineArgs),
    /// GPU backend proof: forward/backward/AdamW/checkpoint on the CUDA device.
    #[cfg(feature = "cuda")]
    CudaSmoke(cuda_smoke::CudaSmokeArgs),
}

fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Doctor => doctor::run_doctor(),
        Commands::ModelInfo { config } => model_info::run_model_info(&config),
        Commands::Bench(args) => bench::run_bench(args),
        Commands::Perft(args) => perft::run_perft(args),
        Commands::ValidatePosition(args) => inspect::run_validate(args),
        Commands::Encode(args) => inspect::run_encode(args),
        Commands::BenchCore(args) => bench_core::run_bench_core(args),
        Commands::Selfplay(args) => phase2::run_selfplay(args),
        Commands::ReplayAudit(args) => phase2::run_replay_audit(args),
        Commands::Train(args) => phase2::run_train(args),
        Commands::Arena(args) => phase2::run_arena(args),
        Commands::Run(args) => phase2::run_run(args),
        Commands::Report(args) => phase2::run_report(args),
        Commands::BenchRuntime(args) => bench_runtime::run(args),
        Commands::BenchTrain(args) => bench_train::run(args),
        Commands::BenchLifecycle(args) => bench_lifecycle::run(args),
        Commands::SearchGain(args) => search_gain::run(args),
        Commands::EvalArena(args) => eval_arena::run(args),
        Commands::DrawReport(args) => draw_report::run(args),
        Commands::ForwardProbe(args) => forward_probe::run(args),
        Commands::ValueDiag(args) => value_diag::run(args),
        Commands::GenOpenings(args) => phase3::run_gen_openings(args),
        Commands::EvalPolicy(args) => phase3::run_eval_policy(args),
        Commands::Pilot(args) => phase3::run_pilot_cmd(args),
        Commands::FreezeReference(args) => phase3::run_freeze_reference(args),
        Commands::NearMate(args) => near_mate::run_near_mate(args),
        Commands::NearMateControl(args) => near_mate::run_near_mate_control(args),
        Commands::NearMateBaseline(args) => near_mate::run_near_mate_baseline(args),
        #[cfg(feature = "cuda")]
        Commands::CudaSmoke(args) => cuda_smoke::run_cuda_smoke(args),
    }
}
