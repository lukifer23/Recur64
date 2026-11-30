//! Near-mate curriculum feasibility experiment (`nearmate_feasibility_v1`).
//!
//! This is a **data-quality** experiment, not a training run and not a change
//! to D51. It generates legal K+Q vs K and K+R vs K positions in which the
//! side to move can force checkmate within a small, exactly verified number of
//! plies, then splits them deterministically into train and held-out sets.
//!
//! The generator is deliberately a *proposal* over near-mate placements
//! (`edge_biased_v1`), so acceptance rates are properties of that proposal,
//! not estimates of how common near-mate positions are in chess. A separate
//! uniform probe can estimate the latter without touching the accepted set.
//!
//! Verification is an exact adversarial minimax over the existing
//! `recur64-core` chess contracts (`exhaustive_minimax_v1`):
//!
//! - attacker nodes need **one** move that forces mate;
//! - defender nodes need **every** legal move to lead to mate;
//! - checkmate of the defender is success;
//! - stalemate, insufficient material and every other draw is failure.
//!
//! No tablebase, engine label, material reward, adjudication or external data
//! is used. The mate bound is in **plies**, at most [`MAX_SUPPORTED_MATE_PLIES`].
//! Starts have halfmove clock 0 and the bound is below 100 plies, so the
//! 50-move rule cannot bind inside the verified horizon; the search has no
//! history, so threefold repetition cannot bind either. The K+Q/K+R material
//! means the only insufficient-material terminal that can appear is K vs K
//! after the defender captures the piece.

use std::collections::{BTreeMap, HashSet};
use std::time::{Duration, Instant};

use anyhow::{Context, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use recur64_core::{
    Board, Color, GameState, Piece, Square, is_insufficient_material,
    schema::{ACTION_VERSION_V1, OBSERVATION_VERSION_V1, RULES_PROFILE_VERSION_V1},
};
use recur64_search::Rng;

/// Experiment identity recorded in every artifact.
pub const NEAR_MATE_EXPERIMENT: &str = "nearmate_feasibility_v1";
/// Proposal generator identity.
pub const NEAR_MATE_GENERATOR: &str = "edge_biased_v1";
/// Verifier identity.
pub const NEAR_MATE_VERIFIER: &str = "exhaustive_minimax_v1";
/// Split identity.
pub const NEAR_MATE_SPLIT: &str = "sha256_d4_color_v1";
/// The verifier only searches odd plies. Larger bounds make the exact search
/// expensive on a laptop; this experiment is intentionally small.
pub const MAX_SUPPORTED_MATE_PLIES: u32 = 9;
/// Salt separating the two families' RNG streams.
const KQK_SEED_SALT: u64 = 0x4B51_764B_0000_0001;
const KRK_SEED_SALT: u64 = 0x4B52_764B_0000_0002;
/// Salt separating the uniform-prevalence probe from the main generation.
const UNIFORM_PROBE_SALT: u64 = 0x554E_4946_4F52_4D00;
/// Salt separating the matched strong-side-to-move random control.
const CONTROL_SEED_SALT: u64 = 0x434F_4E54_524F_4C00;

/// One material family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Family {
    KQvK,
    KRvK,
}

impl Family {
    pub fn parse(s: &str) -> anyhow::Result<Self> {
        match s {
            "KQvK" => Ok(Family::KQvK),
            "KRvK" => Ok(Family::KRvK),
            other => anyhow::bail!(
                "family {other:?}: expected \"KQvK\" or \"KRvK\" (this experiment is intentionally narrow)"
            ),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Family::KQvK => "KQvK",
            Family::KRvK => "KRvK",
        }
    }

    pub fn piece(self) -> Piece {
        match self {
            Family::KQvK => Piece::Queen,
            Family::KRvK => Piece::Rook,
        }
    }

    fn seed_salt(self) -> u64 {
        match self {
            Family::KQvK => KQK_SEED_SALT,
            Family::KRvK => KRK_SEED_SALT,
        }
    }
}

/// Experiment configuration (the checked-in `configs/experiments/nearmate-v1.toml`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NearMateConfig {
    /// Must equal [`NEAR_MATE_EXPERIMENT`].
    pub experiment: String,
    pub seed: u64,
    /// `KQvK` and/or `KRvK`.
    pub families: Vec<String>,
    /// Stop a family once this many positions are verified.
    pub target_per_family: usize,
    /// Odd ply bound, 1..=[`MAX_SUPPORTED_MATE_PLIES`].
    pub max_mate_plies: u32,
    /// Finite attempt budget per family (including illegal placements).
    pub max_attempts_per_family: u64,
    /// Finite wall-clock budget per family. A run stopped by this limit is
    /// reported as such and is not exactly reproducible across machines.
    pub max_seconds_per_family: u64,
    /// Share of accepted positions assigned to held-out, in (0, 1).
    pub heldout_fraction: f64,
    /// Optional secondary prevalence probe over uniform placements. Zero
    /// disables it. It never contributes to the accepted set.
    #[serde(default)]
    pub uniform_probe_attempts_per_family: u64,
}

impl NearMateConfig {
    pub fn from_toml_str(s: &str) -> anyhow::Result<Self> {
        Ok(toml::from_str(s)?)
    }

    /// Validate the config and return the parsed families in order.
    pub fn validate(&self) -> anyhow::Result<Vec<Family>> {
        ensure!(
            self.experiment == NEAR_MATE_EXPERIMENT,
            "experiment must be {NEAR_MATE_EXPERIMENT:?}, got {:?}",
            self.experiment
        );
        ensure!(self.target_per_family > 0, "target_per_family must be > 0");
        ensure!(
            self.max_mate_plies >= 1
                && self.max_mate_plies <= MAX_SUPPORTED_MATE_PLIES
                && self.max_mate_plies % 2 == 1,
            "max_mate_plies must be an odd value in 1..={MAX_SUPPORTED_MATE_PLIES}, got {}",
            self.max_mate_plies
        );
        ensure!(
            self.heldout_fraction > 0.0 && self.heldout_fraction < 1.0,
            "heldout_fraction must be in (0, 1), got {}",
            self.heldout_fraction
        );
        ensure!(!self.families.is_empty(), "families must not be empty");
        let mut parsed = Vec::with_capacity(self.families.len());
        for name in &self.families {
            let family = Family::parse(name)?;
            ensure!(
                !parsed.contains(&family),
                "families contains duplicate {name:?}"
            );
            parsed.push(family);
        }
        Ok(parsed)
    }
}

/// The identity block written next to a run.
#[derive(Debug, Clone, Serialize)]
pub struct ExperimentIdentity {
    pub experiment: &'static str,
    pub generator: &'static str,
    pub verifier: &'static str,
    pub split: &'static str,
    pub observation_version: u32,
    pub action_version: u32,
    pub rules_profile_version: u32,
    pub mate_bound_unit: &'static str,
    pub no_tablebase_or_engine_labels: bool,
    pub seed: u64,
    pub families: Vec<String>,
    pub target_per_family: usize,
    pub max_mate_plies: u32,
    pub max_attempts_per_family: u64,
    pub max_seconds_per_family: u64,
    pub heldout_fraction: f64,
}

impl ExperimentIdentity {
    pub fn from_config(config: &NearMateConfig, families: &[Family]) -> Self {
        Self {
            experiment: NEAR_MATE_EXPERIMENT,
            generator: NEAR_MATE_GENERATOR,
            verifier: NEAR_MATE_VERIFIER,
            split: NEAR_MATE_SPLIT,
            observation_version: OBSERVATION_VERSION_V1,
            action_version: ACTION_VERSION_V1,
            rules_profile_version: RULES_PROFILE_VERSION_V1,
            mate_bound_unit: "plies (attacker to move at ply 1)",
            no_tablebase_or_engine_labels: true,
            seed: config.seed,
            families: families.iter().map(|f| f.as_str().to_string()).collect(),
            target_per_family: config.target_per_family,
            max_mate_plies: config.max_mate_plies,
            max_attempts_per_family: config.max_attempts_per_family,
            max_seconds_per_family: config.max_seconds_per_family,
            heldout_fraction: config.heldout_fraction,
        }
    }
}

/// Why a family stopped generating.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StopReason {
    TargetReached,
    AttemptLimit,
    TimeLimit,
}

/// Deterministic split assignment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Split {
    Train,
    HeldOut,
}

/// A verified position and the evidence needed to re-check it.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerifiedPosition {
    pub family: String,
    pub fen: String,
    /// The side to move, which is always the strong side here.
    pub side_to_move: String,
    pub strong_side: String,
    pub mate_ply_bound: u32,
    pub mate_in_moves: u32,
    /// Minimum over the 8 board symmetries after mapping the strong side to
    /// White. Equal keys are duplicates or obvious symmetry equivalents.
    pub canonical_key: String,
    /// SHA-256 rank used for the deterministic split.
    pub split_rank: u64,
    pub split: Split,
    pub attempt_index: u64,
    pub verification_nodes: u64,
}

/// Per-family generation statistics.
#[derive(Debug, Clone, Serialize)]
pub struct FamilyResult {
    pub family: String,
    pub attempts: u64,
    /// Placements that passed structural legality (family material, kings,
    /// side to move, non-terminal). Duplicates and non-mates are counted
    /// separately.
    pub legal: u64,
    pub accepted: usize,
    pub rejected_illegal: u64,
    pub rejected_duplicate: u64,
    pub rejected_not_forced_mate: u64,
    pub acceptance_rate: f64,
    pub verified_among_legal: f64,
    pub mate_depth_histogram: BTreeMap<u32, u64>,
    pub train: usize,
    pub heldout: usize,
    pub verification_nodes: u64,
    pub elapsed_secs: f64,
    pub stopped_by: StopReason,
}

/// Why the secondary probe stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProbeStop {
    AttemptsCompleted,
    TimeLimit,
}

/// Secondary uniform-placement prevalence probe.
#[derive(Debug, Clone, Serialize)]
pub struct UniformProbeResult {
    pub family: String,
    pub requested: u64,
    pub attempts: u64,
    pub legal: u64,
    pub verified: u64,
    /// `verified / attempts` over uniform placements.
    pub prevalence: f64,
    /// `verified / legal` over uniform legal placements.
    pub prevalence_among_legal: f64,
    pub mate_depth_histogram: BTreeMap<u32, u64>,
    pub stopped_by: ProbeStop,
    pub elapsed_secs: f64,
}

/// One position in the matched random control set: legal, non-terminal,
/// strong side to move, and explicitly **not** a forced mate within the
/// probed bound.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ControlPosition {
    pub family: String,
    pub fen: String,
    pub side_to_move: String,
    pub strong_side: String,
    pub canonical_key: String,
    /// The bound that was searched and NOT proven.
    pub probed_mate_plies: u32,
    pub forced_mate_within_probe: bool,
}

/// Deterministic generation summary for one family's random control.
#[derive(Debug, Clone, Serialize)]
pub struct ControlSet {
    pub family: String,
    pub requested: usize,
    pub attempts: u64,
    pub accepted: usize,
    pub rejected_illegal: u64,
    pub rejected_near_mate: u64,
    pub rejected_duplicate: u64,
    pub max_mate_plies: u32,
    pub seed: u64,
    pub positions: Vec<ControlPosition>,
}

/// Combined totals across all families.
#[derive(Debug, Clone, Serialize)]
pub struct Totals {
    pub attempts: u64,
    pub legal: u64,
    pub accepted: usize,
    pub train: usize,
    pub heldout: usize,
    pub verification_nodes: u64,
    /// Family generation wall time (excludes the optional uniform probe).
    pub elapsed_secs: f64,
    /// Uniform-probe wall time (0 when disabled).
    pub probe_secs: f64,
    pub mate_depth_histogram: BTreeMap<u32, u64>,
}

/// The complete in-memory result of a generation run.
#[derive(Debug, Clone)]
pub struct NearMateRun {
    pub identity: ExperimentIdentity,
    pub config: NearMateConfig,
    pub families: Vec<FamilyResult>,
    pub uniform_probe: Vec<UniformProbeResult>,
    pub totals: Totals,
    pub positions: Vec<VerifiedPosition>,
}

/// Run the configured generation. The optional prevalence probe runs after
/// each family and never changes the accepted set.
pub fn generate(config: &NearMateConfig) -> anyhow::Result<NearMateRun> {
    let families = config.validate()?;
    let identity = ExperimentIdentity::from_config(config, &families);
    let mut results = Vec::with_capacity(families.len());
    let mut positions = Vec::new();
    let mut probe = Vec::new();
    for family in &families {
        let (result, mut family_positions) = generate_family(config, *family)?;
        positions.append(&mut family_positions);
        if config.uniform_probe_attempts_per_family > 0 {
            probe.push(uniform_probe(config, *family)?);
        }
        results.push(result);
    }
    let totals = totals(&results, &positions, &probe);
    Ok(NearMateRun {
        identity,
        config: config.clone(),
        families: results,
        uniform_probe: probe,
        totals,
        positions,
    })
}

/// Generate one family. Exposed for focused tests.
pub fn generate_family(
    config: &NearMateConfig,
    family: Family,
) -> anyhow::Result<(FamilyResult, Vec<VerifiedPosition>)> {
    config.validate()?;
    let start = Instant::now();
    let mut rng = Rng::new(config.seed ^ family.seed_salt());
    let limit = Duration::from_secs(config.max_seconds_per_family);
    let mut seen: HashSet<String> = HashSet::new();
    let mut accepted = Vec::new();
    let mut attempts = 0u64;
    let mut legal = 0u64;
    let mut rejected_illegal = 0u64;
    let mut rejected_duplicate = 0u64;
    let mut rejected_not_forced_mate = 0u64;
    let mut verification_nodes = 0u64;

    let stopped_by = loop {
        if accepted.len() >= config.target_per_family {
            break StopReason::TargetReached;
        }
        if attempts >= config.max_attempts_per_family {
            break StopReason::AttemptLimit;
        }
        if start.elapsed() >= limit {
            break StopReason::TimeLimit;
        }
        attempts += 1;
        let Some(state) = propose_position(family, &mut rng) else {
            rejected_illegal += 1;
            continue;
        };
        if validate_position(family, &state).is_err() {
            rejected_illegal += 1;
            continue;
        }
        legal += 1;
        let key = canonical_key(family, state.board())?;
        if seen.contains(&key) {
            rejected_duplicate += 1;
            continue;
        }
        let attacker = state.side_to_move();
        let Some((bound, nodes)) =
            minimal_forced_mate(state.board(), attacker, config.max_mate_plies)
        else {
            rejected_not_forced_mate += 1;
            continue;
        };
        seen.insert(key.clone());
        verification_nodes += nodes;
        accepted.push(pending_position(
            family, &state, key, bound, nodes, attempts,
        ));
    };

    let positions = assign_split(config.seed, family, accepted, config.heldout_fraction);
    let mate_depth_histogram = histogram(&positions);
    let train = positions.iter().filter(|p| p.split == Split::Train).count();
    let heldout = positions.len() - train;
    let result = FamilyResult {
        family: family.as_str().to_string(),
        attempts,
        legal,
        accepted: positions.len(),
        rejected_illegal,
        rejected_duplicate,
        rejected_not_forced_mate,
        acceptance_rate: ratio(positions.len() as u64, attempts),
        verified_among_legal: ratio(positions.len() as u64, legal),
        mate_depth_histogram,
        train,
        heldout,
        verification_nodes,
        elapsed_secs: start.elapsed().as_secs_f64(),
        stopped_by,
    };
    Ok((result, positions))
}

/// Uniform-placement prevalence probe. Counts every verified position; it
/// does not deduplicate or split, and it does not affect the accepted set.
pub fn uniform_probe(
    config: &NearMateConfig,
    family: Family,
) -> anyhow::Result<UniformProbeResult> {
    config.validate()?;
    let start = Instant::now();
    let limit = Duration::from_secs(config.max_seconds_per_family);
    let mut rng = Rng::new(config.seed ^ family.seed_salt() ^ UNIFORM_PROBE_SALT);
    let mut attempts = 0u64;
    let mut legal = 0u64;
    let mut verified = 0u64;
    let mut histogram = BTreeMap::new();
    let mut stopped_by = ProbeStop::AttemptsCompleted;
    for _ in 0..config.uniform_probe_attempts_per_family {
        if start.elapsed() >= limit {
            stopped_by = ProbeStop::TimeLimit;
            break;
        }
        attempts += 1;
        let Some(state) = propose_uniform(family, &mut rng) else {
            continue;
        };
        if validate_position(family, &state).is_err() {
            continue;
        }
        legal += 1;
        let attacker = state.side_to_move();
        if let Some((bound, _nodes)) =
            minimal_forced_mate(state.board(), attacker, config.max_mate_plies)
        {
            verified += 1;
            *histogram.entry(bound).or_insert(0u64) += 1;
        }
    }
    Ok(UniformProbeResult {
        family: family.as_str().to_string(),
        requested: config.uniform_probe_attempts_per_family,
        attempts,
        legal,
        verified,
        prevalence: ratio(verified, attempts),
        prevalence_among_legal: ratio(verified, legal),
        mate_depth_histogram: histogram,
        stopped_by,
        elapsed_secs: start.elapsed().as_secs_f64(),
    })
}

/// Generate a matched random control: legal KQ/KR positions with the strong
/// side to move that are **not** forced mates within `max_mate_plies`.
///
/// This is the control for the near-mate pilot. It holds material and side to
/// move fixed and removes the near-mate property, so the pilot can separate
/// "near-mate data" from "decisive material + first move".
pub fn generate_random_control(
    family: Family,
    count: usize,
    max_mate_plies: u32,
    seed: u64,
    max_attempts: u64,
) -> anyhow::Result<ControlSet> {
    anyhow::ensure!(count > 0, "control count must be > 0");
    anyhow::ensure!(
        (1..=MAX_SUPPORTED_MATE_PLIES).contains(&max_mate_plies) && max_mate_plies % 2 == 1,
        "control max_mate_plies must be odd in 1..={MAX_SUPPORTED_MATE_PLIES}"
    );
    let mut rng = Rng::new(seed ^ family.seed_salt() ^ CONTROL_SEED_SALT);
    let mut seen = HashSet::new();
    let mut positions = Vec::with_capacity(count);
    let mut attempts = 0u64;
    let mut rejected_illegal = 0u64;
    let mut rejected_near_mate = 0u64;
    let mut rejected_duplicate = 0u64;
    while positions.len() < count && attempts < max_attempts {
        attempts += 1;
        let Some(state) = propose_uniform(family, &mut rng) else {
            rejected_illegal += 1;
            continue;
        };
        if validate_position(family, &state).is_err() {
            rejected_illegal += 1;
            continue;
        }
        let key = canonical_key(family, state.board())?;
        if seen.contains(&key) {
            rejected_duplicate += 1;
            continue;
        }
        if minimal_forced_mate(state.board(), state.side_to_move(), max_mate_plies).is_some() {
            rejected_near_mate += 1;
            continue;
        }
        seen.insert(key.clone());
        let strong = state.side_to_move();
        positions.push(ControlPosition {
            family: family.as_str().to_string(),
            fen: state.to_fen(),
            side_to_move: color_name(strong).to_string(),
            strong_side: color_name(strong).to_string(),
            canonical_key: key,
            probed_mate_plies: max_mate_plies,
            forced_mate_within_probe: false,
        });
    }
    anyhow::ensure!(
        positions.len() == count,
        "control {}: only {} of {} positions after {} attempts \
         (illegal {}, near-mate {}, duplicate {})",
        family.as_str(),
        positions.len(),
        count,
        attempts,
        rejected_illegal,
        rejected_near_mate,
        rejected_duplicate
    );
    Ok(ControlSet {
        family: family.as_str().to_string(),
        requested: count,
        attempts,
        accepted: positions.len(),
        rejected_illegal,
        rejected_near_mate,
        rejected_duplicate,
        max_mate_plies,
        seed,
        positions,
    })
}

fn pending_position(
    family: Family,
    state: &GameState,
    canonical_key: String,
    bound: u32,
    nodes: u64,
    attempt_index: u64,
) -> VerifiedPosition {
    let strong = state.side_to_move();
    VerifiedPosition {
        family: family.as_str().to_string(),
        fen: state.to_fen(),
        side_to_move: color_name(strong).to_string(),
        strong_side: color_name(strong).to_string(),
        mate_ply_bound: bound,
        mate_in_moves: bound.div_ceil(2),
        canonical_key,
        split_rank: 0,
        split: Split::Train,
        attempt_index,
        verification_nodes: nodes,
    }
}

/// Assign the deterministic split by SHA-256 rank. The lowest-ranked
/// `round(n * heldout_fraction)` positions are held out. Because the rank is a
/// function of the canonical key, a symmetry equivalent cannot land in the
/// other split.
fn assign_split(
    seed: u64,
    family: Family,
    mut positions: Vec<VerifiedPosition>,
    heldout_fraction: f64,
) -> Vec<VerifiedPosition> {
    for p in &mut positions {
        p.split_rank = split_rank(seed, family, &p.canonical_key);
    }
    positions
        .sort_by(|a, b| (a.split_rank, &a.canonical_key).cmp(&(b.split_rank, &b.canonical_key)));
    let n = positions.len();
    let heldout = ((n as f64 * heldout_fraction).round() as usize).min(n);
    for (i, p) in positions.iter_mut().enumerate() {
        p.split = if i < heldout {
            Split::HeldOut
        } else {
            Split::Train
        };
    }
    positions.sort_by(|a, b| {
        (a.split, a.mate_ply_bound, &a.canonical_key).cmp(&(
            b.split,
            b.mate_ply_bound,
            &b.canonical_key,
        ))
    });
    positions
}

/// Deterministic split rank for one canonical key.
pub fn split_rank(seed: u64, family: Family, canonical_key: &str) -> u64 {
    let mut h = Sha256::new();
    h.update(NEAR_MATE_EXPERIMENT.as_bytes());
    h.update(b"|");
    h.update(family.as_str().as_bytes());
    h.update(b"|");
    h.update(seed.to_le_bytes());
    h.update(b"|");
    h.update(canonical_key.as_bytes());
    let digest = h.finalize();
    u64::from_be_bytes(digest[..8].try_into().expect("sha256 is 32 bytes"))
}

fn totals(
    results: &[FamilyResult],
    positions: &[VerifiedPosition],
    probe: &[UniformProbeResult],
) -> Totals {
    Totals {
        attempts: results.iter().map(|r| r.attempts).sum(),
        legal: results.iter().map(|r| r.legal).sum(),
        accepted: positions.len(),
        train: positions.iter().filter(|p| p.split == Split::Train).count(),
        heldout: positions
            .iter()
            .filter(|p| p.split == Split::HeldOut)
            .count(),
        verification_nodes: results.iter().map(|r| r.verification_nodes).sum(),
        elapsed_secs: results.iter().map(|r| r.elapsed_secs).sum(),
        probe_secs: probe.iter().map(|p| p.elapsed_secs).sum(),
        mate_depth_histogram: histogram(positions),
    }
}

fn histogram(positions: &[VerifiedPosition]) -> BTreeMap<u32, u64> {
    let mut out = BTreeMap::new();
    for p in positions {
        *out.entry(p.mate_ply_bound).or_insert(0u64) += 1;
    }
    out
}

fn ratio(num: u64, den: u64) -> f64 {
    if den == 0 {
        0.0
    } else {
        num as f64 / den as f64
    }
}

fn color_name(color: Color) -> &'static str {
    match color {
        Color::White => "white",
        Color::Black => "black",
    }
}

// ---------------------------------------------------------------------------
// Legality
// ---------------------------------------------------------------------------

/// Check that `state` is a legal, non-terminal position of exactly `family`
/// material with the strong side to move.
pub fn validate_position(family: Family, state: &GameState) -> anyhow::Result<()> {
    let board = state.board();
    ensure!(
        state.termination().is_none(),
        "terminal position ({:?})",
        state.termination()
    );
    let strong = strong_color(board, family)?;
    ensure!(
        state.side_to_move() == strong,
        "side to move ({:?}) is not the strong side ({strong:?})",
        state.side_to_move()
    );
    ensure!(board.checkers().is_empty(), "side to move is in check");
    ensure!(
        board.colored_pieces(Color::White, Piece::King).len() == 1
            && board.colored_pieces(Color::Black, Piece::King).len() == 1,
        "expected exactly one king per side"
    );
    ensure!(
        board.pieces(Piece::Pawn).is_empty()
            && board.pieces(Piece::Knight).is_empty()
            && board.pieces(Piece::Bishop).is_empty(),
        "unexpected pawn, knight or bishop"
    );
    let strong_king = only_square(board, strong, Piece::King)?;
    let weak_king = only_square(board, !strong, Piece::King)?;
    ensure!(chebyshev(strong_king, weak_king) > 1, "kings are adjacent");
    let piece_sq = only_square(board, strong, family.piece())?;
    ensure!(
        !piece_attacks(board, family.piece(), piece_sq, weak_king),
        "side not to move is in check"
    );
    Ok(())
}

fn strong_color(board: &Board, family: Family) -> anyhow::Result<Color> {
    let mut found: Option<(Color, Piece)> = None;
    for color in [Color::White, Color::Black] {
        for piece in [Piece::Queen, Piece::Rook] {
            for _ in board.colored_pieces(color, piece) {
                ensure!(
                    found.is_none(),
                    "expected exactly one major piece, found more"
                );
                found = Some((color, piece));
            }
        }
    }
    let (color, piece) = found.context("expected one queen or rook")?;
    ensure!(
        piece == family.piece(),
        "family {} requires a {}, found {piece:?}",
        family.as_str(),
        match family.piece() {
            Piece::Queen => "queen",
            Piece::Rook => "rook",
            _ => "major piece",
        }
    );
    Ok(color)
}

fn only_square(board: &Board, color: Color, piece: Piece) -> anyhow::Result<Square> {
    let squares: Vec<Square> = board.colored_pieces(color, piece).into_iter().collect();
    ensure!(
        squares.len() == 1,
        "expected exactly one {piece:?} for {color:?}, found {}",
        squares.len()
    );
    Ok(squares[0])
}

fn chebyshev(a: Square, b: Square) -> u32 {
    let (ar, af) = (a as usize / 8, a as usize % 8);
    let (br, bf) = (b as usize / 8, b as usize % 8);
    ar.abs_diff(br).max(af.abs_diff(bf)) as u32
}

/// True when `piece` on `from` attacks `target`, with blockers between them.
/// Only queen and rook are used by this experiment.
fn piece_attacks(board: &Board, piece: Piece, from: Square, target: Square) -> bool {
    let (fr, ff) = (from as usize / 8, from as usize % 8);
    let (tr, tf) = (target as usize / 8, target as usize % 8);
    let dr = tr.cmp(&fr) as i32;
    let df = tf.cmp(&ff) as i32;
    let rank = fr == tr;
    let file = ff == tf;
    let diagonal = fr.abs_diff(tr) == ff.abs_diff(tf);
    let attacks = match piece {
        Piece::Rook => rank || file,
        Piece::Queen => rank || file || diagonal,
        _ => false,
    };
    if !attacks || from == target {
        return false;
    }
    ray_clear(fr, ff, tr, tf, dr, df, |sq| board.piece_on(sq).is_some())
}

fn ray_clear(
    fr: usize,
    ff: usize,
    tr: usize,
    tf: usize,
    dr: i32,
    df: i32,
    occupied: impl Fn(Square) -> bool,
) -> bool {
    let mut r = fr as i32 + dr;
    let mut f = ff as i32 + df;
    while (r as usize, f as usize) != (tr, tf) {
        if !(0..=7).contains(&r) || !(0..=7).contains(&f) {
            return false;
        }
        if occupied(Square::index(r as usize * 8 + f as usize)) {
            return false;
        }
        r += dr;
        f += df;
    }
    true
}

// ---------------------------------------------------------------------------
// Exact forced-mate verification
// ---------------------------------------------------------------------------

/// True when `attacker` can force checkmate in at most `plies` plies, with
/// the defender choosing adversarially. Returns `(result, visited_nodes)`.
///
/// `attacker` should be the side to move at the root. The search is exact and
/// has no pruning that can change the answer.
pub fn forced_mate_within(board: &Board, attacker: Color, plies: u32) -> (bool, u64) {
    let mut nodes = 0u64;
    let mut history = vec![board.clone()];
    let result = forced(board, attacker, plies, &mut history, &mut nodes);
    (result, nodes)
}

/// The minimal odd ply bound at or below `max_plies`, plus total visited
/// nodes across the iterative-deepening passes. `None` means no forced mate
/// within the bound.
pub fn minimal_forced_mate(board: &Board, attacker: Color, max_plies: u32) -> Option<(u32, u64)> {
    let mut total = 0u64;
    let mut depth = 1u32;
    while depth <= max_plies {
        let (ok, nodes) = forced_mate_within(board, attacker, depth);
        total += nodes;
        if ok {
            return Some((depth, total));
        }
        depth += 2;
    }
    None
}

fn forced(
    board: &Board,
    attacker: Color,
    plies: u32,
    history: &mut Vec<Board>,
    nodes: &mut u64,
) -> bool {
    *nodes += 1;
    let mut moves = Vec::with_capacity(32);
    board.generate_moves(|piece_moves| {
        moves.extend(piece_moves);
        false
    });
    if moves.is_empty() {
        // Checkmate of the side to move is a win for the attacker; stalemate
        // and every other no-move terminal are draws (failure).
        return !board.checkers().is_empty() && board.side_to_move() != attacker;
    }
    // Rules Profile V1 auto-claims threefold on the current position. The
    // start has halfmove clock 0 and this experiment's bound is far below 100
    // plies, so the 50-move rule cannot bind; repetition can, so it is tracked.
    let repeats = history
        .iter()
        .filter(|past| board.same_position(past))
        .count();
    if repeats >= 3 {
        return false;
    }
    if plies == 0 {
        return false;
    }
    if is_insufficient_material(board) {
        // K vs K after the defender wins the piece: a draw, not a mate.
        return false;
    }
    if board.side_to_move() == attacker {
        for mv in moves {
            let mut child = board.clone();
            child
                .try_play(mv)
                .expect("move generated by cozy-chess must be legal");
            history.push(child.clone());
            let result = forced(&child, attacker, plies - 1, history, nodes);
            history.pop();
            if result {
                return true;
            }
        }
        false
    } else {
        for mv in moves {
            let mut child = board.clone();
            child
                .try_play(mv)
                .expect("move generated by cozy-chess must be legal");
            history.push(child.clone());
            let result = forced(&child, attacker, plies - 1, history, nodes);
            history.pop();
            if !result {
                return false;
            }
        }
        true
    }
}

// ---------------------------------------------------------------------------
// Canonicalization
// ---------------------------------------------------------------------------

/// Canonical key: map the strong side to White, then take the lexicographically
/// smallest placement over the 8 dihedral board symmetries. This makes exact
/// duplicates and obvious board-symmetry/colour equivalents collide.
pub fn canonical_key(family: Family, board: &Board) -> anyhow::Result<String> {
    let strong = strong_color(board, family)?;
    let weak = !strong;
    let mut best: Option<String> = None;
    for transform in 0..8 {
        let mut cells = ['.'; 64];
        for sq in 0..64usize {
            let Some(piece) = board.piece_on(Square::index(sq)) else {
                continue;
            };
            let Some(color) = board.color_on(Square::index(sq)) else {
                continue;
            };
            let mapped_color = if color == strong {
                Color::White
            } else {
                weak_color(weak)
            };
            let (r, f) = (sq / 8, sq % 8);
            let (tr, tf) = transform_square(transform, r, f);
            cells[tr * 8 + tf] = piece_char(mapped_color, piece);
        }
        let key = placement_string(&cells);
        if best.as_ref().is_none_or(|b| key < *b) {
            best = Some(key);
        }
    }
    Ok(best.expect("eight transforms"))
}

fn weak_color(_weak: Color) -> Color {
    // After mapping the strong side to White, the other side is always Black.
    Color::Black
}

/// Parse a FEN and canonicalize it (test/audit helper).
pub fn canonical_key_for_fen(family: &str, fen: &str) -> anyhow::Result<String> {
    let family = Family::parse(family)?;
    let board: Board = fen
        .parse()
        .map_err(|e| anyhow::anyhow!("invalid FEN {fen:?}: {e}"))?;
    canonical_key(family, &board)
}

fn transform_square(index: usize, r: usize, f: usize) -> (usize, usize) {
    match index {
        0 => (r, f),         // identity
        1 => (f, 7 - r),     // rotate 90
        2 => (7 - r, 7 - f), // rotate 180
        3 => (7 - f, r),     // rotate 270
        4 => (r, 7 - f),     // reflect files
        5 => (7 - r, f),     // reflect ranks
        6 => (f, r),         // reflect main diagonal
        7 => (7 - f, 7 - r), // reflect anti-diagonal
        _ => unreachable!("only 8 dihedral transforms"),
    }
}

fn placement_string(cells: &[char; 64]) -> String {
    let mut out = String::with_capacity(71);
    for rank in (0..8).rev() {
        for file in 0..8 {
            out.push(cells[rank * 8 + file]);
        }
        if rank > 0 {
            out.push('/');
        }
    }
    out
}

fn piece_char(color: Color, piece: Piece) -> char {
    let c = match piece {
        Piece::King => 'k',
        Piece::Queen => 'q',
        Piece::Rook => 'r',
        Piece::Bishop => 'b',
        Piece::Knight => 'n',
        Piece::Pawn => 'p',
    };
    if color == Color::White {
        c.to_ascii_uppercase()
    } else {
        c
    }
}

// ---------------------------------------------------------------------------
// Deterministic proposals
// ---------------------------------------------------------------------------

/// Edge-biased proposal: weak king on the edge/corner with probability 3/4,
/// strong king 2-3 squares away, and the major piece 1-4 squares from the weak
/// king but not giving check. This is a proposal, not a uniform sample.
fn propose_position(family: Family, rng: &mut Rng) -> Option<GameState> {
    let strong = if rng.next_u64() & 1 == 0 {
        Color::White
    } else {
        Color::Black
    };
    let weak = !strong;
    let weak_king = choose_weak_king(rng);
    let strong_king = choose_strong_king(rng, weak_king)?;
    let mut grid: [Option<(Color, Piece)>; 64] = [None; 64];
    grid[weak_king] = Some((weak, Piece::King));
    grid[strong_king] = Some((strong, Piece::King));
    let piece_sq = choose_piece(rng, family, weak_king, &grid)?;
    grid[piece_sq] = Some((strong, family.piece()));
    build_state(&grid, strong)
}

/// Uniform placement proposal for the secondary prevalence probe.
fn propose_uniform(family: Family, rng: &mut Rng) -> Option<GameState> {
    let strong = if rng.next_u64() & 1 == 0 {
        Color::White
    } else {
        Color::Black
    };
    let weak = !strong;
    let weak_king = below(rng, 64);
    let strong_king = below(rng, 64);
    let piece_sq = below(rng, 64);
    if weak_king == strong_king || weak_king == piece_sq || strong_king == piece_sq {
        return None;
    }
    let mut grid: [Option<(Color, Piece)>; 64] = [None; 64];
    grid[weak_king] = Some((weak, Piece::King));
    grid[strong_king] = Some((strong, Piece::King));
    grid[piece_sq] = Some((strong, family.piece()));
    build_state(&grid, strong)
}

fn build_state(grid: &[Option<(Color, Piece)>; 64], strong: Color) -> Option<GameState> {
    let fen = placement_fen(grid, strong);
    GameState::from_fen(&fen).ok()
}

fn choose_weak_king(rng: &mut Rng) -> usize {
    let edge: Vec<usize> = (0..64)
        .filter(|sq| {
            let (r, f) = (sq / 8, sq % 8);
            r == 0 || r == 7 || f == 0 || f == 7
        })
        .collect();
    if !rng.next_u64().is_multiple_of(4) {
        edge[below(rng, edge.len())]
    } else {
        below(rng, 64)
    }
}

fn choose_strong_king(rng: &mut Rng, weak_king: usize) -> Option<usize> {
    let candidates: Vec<usize> = (0..64)
        .filter(|&sq| {
            if sq == weak_king {
                return false;
            }
            let d = chebyshev(Square::index(sq), Square::index(weak_king));
            (2..=3).contains(&d)
        })
        .collect();
    if candidates.is_empty() {
        let fallback: Vec<usize> = (0..64)
            .filter(|&sq| {
                sq != weak_king && chebyshev(Square::index(sq), Square::index(weak_king)) > 1
            })
            .collect();
        return fallback.get(below(rng, fallback.len())).copied();
    }
    candidates.get(below(rng, candidates.len())).copied()
}

fn choose_piece(
    rng: &mut Rng,
    family: Family,
    weak_king: usize,
    grid: &[Option<(Color, Piece)>; 64],
) -> Option<usize> {
    let candidates: Vec<usize> = (0..64)
        .filter(|&sq| {
            if grid[sq].is_some() {
                return false;
            }
            let d = chebyshev(Square::index(sq), Square::index(weak_king));
            if !(1..=4).contains(&d) {
                return false;
            }
            // The side not to move must not be in check.
            !attacks_grid(family.piece(), sq, weak_king, grid)
        })
        .collect();
    if candidates.is_empty() {
        return None;
    }
    candidates.get(below(rng, candidates.len())).copied()
}

fn attacks_grid(
    piece: Piece,
    from: usize,
    target: usize,
    grid: &[Option<(Color, Piece)>; 64],
) -> bool {
    let (fr, ff) = (from / 8, from % 8);
    let (tr, tf) = (target / 8, target % 8);
    let dr = tr.cmp(&fr) as i32;
    let df = tf.cmp(&ff) as i32;
    let rank = fr == tr;
    let file = ff == tf;
    let diagonal = fr.abs_diff(tr) == ff.abs_diff(tf);
    let attacks = match piece {
        Piece::Rook => rank || file,
        Piece::Queen => rank || file || diagonal,
        _ => false,
    };
    if !attacks || from == target {
        return false;
    }
    ray_clear(fr, ff, tr, tf, dr, df, |sq| grid[sq as usize].is_some())
}

fn placement_fen(grid: &[Option<(Color, Piece)>; 64], side: Color) -> String {
    let mut out = String::new();
    for rank in (0..8).rev() {
        let mut empty = 0;
        for file in 0..8 {
            match grid[rank * 8 + file] {
                Some((color, piece)) => {
                    if empty > 0 {
                        out.push_str(&empty.to_string());
                        empty = 0;
                    }
                    out.push(piece_char(color, piece));
                }
                None => empty += 1,
            }
        }
        if empty > 0 {
            out.push_str(&empty.to_string());
        }
        if rank > 0 {
            out.push('/');
        }
    }
    out.push(' ');
    out.push(match side {
        Color::White => 'w',
        Color::Black => 'b',
    });
    out.push_str(" - - 0 1");
    out
}

fn below(rng: &mut Rng, n: usize) -> usize {
    debug_assert!(n > 0);
    (rng.next_u64() % n as u64) as usize
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    const MATE_IN_ONE: &str = "k7/2K5/1Q6/8/8/8/8/8 w - - 0 1";
    const ESCAPE: &str = "k7/8/2K5/8/8/8/8/3Q4 w - - 0 1";
    const CHECKMATE: &str = "k7/1QK5/8/8/8/8/8/8 b - - 0 1";
    const STALEMATE: &str = "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1";
    const KR_MATE_IN_ONE: &str = "k7/2K5/1R6/8/8/8/8/8 w - - 0 1";
    const KR_ESCAPE: &str = "k7/8/1R6/8/8/8/8/K7 w - - 0 1";

    fn config(target: usize, attempts: u64, seconds: u64, plies: u32) -> NearMateConfig {
        NearMateConfig {
            experiment: NEAR_MATE_EXPERIMENT.to_string(),
            seed: 20261129,
            families: vec!["KQvK".to_string()],
            target_per_family: target,
            max_mate_plies: plies,
            max_attempts_per_family: attempts,
            max_seconds_per_family: seconds,
            heldout_fraction: 0.25,
            uniform_probe_attempts_per_family: 0,
        }
    }

    #[test]
    fn checkmate_and_stalemate_are_distinguished() {
        let mate = GameState::from_fen(CHECKMATE).unwrap();
        assert_eq!(
            mate.termination(),
            Some(recur64_core::Termination::Checkmate)
        );
        let stale = GameState::from_fen(STALEMATE).unwrap();
        assert_eq!(
            stale.termination(),
            Some(recur64_core::Termination::Stalemate)
        );
        assert!(validate_position(Family::KQvK, &mate).is_err());
        assert!(validate_position(Family::KQvK, &stale).is_err());
    }

    #[test]
    fn known_forced_mate_and_legal_escape() {
        let mate: Board = MATE_IN_ONE.parse().unwrap();
        assert!(
            forced_mate_within(&mate, Color::White, 1).0,
            "Qb7# should be a mate in one"
        );
        assert_eq!(
            minimal_forced_mate(&mate, Color::White, 1).map(|x| x.0),
            Some(1)
        );
        let escape: Board = ESCAPE.parse().unwrap();
        assert!(
            !forced_mate_within(&escape, Color::White, 1).0,
            "this position has a legal escape"
        );
        assert_eq!(minimal_forced_mate(&escape, Color::White, 1), None);
        let kr: Board = KR_MATE_IN_ONE.parse().unwrap();
        assert!(
            forced_mate_within(&kr, Color::White, 1).0,
            "Rb7# should be a mate in one"
        );
        let kr_escape: Board = KR_ESCAPE.parse().unwrap();
        assert!(!forced_mate_within(&kr_escape, Color::White, 1).0);
    }

    #[test]
    fn random_control_is_legal_strong_to_move_and_not_near_mate() {
        for family in [Family::KQvK, Family::KRvK] {
            let set = generate_random_control(family, 4, 7, 20261130, 100_000).unwrap();
            assert_eq!(set.accepted, 4);
            let mut keys = HashSet::new();
            for p in &set.positions {
                let state = GameState::from_fen(&p.fen).unwrap();
                validate_position(family, &state).unwrap();
                assert!(
                    minimal_forced_mate(state.board(), state.side_to_move(), 7).is_none(),
                    "control position is a near-mate: {}",
                    p.fen
                );
                assert!(!p.forced_mate_within_probe);
                keys.insert(p.canonical_key.clone());
            }
            assert_eq!(keys.len(), 4);
        }
    }

    #[test]
    fn random_control_is_deterministic() {
        let a = generate_random_control(Family::KQvK, 4, 7, 20261130, 100_000).unwrap();
        let b = generate_random_control(Family::KQvK, 4, 7, 20261130, 100_000).unwrap();
        let fa: Vec<_> = a.positions.iter().map(|p| &p.fen).collect();
        let fb: Vec<_> = b.positions.iter().map(|p| &p.fen).collect();
        assert_eq!(fa, fb);
        assert_eq!(a.attempts, b.attempts);
    }

    #[test]
    fn insufficient_material_is_not_a_forced_mate() {
        // K vs K after a hypothetical capture: Rules Profile V1 says draw.
        let kvk: Board = "8/8/8/4k3/8/8/8/4K3 b - - 0 1".parse().unwrap();
        assert!(!forced_mate_within(&kvk, Color::White, 7).0);
    }

    #[test]
    fn illegal_positions_are_rejected() {
        // Adjacent kings parse in cozy-chess but are not legal chess.
        let adjacent = GameState::from_fen("8/8/8/8/8/8/4k3/4K3 w - - 0 1").unwrap();
        assert!(validate_position(Family::KQvK, &adjacent).is_err());

        // Side not to move in check is refused by the FEN parser.
        assert!(GameState::from_fen("KQ5k/8/8/8/8/8/8/8 w - - 0 1").is_err());

        // Wrong family material, missing piece, extra piece, pawn.
        for (family, fen) in [
            (Family::KQvK, "8/8/8/4k3/8/8/3R4/4K3 w - - 0 1"),
            (Family::KQvK, "8/8/8/4k3/8/8/3Q4/4K2R w - - 0 1"),
            (Family::KQvK, "8/8/8/4k3/8/8/3P4/4K3 w - - 0 1"),
            (Family::KQvK, "8/8/8/4k3/8/8/8/4K3 w - - 0 1"),
            (Family::KRvK, "8/8/8/4k3/8/8/3Q4/4K3 w - - 0 1"),
        ] {
            let state = GameState::from_fen(fen).unwrap();
            assert!(validate_position(family, &state).is_err(), "{fen}");
        }

        // A legal KQK and KRK position pass.
        for (family, fen) in [
            (Family::KQvK, "8/8/8/4k3/8/8/3Q4/4K3 w - - 0 1"),
            (Family::KRvK, "8/8/8/4k3/8/8/3R4/4K3 w - - 0 1"),
        ] {
            let state = GameState::from_fen(fen).unwrap();
            validate_position(family, &state).unwrap();
        }
    }

    #[test]
    fn canonical_key_is_symmetry_invariant() {
        let fen = "8/8/8/4k3/8/8/3Q4/4K3 w - - 0 1";
        let key = canonical_key_for_fen("KQvK", fen).unwrap();
        // Rank reflection + colour swap: strong side is now Black.
        let swapped = "4k3/3q4/8/8/4K3/8/8/8 b - - 0 1";
        assert_eq!(canonical_key_for_fen("KQvK", swapped).unwrap(), key);
        // 180-degree rotation: e1->d8, d2->e7, e5->d4.
        let rotated = "3K4/4Q3/8/8/3k4/8/8/8 w - - 0 1";
        assert_eq!(canonical_key_for_fen("KQvK", rotated).unwrap(), key);
        // A different position must not collide.
        let other = "8/8/8/4k3/8/8/2Q5/4K3 w - - 0 1";
        assert_ne!(canonical_key_for_fen("KQvK", other).unwrap(), key);
    }

    #[test]
    fn split_rank_is_deterministic_and_key_dependent() {
        let a = split_rank(7, Family::KQvK, "abc");
        let b = split_rank(7, Family::KQvK, "abc");
        let c = split_rank(7, Family::KQvK, "abd");
        let d = split_rank(8, Family::KQvK, "abc");
        assert_eq!(a, b);
        assert_ne!(a, c);
        assert_ne!(a, d);
    }

    #[test]
    fn generation_is_deterministic() {
        let cfg = config(4, 100_000, 20, 1);
        let (r1, p1) = generate_family(&cfg, Family::KQvK).unwrap();
        let (r2, p2) = generate_family(&cfg, Family::KQvK).unwrap();
        assert_eq!(r1.accepted, 4);
        assert_eq!(r1.accepted, r2.accepted);
        assert_eq!(r1.attempts, r2.attempts);
        assert_eq!(r1.mate_depth_histogram, r2.mate_depth_histogram);
        let fens1: Vec<_> = p1.iter().map(|p| &p.fen).collect();
        let fens2: Vec<_> = p2.iter().map(|p| &p.fen).collect();
        assert_eq!(fens1, fens2);
        let keys1: Vec<_> = p1.iter().map(|p| &p.canonical_key).collect();
        let keys2: Vec<_> = p2.iter().map(|p| &p.canonical_key).collect();
        assert_eq!(keys1, keys2);
    }

    #[test]
    fn generated_positions_are_legal_and_verified() {
        let cfg = config(4, 100_000, 20, 3);
        let (result, positions) = generate_family(&cfg, Family::KQvK).unwrap();
        assert_eq!(result.accepted, 4);
        assert_eq!(result.train + result.heldout, 4);
        for p in &positions {
            let state = GameState::from_fen(&p.fen).unwrap();
            validate_position(Family::KQvK, &state).unwrap();
            assert!(p.mate_ply_bound <= cfg.max_mate_plies);
            assert_eq!(p.mate_ply_bound % 2, 1);
            assert_eq!(p.mate_in_moves, p.mate_ply_bound.div_ceil(2));
            let (ok, _) = forced_mate_within(state.board(), state.side_to_move(), p.mate_ply_bound);
            assert!(ok, "{} is not a forced mate", p.fen);
        }
    }

    #[test]
    fn split_has_no_symmetry_leakage() {
        let cfg = config(8, 100_000, 20, 1);
        let (_result, positions) = generate_family(&cfg, Family::KQvK).unwrap();
        assert_eq!(positions.len(), 8);
        let train: HashSet<_> = positions
            .iter()
            .filter(|p| p.split == Split::Train)
            .map(|p| p.canonical_key.clone())
            .collect();
        let heldout: HashSet<_> = positions
            .iter()
            .filter(|p| p.split == Split::HeldOut)
            .map(|p| p.canonical_key.clone())
            .collect();
        assert!(train.is_disjoint(&heldout));
        // Every symmetry/colour variant canonicalizes to the same key, so it
        // cannot cross the split.
        for p in &positions {
            let key = canonical_key_for_fen("KQvK", &p.fen).unwrap();
            assert_eq!(key, p.canonical_key);
            if p.split == Split::HeldOut {
                assert!(!train.contains(&key));
            }
        }
    }

    #[test]
    fn attempt_limit_and_empty_result_are_reported() {
        let (result, positions) = generate_family(&config(32, 0, 20, 1), Family::KQvK).unwrap();
        assert_eq!(result.attempts, 0);
        assert_eq!(result.accepted, 0);
        assert!(positions.is_empty());
        assert_eq!(result.stopped_by, StopReason::AttemptLimit);
        assert_eq!(result.acceptance_rate, 0.0);
        assert!(result.mate_depth_histogram.is_empty());

        let (tiny, positions) = generate_family(&config(32, 1, 20, 1), Family::KQvK).unwrap();
        assert!(tiny.accepted < 32);
        assert_eq!(tiny.stopped_by, StopReason::AttemptLimit);
        assert!(positions.len() < 32);
    }

    #[test]
    fn time_limit_is_reported() {
        let (result, positions) =
            generate_family(&config(32, 100_000, 0, 1), Family::KQvK).unwrap();
        assert_eq!(result.attempts, 0);
        assert_eq!(result.accepted, 0);
        assert!(positions.is_empty());
        assert_eq!(result.stopped_by, StopReason::TimeLimit);
    }

    #[test]
    fn config_validation_refuses_bad_shapes() {
        assert!(config(32, 10, 10, 1).validate().is_ok());
        assert!(config(0, 10, 10, 1).validate().is_err());
        assert!(config(32, 10, 10, 2).validate().is_err());
        assert!(config(32, 10, 10, 11).validate().is_err());
        let mut bad = config(32, 10, 10, 1);
        bad.heldout_fraction = 0.0;
        assert!(bad.validate().is_err());
        let mut bad = config(32, 10, 10, 1);
        bad.families = vec!["KBvK".into()];
        assert!(bad.validate().is_err());
        let mut bad = config(32, 10, 10, 1);
        bad.experiment = "something_else".into();
        assert!(bad.validate().is_err());
    }
}
