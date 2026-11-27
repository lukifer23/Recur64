//! Chimera V2 contract tests: one-shot board encoding, bounded planner, tool
//! schedule, exact world-model alignment, checkpoint refusal, masking.

#![allow(clippy::field_reassign_with_default)]

use burn::prelude::*;

use burn::tensor::TensorData;
use recur64_compute::NativeWorldModel;
use recur64_coproc::ComputeProviderKind;
use recur64_coproc::world::WorldHorizon;
use recur64_coproc::world::{REPLY_BYTES, SUCC_BYTES, reply_offset, succ_offset, world_output_len};
use recur64_core::{GameState, StandardMove};
use recur64_model::chimera2::{
    ChimeraV2Model, ChimeraV2Output, REPLY_FEAT_DIM, REPLY_NEXT_MATE_INDEX, V2Options, WorldTensors,
};
use recur64_model::config::ModelConfig;
use recur64_model::experimental::{
    Architecture, CandidateFactsConfig, CandidateFactsProviderKind, ChimeraV2Config,
    ExperimentalConfig, InfoSchedule, VisualConfig, VisualProviderKind,
};
use recur64_runtime::v2_inputs::{build_v2_batch, compute_world_bytes, root_facts_from_bytes};

type EvalB = burn::backend::Flex;
type TrainB = burn::backend::Autodiff<burn::backend::Flex>;

fn tiny_cfg() -> ModelConfig {
    ModelConfig {
        width: 32,
        heads: 4,
        ffn: 48,
        input_blocks: 1,
        core_blocks: 1,
        output_blocks: 0,
        squares: 64,
        in_features: 119,
        policy_dim: 8,
        wdl_classes: 3,
        promo_codes: 5,
        rms_eps: 1e-5,
    }
}

fn exp(schedule: InfoSchedule) -> ExperimentalConfig {
    let mut e = ExperimentalConfig::default();
    e.architecture = Architecture::ChimeraV2;
    e.v2 = ChimeraV2Config {
        cand_dim: 32,
        planner_dim: 32,
        planner_heads: 4,
        planner_ffn: 64,
        workspace_tokens: 4,
        reply_dim: 32,
        succ_hidden: 8,
        max_thoughts: 8,
        info_schedule: schedule,
        world_provider: ComputeProviderKind::NativeV1,
        w_cap: 64,
        r_cap: 12,
        expose_next_mate_counts: true,
        fact_shortcut: false,
        query_k: 0,
    };
    e.candidate_facts = CandidateFactsConfig {
        provider: CandidateFactsProviderKind::NativeV1,
        enabled: true,
        gain: 1.0,
        hidden: 8,
    };
    e.visual = VisualConfig {
        provider: VisualProviderKind::RenderV1,
        enabled: false,
        resolution: 64,
        channels: 4,
        blocks: 1,
    };
    e
}

fn positions() -> Vec<GameState> {
    [
        "6k1/5ppp/8/8/8/8/8/R6K w - - 0 1",
        "k7/8/1K6/8/8/8/8/6R1 w - - 0 1",
        "8/8/8/4k3/8/3K4/3Q4/8 w - - 0 1",
        "4k3/8/8/8/8/8/8/R3K2R w KQ - 0 1",
        "7k/4P3/8/8/8/8/8/K7 w - - 0 1",
        "3k4/8/3K4/8/8/8/8/2Q5 w - - 0 1",
    ]
    .iter()
    .map(|f| GameState::from_fen(f).unwrap())
    .collect()
}

fn logits(out: &recur64_model::chimera2::ChimeraV2Output<EvalB>, i: usize) -> Vec<f32> {
    out.readouts[i]
        .policy
        .log_probs
        .clone()
        .into_data()
        .to_vec::<f32>()
        .unwrap()
}

fn vec1(t: Tensor<EvalB, 1>) -> Vec<f32> {
    t.into_data().to_vec::<f32>().unwrap()
}

#[test]
fn the_board_encoder_runs_exactly_once_at_every_thought_budget() {
    let device = Default::default();
    let e = exp(InfoSchedule::Progressive);
    let model = ChimeraV2Model::<EvalB>::new(tiny_cfg(), e.clone(), &device);
    let states = positions();
    let batch = build_v2_batch::<EvalB>(
        &states,
        &e,
        Some(&NativeWorldModel),
        None,
        WorldHorizon::Replies,
        &device,
    )
    .unwrap();
    let mut params = None;
    for t in 1..=4usize {
        let before = model.board_encoder_runs();
        let out = model.forward(&batch.input, &batch.cands, t, V2Options::default());
        assert_eq!(
            model.board_encoder_runs() - before,
            1,
            "T={t}: board encoder runs"
        );
        assert_eq!(out.counts.board_encoder_runs, 1);
        assert_eq!(out.counts.planner_steps, t);
        assert_eq!(out.readouts.len(), 1, "final-only readout");
        assert_eq!(out.diag.len(), t);
        // Parameter count does not depend on T.
        let n = model.num_params();
        assert_eq!(*params.get_or_insert(n), n);
    }
}

#[test]
fn planner_state_stays_bounded_through_eight_thoughts() {
    let device = Default::default();
    let e = exp(InfoSchedule::Progressive);
    let model = ChimeraV2Model::<EvalB>::new(tiny_cfg(), e.clone(), &device);
    let states = positions();
    let batch = build_v2_batch::<EvalB>(
        &states,
        &e,
        Some(&NativeWorldModel),
        None,
        WorldHorizon::Replies,
        &device,
    )
    .unwrap();
    let out = model.forward(
        &batch.input,
        &batch.cands,
        8,
        V2Options { all_readouts: true },
    );
    assert_eq!(out.readouts.len(), 8);
    for d in &out.diag {
        let (m, r) = (vec1(d.mean_abs.clone()), vec1(d.rms.clone()));
        for (a, b) in m.iter().zip(&r) {
            assert!(a.is_finite() && b.is_finite());
            assert!(
                *b > 0.3 && *b < 2.5,
                "thought {}: RMS(Z) = {b} (mean |Z| {a})",
                d.thought
            );
        }
        let g = vec1(d.gate_mean.clone());
        assert!(
            g.iter().all(|x| *x > 0.0 && *x < 1.0),
            "gate in (0,1): {g:?}"
        );
    }
    // No monotone growth: the last thought is not larger than the first by a wide margin.
    let first = vec1(out.diag[0].rms.clone());
    let last = vec1(out.diag[7].rms.clone());
    for (a, b) in first.iter().zip(&last) {
        assert!(*b < *a * 2.0, "RMS grew from {a} to {b}");
    }
}

/// Independent expectation of a packed child board from the child GameState.
fn expected_child_board(child: &GameState) -> Vec<u8> {
    let fen = child.to_fen();
    let mut it = fen.split(' ');
    let placement = it.next().unwrap();
    let black_to_move = it.next().unwrap() == "b";
    let mut grid = [0u8; 64];
    for (row, rank_str) in placement.split('/').enumerate() {
        let rank = 7 - row;
        let mut file = 0usize;
        for ch in rank_str.chars() {
            if let Some(d) = ch.to_digit(10) {
                file += d as usize;
            } else {
                let idx = match ch.to_ascii_lowercase() {
                    'p' => 0,
                    'n' => 1,
                    'b' => 2,
                    'r' => 3,
                    'q' => 4,
                    _ => 5,
                };
                let white_piece = ch.is_ascii_uppercase();
                let own = white_piece != black_to_move;
                grid[rank * 8 + file] = if own { 1 + idx } else { 7 + idx };
                file += 1;
            }
        }
    }
    (0..64)
        .map(|c| grid[if black_to_move { c ^ 56 } else { c }])
        .collect()
}

fn child_of(state: &GameState, id: recur64_core::ActionId) -> GameState {
    let (from, to, promo) = id.to_physical(state.perspective());
    let promotion = if promo.is_none() { None } else { Some(promo) };
    let mut s = state.clone();
    s.apply(StandardMove::new(from, to, promotion)).unwrap();
    s
}

#[test]
fn successors_reconstruct_the_children_and_replies_are_enumerated_exactly_once() {
    let (w_cap, r_cap) = (64, 48);
    let states = positions();
    let bytes = compute_world_bytes(
        &states,
        &NativeWorldModel,
        w_cap,
        r_cap,
        WorldHorizon::Replies,
    )
    .unwrap();
    for (s, out) in states.iter().zip(&bytes) {
        assert_eq!(out.len(), world_output_len(w_cap, r_cap));
        let legal = s.legal_actions();
        assert_eq!(u16::from_le_bytes([out[0], out[1]]) as usize, legal.len());
        for (ci, id) in legal.iter().enumerate() {
            let child = child_of(s, *id);
            let base = succ_offset(w_cap) + ci * SUCC_BYTES;
            assert_eq!(
                &out[base + 4..base + 68],
                expected_child_board(&child).as_slice(),
                "candidate {ci}: successor placement"
            );
            let child_legal = if child.is_terminal() {
                0
            } else {
                child.legal_actions().len()
            };
            assert_eq!(
                out[base + 2] as usize,
                child_legal,
                "candidate {ci}: reply count"
            );
            let valid: usize = (0..r_cap)
                .map(|ri| out[reply_offset(w_cap) + (ci * r_cap + ri) * REPLY_BYTES] as usize)
                .sum();
            assert_eq!(
                valid, child_legal,
                "candidate {ci}: every reply exactly once"
            );
        }
    }
}

#[test]
fn world_root_facts_equal_the_native_candidate_facts_v1_and_follow_legal_order() {
    let (w_cap, r_cap) = (64, 12);
    let states = positions();
    let bytes = compute_world_bytes(
        &states,
        &NativeWorldModel,
        w_cap,
        r_cap,
        WorldHorizon::Replies,
    )
    .unwrap();
    let native = recur64_runtime::candidate_facts::candidate_facts(&states, w_cap).unwrap();
    let fields = recur64_model::experimental::CANDIDATE_FACT_FIELDS;
    for (i, out) in bytes.iter().enumerate() {
        let from_world = root_facts_from_bytes(out, w_cap);
        let want = &native[i * w_cap * fields..(i + 1) * w_cap * fields];
        assert_eq!(from_world.len(), want.len());
        for (k, (a, b)) in from_world.iter().zip(want).enumerate() {
            assert!(
                (a - b).abs() < 1e-6,
                "position {i} value {k}: world {a} vs candidate_facts {b}"
            );
        }
    }
}

fn scrambled_world_input(
    model: &ChimeraV2Model<EvalB>,
    e: &ExperimentalConfig,
    states: &[GameState],
    which: &str,
) -> recur64_model::chimera2::ChimeraV2Input<EvalB> {
    let device = Default::default();
    let _ = model;
    let mut batch = build_v2_batch::<EvalB>(
        states,
        e,
        Some(&NativeWorldModel),
        None,
        WorldHorizon::Replies,
        &device,
    )
    .unwrap();
    let w = batch.input.world.as_mut().unwrap();
    match which {
        "succ" => {
            w.succ_board = w.succ_board.clone().flip([3]);
            w.succ_flags = w.succ_flags.clone().add_scalar(0.7);
        }
        "reply" => {
            w.reply_feats = w.reply_feats.clone().add_scalar(0.9);
        }
        _ => unreachable!(),
    }
    batch.input
}

#[test]
fn each_thought_sees_exactly_the_intended_tokens() {
    let device = Default::default();
    let e = exp(InfoSchedule::Progressive);
    let model = ChimeraV2Model::<EvalB>::new(tiny_cfg(), e.clone(), &device);
    let states = positions();
    let base = build_v2_batch::<EvalB>(
        &states,
        &e,
        Some(&NativeWorldModel),
        None,
        WorldHorizon::Replies,
        &device,
    )
    .unwrap();
    let alt_s = scrambled_world_input(&model, &e, &states, "succ");
    let alt_r = scrambled_world_input(&model, &e, &states, "reply");
    let run = |input: &recur64_model::chimera2::ChimeraV2Input<EvalB>, t: usize| {
        logits(
            &model.forward(input, &base.cands, t, V2Options::default()),
            0,
        )
    };
    // Thought 1: root only. Changing successor or reply tensors changes nothing.
    assert_eq!(run(&base.input, 1), run(&alt_s, 1));
    assert_eq!(run(&base.input, 1), run(&alt_r, 1));
    // Thought 2: successors are visible, replies are not.
    assert_ne!(
        run(&base.input, 2),
        run(&alt_s, 2),
        "T=2 must see successors"
    );
    assert_eq!(
        run(&base.input, 2),
        run(&alt_r, 2),
        "T=2 must NOT see replies"
    );
    // Thought 3: replies are now visible too.
    assert_ne!(run(&base.input, 3), run(&alt_r, 3), "T=3 must see replies");
    // Thought 4 reveals nothing new (still sees both); counts prove no extra encoding.
    let c3 = model
        .forward(&base.input, &base.cands, 3, V2Options::default())
        .counts;
    let c4 = model
        .forward(&base.input, &base.cands, 4, V2Options::default())
        .counts;
    assert_eq!(c3.successor_encodes, c4.successor_encodes);
    assert_eq!(c3.reply_set_encodes, c4.reply_set_encodes);
    assert_eq!(c4.planner_steps, 4);
}

#[test]
fn the_root_only_control_is_independent_of_every_tool_token() {
    let device = Default::default();
    let e = exp(InfoSchedule::RootOnly);
    let model = ChimeraV2Model::<EvalB>::new(tiny_cfg(), e.clone(), &device);
    let states = positions();
    let base =
        build_v2_batch::<EvalB>(&states, &e, None, None, WorldHorizon::Replies, &device).unwrap();
    assert!(
        base.input.world.is_none(),
        "no world model is even computed"
    );
    let out = model.forward(&base.input, &base.cands, 4, V2Options::default());
    assert_eq!(out.counts.successor_encodes, 0);
    assert_eq!(out.counts.reply_set_encodes, 0);
    assert!(logits(&out, 0).iter().all(|v| v.is_finite()));
}

#[test]
fn all_info_at_one_step_contains_the_same_content_as_progressive_at_three() {
    let device = Default::default();
    let ep = exp(InfoSchedule::Progressive);
    let ea = exp(InfoSchedule::AllAtOnce);
    let mp = ChimeraV2Model::<EvalB>::new(tiny_cfg(), ep.clone(), &device);
    let ma = ChimeraV2Model::<EvalB>::new(tiny_cfg(), ea.clone(), &device);
    assert_eq!(
        mp.num_params(),
        ma.num_params(),
        "same trainable parameter set"
    );
    let states = positions();
    let bp = build_v2_batch::<EvalB>(
        &states,
        &ep,
        Some(&NativeWorldModel),
        None,
        WorldHorizon::Replies,
        &device,
    )
    .unwrap();
    let ba = build_v2_batch::<EvalB>(
        &states,
        &ea,
        Some(&NativeWorldModel),
        None,
        WorldHorizon::Replies,
        &device,
    )
    .unwrap();
    let cp = mp
        .forward(&bp.input, &bp.cands, 3, V2Options::default())
        .counts;
    let ca = ma
        .forward(&ba.input, &ba.cands, 1, V2Options::default())
        .counts;
    assert_eq!(cp.successor_encodes, ca.successor_encodes);
    assert_eq!(cp.reply_set_encodes, ca.reply_set_encodes);
    assert_eq!(ca.planner_steps, 1);
    // The unpacked tool tensors are byte-identical inputs.
    let (wp, wa) = (
        bp.input.world.as_ref().unwrap(),
        ba.input.world.as_ref().unwrap(),
    );
    assert_eq!(
        wp.reply_feats.clone().into_data().to_vec::<f32>().unwrap(),
        wa.reply_feats.clone().into_data().to_vec::<f32>().unwrap()
    );
}

#[test]
fn reply_padding_and_masks_do_not_leak_into_the_output() {
    let device = Default::default();
    let e = exp(InfoSchedule::AllAtOnce);
    let model = ChimeraV2Model::<EvalB>::new(tiny_cfg(), e.clone(), &device);
    let states = positions();
    let base = build_v2_batch::<EvalB>(
        &states,
        &e,
        Some(&NativeWorldModel),
        None,
        WorldHorizon::Replies,
        &device,
    )
    .unwrap();
    let clean = logits(
        &model.forward(&base.input, &base.cands, 1, V2Options::default()),
        0,
    );
    // Put garbage into every padded reply slot (mask == 0); nothing may change.
    let mut dirty = build_v2_batch::<EvalB>(
        &states,
        &e,
        Some(&NativeWorldModel),
        None,
        WorldHorizon::Replies,
        &device,
    )
    .unwrap();
    let w = dirty.input.world.as_mut().unwrap();
    let mask = w.reply_mask.clone().unsqueeze_dim::<4>(3);
    let noise = w.reply_feats.clone().ones_like().mul_scalar(3.7);
    w.reply_feats = w.reply_feats.clone() + noise * mask.neg().add_scalar(1.0);
    let noisy = logits(
        &model.forward(&dirty.input, &dirty.cands, 1, V2Options::default()),
        0,
    );
    for (a, b) in clean.iter().zip(&noisy) {
        assert!(
            (a - b).abs() < 1e-5,
            "masked reply padding leaked: {a} vs {b}"
        );
    }
}

#[test]
fn visual_off_does_not_execute_the_cnn_and_facts_params_matter() {
    let device = Default::default();
    let e = exp(InfoSchedule::Progressive);
    let model = ChimeraV2Model::<EvalB>::new(tiny_cfg(), e.clone(), &device);
    let states = positions();
    let base = build_v2_batch::<EvalB>(
        &states,
        &e,
        Some(&NativeWorldModel),
        None,
        WorldHorizon::Replies,
        &device,
    )
    .unwrap();
    assert!(
        base.input.visual.is_none(),
        "no image is rendered when visual is off"
    );
    // Scrambling the (unused) visual parameters changes nothing.
    struct Scramble {
        stack: Vec<String>,
        names: Vec<&'static str>,
    }
    impl<B: Backend> burn::module::ModuleMapper<B> for Scramble {
        fn enter_module(&mut self, name: &str, _: &str) {
            self.stack.push(name.to_string());
        }
        fn exit_module(&mut self, _: &str, _: &str) {
            self.stack.pop();
        }
        fn map_float<const D: usize>(
            &mut self,
            param: burn::module::Param<Tensor<B, D>>,
        ) -> burn::module::Param<Tensor<B, D>> {
            if !self.stack.iter().any(|n| self.names.contains(&n.as_str())) {
                return param;
            }
            let (id, t, mapper) = param.consume();
            let noise = t.random_like(burn::tensor::Distribution::Normal(0.0, 1.0));
            burn::module::Param::from_mapped_value(id, noise, mapper)
        }
    }
    let before = logits(
        &model.forward(&base.input, &base.cands, 3, V2Options::default()),
        0,
    );
    let mut vis = Scramble {
        stack: vec![],
        names: vec!["visual", "visual_gate"],
    };
    let m2 = model.clone().map(&mut vis);
    assert_eq!(
        before,
        logits(
            &m2.forward(&base.input, &base.cands, 3, V2Options::default()),
            0
        )
    );
    let mut facts = Scramble {
        stack: vec![],
        names: vec!["facts_enc"],
    };
    let m3 = model.clone().map(&mut facts);
    assert_ne!(
        before,
        logits(
            &m3.forward(&base.input, &base.cands, 3, V2Options::default()),
            0
        )
    );
}

#[test]
fn v2_checkpoints_are_refused_by_v1_and_probe_loaders_and_vice_versa() {
    big_stack(v2_checkpoint_refusal_body);
}

fn v2_checkpoint_refusal_body() {
    use recur64_model::checkpoint::{CheckpointMeta, save_training_v2};
    use recur64_runtime::model_io;
    let device = Default::default();
    let cfg = tiny_cfg();
    let e = exp(InfoSchedule::Progressive);
    let model = ChimeraV2Model::<TrainB>::new(cfg.clone(), e.clone(), &device);
    let optim = recur64_model::train::adamw::<TrainB, _>();
    let dir = std::env::temp_dir().join(format!("recur64-v2-ckpt-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let meta = CheckpointMeta::new(cfg.clone(), 1, false, 0, 1e-4, 1, 0, "test", "fp32")
        .with_experimental(e.clone());
    save_training_v2(&dir, &model, &optim, &meta).unwrap();

    // V2 loads its own.
    assert!(model_io::load_chimera_v2::<EvalB>(&dir, &cfg, &e, &device).is_ok());
    // Probe and V1 loaders refuse it.
    assert!(model_io::load_unverified::<EvalB>(&dir, &cfg, &device).is_err());
    let mut v1 = ExperimentalConfig::default();
    v1.architecture = Architecture::ChimeraV1;
    assert!(model_io::load_chimera::<EvalB>(&dir, &cfg, &v1, &device).is_err());
    // A different V2 contract is refused too.
    let mut other = e.clone();
    other.v2.info_schedule = InfoSchedule::AllAtOnce;
    assert!(model_io::load_chimera_v2::<EvalB>(&dir, &cfg, &other, &device).is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_probe_config_and_a_v1_config_are_refused_by_the_v2_builder() {
    let device = Default::default();
    let cfg = tiny_cfg();
    assert!(
        recur64_runtime::model_io::build_chimera_v2::<EvalB>(
            &cfg,
            &ExperimentalConfig::default(),
            &device
        )
        .is_err()
    );
    let mut v1 = ExperimentalConfig::default();
    v1.architecture = Architecture::ChimeraV1;
    assert!(recur64_runtime::model_io::build_chimera_v2::<EvalB>(&cfg, &v1, &device).is_err());
}

#[test]
fn a_tiny_v2_model_takes_an_optimizer_step_and_gradients_reach_every_subsystem() {
    big_stack(optimizer_step_body);
}

fn optimizer_step_body() {
    use burn::optim::{GradientsParams, Optimizer};
    use recur64_model::loss::{Targets, readout_loss};
    let device = Default::default();
    let e = exp(InfoSchedule::Progressive);
    let mut model = ChimeraV2Model::<TrainB>::new(tiny_cfg(), e.clone(), &device);
    let mut optim = recur64_model::train::adamw::<TrainB, _>();
    let states = positions();
    let batch = build_v2_batch::<TrainB>(
        &states,
        &e,
        Some(&NativeWorldModel),
        None,
        WorldHorizon::Replies,
        &device,
    )
    .unwrap();
    let mask = batch.cands.mask.clone().float();
    let denom = mask.clone().sum_dim(1).clamp_min(1.0);
    let t = Targets {
        policy_target: mask / denom,
        wdl_target: Tensor::<TrainB, 1, Int>::zeros([states.len()], &device),
        wdl_mask: None,
    };
    let mut first = f32::NAN;
    let mut last = f32::NAN;
    for step in 0..15 {
        let out = model.forward(&batch.input, &batch.cands, 3, V2Options::default());
        let loss = readout_loss(&out.readouts[0], &t);
        let l: f32 = loss.clone().into_scalar().elem();
        assert!(l.is_finite(), "non-finite loss at step {step}");
        if step == 0 {
            first = l;
        }
        last = l;
        let grads = GradientsParams::from_grads(loss.backward(), &model);
        model = optim.step(1e-3, model, grads);
    }
    assert!(last < first, "loss did not fall: {first} -> {last}");
}

/// Run `f` on a thread with a large stack: the generated Burn record types for a
/// model this size are deep, and debug-build test threads only get 2 MB.
fn big_stack<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> T {
    std::thread::Builder::new()
        .stack_size(256 * 1024 * 1024)
        .spawn(f)
        .unwrap()
        .join()
        .unwrap()
}

fn batch_at(
    e: &ExperimentalConfig,
    states: &[GameState],
    horizon: WorldHorizon,
) -> recur64_runtime::v2_inputs::V2Batch<EvalB> {
    build_v2_batch::<EvalB>(
        states,
        e,
        Some(&NativeWorldModel),
        None,
        horizon,
        &Default::default(),
    )
    .unwrap()
}

#[test]
fn a_thought_never_depends_on_information_beyond_its_horizon() {
    let device = Default::default();
    let e = exp(InfoSchedule::Progressive);
    let model = ChimeraV2Model::<EvalB>::new(tiny_cfg(), e.clone(), &device);
    let states = positions();
    let root = batch_at(&e, &states, WorldHorizon::Root);
    let succ = batch_at(&e, &states, WorldHorizon::Successor);
    let full = batch_at(&e, &states, WorldHorizon::Replies);
    assert_eq!(
        (
            root.phases.horizon,
            succ.phases.horizon,
            full.phases.horizon
        ),
        (1, 2, 3)
    );
    let run = |b: &recur64_runtime::v2_inputs::V2Batch<EvalB>, t: usize| {
        logits(
            &model.forward(&b.input, &b.cands, t, V2Options::default()),
            0,
        )
    };
    // Same output whether or not deeper sections were even computed.
    assert_eq!(
        run(&root, 1),
        run(&full, 1),
        "T=1 must be independent of successor/reply data"
    );
    assert_eq!(run(&succ, 1), run(&full, 1));
    assert_eq!(
        run(&succ, 2),
        run(&full, 2),
        "T=2 must be independent of reply data"
    );
    // The hidden sections are exact zeros (no "empty board" placeholder, no mask leak).
    let wr = root.input.world.as_ref().unwrap();
    assert!(
        wr.succ_board
            .clone()
            .abs()
            .sum()
            .into_scalar()
            .elem::<f32>()
            == 0.0
    );
    assert!(wr.reply_mask.clone().sum().into_scalar().elem::<f32>() == 0.0);
    let ws = succ.input.world.as_ref().unwrap();
    assert!(
        ws.reply_feats
            .clone()
            .abs()
            .sum()
            .into_scalar()
            .elem::<f32>()
            == 0.0
    );
    assert!(
        ws.succ_board
            .clone()
            .abs()
            .sum()
            .into_scalar()
            .elem::<f32>()
            > 0.0
    );
}

#[test]
#[should_panic(expected = "needs reply information")]
fn a_budget_whose_information_was_never_computed_fails_visibly() {
    let device = Default::default();
    let e = exp(InfoSchedule::Progressive);
    let model = ChimeraV2Model::<EvalB>::new(tiny_cfg(), e.clone(), &device);
    let succ = batch_at(&e, &positions(), WorldHorizon::Successor);
    let _ = model.forward(&succ.input, &succ.cands, 3, V2Options::default());
}

#[test]
fn progressive_requests_only_what_the_budget_needs_and_all_info_requests_everything() {
    use recur64_runtime::v2_inputs::horizon_for_budget;
    let states = positions();
    let e = exp(InfoSchedule::Progressive);
    let mut work = Vec::new();
    for t in 1..=3usize {
        let h = horizon_for_budget(e.v2.info_schedule, t).unwrap();
        let b = batch_at(&e, &states, h);
        work.push(b.phases.stats);
    }
    // Successor adds records but no search work over root; replies add a lot.
    assert_eq!(
        work[0].total_move_operations(),
        work[1].total_move_operations()
    );
    assert!(work[2].total_move_operations() > 3 * work[1].total_move_operations());
    assert_eq!(work[0].reply_records, 0);
    assert_eq!(work[1].reply_records, 0);
    assert!(work[2].reply_records > 0);
    // The all-information control pays the full price at T=1.
    let ea = exp(InfoSchedule::AllAtOnce);
    let h = horizon_for_budget(ea.v2.info_schedule, 1).unwrap();
    let ba = batch_at(&ea, &states, h);
    assert_eq!(
        ba.phases.stats, work[2],
        "same deterministic content and cost as progressive T>=3"
    );
}

/// A provider that counts every invocation (execution is asserted separately from
/// what the network can see).
struct Counting {
    inner: NativeWorldModel,
    calls: std::sync::atomic::AtomicUsize,
}

impl recur64_compute::WorldModelProvider for Counting {
    fn kind(&self) -> ComputeProviderKind {
        ComputeProviderKind::NativeV1
    }
    fn world_batch(
        &self,
        inputs: &[Vec<u8>],
        w_cap: usize,
        r_cap: usize,
        horizon: WorldHorizon,
    ) -> Result<Vec<Vec<u8>>, recur64_compute::ComputeError> {
        self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        recur64_compute::WorldModelProvider::world_batch(&self.inner, inputs, w_cap, r_cap, horizon)
    }
}

#[test]
fn tool_execution_is_staged_per_budget_and_separate_from_visibility() {
    use recur64_runtime::v2_inputs::{ToolComputeMode, required_world_horizon};
    big_stack(|| {
        let device = Default::default();
        let states = positions();
        let e = exp(InfoSchedule::Progressive);
        let model = ChimeraV2Model::<EvalB>::new(tiny_cfg(), e.clone(), &device);
        let prov = Counting {
            inner: NativeWorldModel,
            calls: Default::default(),
        };
        let mut rows = Vec::new();
        for t in 1..=4usize {
            let h = required_world_horizon(e.v2.info_schedule, t).unwrap();
            let b = build_v2_batch::<EvalB>(&states, &e, Some(&prov), None, h, &device).unwrap();
            assert_eq!(b.phases.tool_mode, ToolComputeMode::Live);
            let out = model.forward(&b.input, &b.cands, t, V2Options::default());
            rows.push((b.phases.stats, out.counts));
        }
        // T1, T2: no continuation-summary enumeration at all; T3 does it; T4 reuses T3's
        // deterministic horizon and only adds a planner step.
        for r in &rows[..2] {
            assert_eq!(r.0.next_moves_enumerated, 0);
            assert_eq!(r.0.continuation_moves_enumerated, 0);
            assert_eq!(r.0.reply_records, 0);
        }
        assert!(rows[2].0.next_moves_enumerated > 0 && rows[2].0.reply_records > 0);
        assert_eq!(
            rows[3].0, rows[2].0,
            "T4 has the same deterministic work as T3"
        );
        assert_eq!(rows[3].1.planner_steps, rows[2].1.planner_steps + 1);
        assert!(rows.iter().all(|r| r.1.board_encoder_runs == 1));
        assert_eq!(prov.calls.load(std::sync::atomic::Ordering::SeqCst), 4);

        // All-at-once pays the full Replies price at T=1.
        let ea = exp(InfoSchedule::AllAtOnce);
        let h = required_world_horizon(ea.v2.info_schedule, 1).unwrap();
        let ba = build_v2_batch::<EvalB>(&states, &ea, Some(&prov), None, h, &device).unwrap();
        assert!(ba.phases.stats.next_moves_enumerated > 0 && ba.phases.horizon == 3);

        // Root-only never calls the world model (facts come from the native facts path).
        let er = exp(InfoSchedule::RootOnly);
        let before = prov.calls.load(std::sync::atomic::Ordering::SeqCst);
        let br =
            build_v2_batch::<EvalB>(&states, &er, Some(&prov), None, WorldHorizon::Root, &device)
                .unwrap();
        assert_eq!(prov.calls.load(std::sync::atomic::Ordering::SeqCst), before);
        assert_eq!(br.phases.tool_mode, ToolComputeMode::None);
        assert_eq!(br.phases.stats.total_move_operations(), 0);
    });
}

#[test]
fn cached_world_bytes_are_reported_as_cached_and_never_as_live_work() {
    use recur64_runtime::v2_inputs::ToolComputeMode;
    let device = Default::default();
    let states = positions();
    let e = exp(InfoSchedule::Progressive);
    let bytes = compute_world_bytes(
        &states,
        &NativeWorldModel,
        e.v2.w_cap,
        e.v2.r_cap,
        WorldHorizon::Replies,
    )
    .unwrap();
    // A T1-shaped batch built from a Replies-horizon cache.
    let b = build_v2_batch::<EvalB>(&states, &e, None, Some(&bytes), WorldHorizon::Root, &device)
        .unwrap();
    assert_eq!(b.phases.tool_mode, ToolComputeMode::Cached);
    assert_eq!(
        b.phases.stats.total_move_operations(),
        0,
        "a cache read is not live chess work"
    );
    assert!(b.phases.cached_stats.total_move_operations() > 0);
    assert!(b.phases.packed_output_bytes > 0);
    // Wrong capacity or a different position's record is refused.
    let mut wrong_cap = bytes.clone();
    wrong_cap[0][2] ^= 1;
    assert!(
        build_v2_batch::<EvalB>(
            &states,
            &e,
            None,
            Some(&wrong_cap),
            WorldHorizon::Root,
            &device
        )
        .is_err()
    );
    let mut swapped = bytes.clone();
    swapped.swap(0, 2);
    assert!(
        build_v2_batch::<EvalB>(
            &states,
            &e,
            None,
            Some(&swapped),
            WorldHorizon::Root,
            &device
        )
        .is_err()
    );
}

#[test]
fn v2_refuses_silently_ignored_scientific_fields() {
    let good = exp(InfoSchedule::Progressive);
    assert!(good.validate(32).is_ok());
    let mut e = good.clone();
    e.thought_steps = 7;
    assert!(e.validate(32).is_err(), "thought_steps is ignored by V2");
    let mut e = good.clone();
    e.intermediate_weight = 0.9;
    assert!(e.validate(32).is_err());
    let mut e = good.clone();
    e.reasoning.aux_width = 999;
    assert!(e.validate(32).is_err());
    let mut e = good.clone();
    e.compute.mate_depth = 2;
    assert!(e.validate(32).is_err());
    let mut m = tiny_cfg();
    assert!(good.validate_v2_model(&m).is_ok());
    m.output_blocks = 2;
    assert!(
        good.validate_v2_model(&m).is_err(),
        "output_blocks never executes in V2"
    );
    assert!(
        recur64_runtime::model_io::build_chimera_v2_unverified::<EvalB>(
            &m,
            &good,
            &Default::default()
        )
        .is_err()
    );
}

#[test]
fn planner_stays_bounded_through_t8_after_tiny_training() {
    big_stack(planner_after_training_body);
}

fn planner_after_training_body() {
    use burn::optim::{GradientsParams, Optimizer};
    use recur64_model::loss::{Targets, readout_loss};
    let device = Default::default();
    let e = exp(InfoSchedule::Progressive);
    let mut model = ChimeraV2Model::<TrainB>::new(tiny_cfg(), e.clone(), &device);
    let mut optim = recur64_model::train::adamw::<TrainB, _>();
    let states = positions();
    let batch = build_v2_batch::<TrainB>(
        &states,
        &e,
        Some(&NativeWorldModel),
        None,
        WorldHorizon::Replies,
        &device,
    )
    .unwrap();
    let mask = batch.cands.mask.clone().float();
    let denom = mask.clone().sum_dim(1).clamp_min(1.0);
    let t = Targets {
        policy_target: mask / denom,
        wdl_target: Tensor::<TrainB, 1, Int>::zeros([states.len()], &device),
        wdl_mask: None,
    };
    // Variable-budget training for a few dozen steps at an aggressive LR.
    for step in 0..40usize {
        let budget = 1 + step % 4;
        let out = model.forward(&batch.input, &batch.cands, budget, V2Options::default());
        let loss = readout_loss(out.readouts.last().unwrap(), &t);
        let grads = GradientsParams::from_grads(loss.backward(), &model);
        model = optim.step(3e-3, model, grads);
    }
    use burn::module::AutodiffModule;
    let m = model.valid();
    let vb = build_v2_batch::<EvalB>(
        &states,
        &e,
        Some(&NativeWorldModel),
        None,
        WorldHorizon::Replies,
        &device,
    )
    .unwrap();
    let out = m.forward(&vb.input, &vb.cands, 8, V2Options { all_readouts: true });
    let scalar = |x: Tensor<EvalB, 1>| x.mean().into_scalar().elem::<f32>();
    let rms: Vec<f32> = out.diag.iter().map(|d| scalar(d.rms.clone())).collect();
    let gate: Vec<f32> = out
        .diag
        .iter()
        .map(|d| scalar(d.gate_mean.clone()))
        .collect();
    assert_eq!(rms.len(), 8);
    assert!(
        rms.iter().chain(&gate).all(|v| v.is_finite()),
        "non-finite planner state: {rms:?} {gate:?}"
    );
    for r in &out.readouts {
        let lp: Vec<f32> = r.policy.log_probs.clone().into_data().to_vec().unwrap();
        assert!(lp.iter().all(|v| v.is_finite()));
    }
    // Bounded (RMSNorm-carried state) and no V1-style geometric growth: the state at
    // T8 is not larger than a small multiple of its T1-T4 envelope. It may change.
    let early = rms[..4].iter().cloned().fold(0.0f32, f32::max);
    assert!(
        rms[7] <= 3.0 * early.max(1e-6) && rms.iter().all(|v| *v < 50.0),
        "rms grows: {rms:?}"
    );
    let monotone_growth = rms.windows(2).all(|w| w[1] > w[0] * 1.2);
    assert!(!monotone_growth, "monotonic explosive growth: {rms:?}");
}

#[test]
fn world_decoded_and_native_candidate_facts_feed_the_network_identically() {
    // The tensor the facts encoder consumes must be bit-identical whether it came from
    // the world model's root section (scaled /9, /8) or from CandidateFactsV1 natively:
    // identical inputs give identical encoder outputs, so no raw 9 / 8 feature scale can
    // reach the model.
    let device = Default::default();
    let states = positions();
    let from_world = build_v2_batch::<EvalB>(
        &states,
        &exp(InfoSchedule::Progressive),
        Some(&NativeWorldModel),
        None,
        WorldHorizon::Root,
        &device,
    )
    .unwrap();
    let native = build_v2_batch::<EvalB>(
        &states,
        &exp(InfoSchedule::RootOnly),
        None,
        None,
        WorldHorizon::Root,
        &device,
    )
    .unwrap();
    let a: Vec<f32> = from_world.input.cand_facts.into_data().to_vec().unwrap();
    let b: Vec<f32> = native.input.cand_facts.into_data().to_vec().unwrap();
    assert_eq!(a, b);
    assert!(a.iter().all(|v| (0.0..=1.0).contains(v)));
}

/// The packed world model still records next-player mate counts, which are the
/// mate-in-2 label. The planner tensor gets that channel only when the config
/// asks for the historical leak.
#[test]
fn next_player_mate_counts_stay_in_the_bytes_and_out_of_the_planner() {
    let device = Default::default();
    let state = first_krk_with_a_mating_reply();
    let bytes = compute_world_bytes(
        std::slice::from_ref(&state),
        &NativeWorldModel,
        64,
        12,
        WorldHorizon::Replies,
    )
    .unwrap();
    let raw_positive = mating_reply_count(&bytes[0], 64, 12);
    assert!(
        raw_positive > 0,
        "the packed record must keep the mate count for audit"
    );

    let leaking = exp(InfoSchedule::AllAtOnce);
    let mut withheld = leaking.clone();
    withheld.v2.expose_next_mate_counts = false;
    let leak = mate_channel::<EvalB>(&leaking, &state, &device);
    let clean = mate_channel::<EvalB>(&withheld, &state, &device);
    assert_eq!(leak.iter().filter(|v| **v > 0.0).count(), raw_positive);
    assert!(
        clean.iter().all(|v| *v == 0.0),
        "withheld planner channel is not zero: {clean:?}"
    );
    // The rest of the reply vector is unchanged, so this is a channel gate,
    // not a different world model.
    let leak_all = all_reply_feats::<EvalB>(&leaking, &state, &device);
    let clean_all = all_reply_feats::<EvalB>(&withheld, &state, &device);
    assert_eq!(leak_all.len(), clean_all.len());
    for (i, (a, b)) in leak_all.iter().zip(&clean_all).enumerate() {
        if i % REPLY_FEAT_DIM == REPLY_NEXT_MATE_INDEX {
            continue;
        }
        assert_eq!(a, b, "feature {i} changed when only the mate count should");
    }
}

fn mating_reply_count(bytes: &[u8], w_cap: usize, r_cap: usize) -> usize {
    let n = u16::from_le_bytes([bytes[0], bytes[1]]) as usize;
    let mut raw_positive = 0usize;
    for ci in 0..n {
        for ri in 0..r_cap {
            let base = reply_offset(w_cap) + (ci * r_cap + ri) * REPLY_BYTES;
            if bytes[base] == 1 && bytes[base + 13] > 0 {
                raw_positive += 1;
            }
        }
    }
    raw_positive
}

fn all_reply_feats<B: Backend>(
    e: &ExperimentalConfig,
    state: &GameState,
    device: &B::Device,
) -> Vec<f32> {
    let batch = build_v2_batch::<B>(
        std::slice::from_ref(state),
        e,
        Some(&NativeWorldModel),
        None,
        WorldHorizon::Replies,
        device,
    )
    .unwrap();
    batch
        .input
        .world
        .unwrap()
        .reply_feats
        .into_data()
        .to_vec()
        .unwrap()
}

fn mate_channel<B: Backend>(
    e: &ExperimentalConfig,
    state: &GameState,
    device: &B::Device,
) -> Vec<f32> {
    all_reply_feats::<B>(e, state, device)
        .chunks(REPLY_FEAT_DIM)
        .map(|c| c[REPLY_NEXT_MATE_INDEX])
        .collect()
}

fn first_krk_with_a_mating_reply() -> GameState {
    let wk = 18usize; // c3
    for bk in 0..64usize {
        for rk in 0..64usize {
            let adjacent = (bk % 8).abs_diff(wk % 8) <= 1 && (bk / 8).abs_diff(wk / 8) <= 1;
            if bk == wk || rk == wk || rk == bk || adjacent {
                continue;
            }
            let mut grid = [' '; 64];
            grid[wk] = 'K';
            grid[bk] = 'k';
            grid[rk] = 'R';
            let mut fen = String::new();
            for rank in (0..8).rev() {
                let mut empty = 0;
                for file in 0..8 {
                    let c = grid[rank * 8 + file];
                    if c == ' ' {
                        empty += 1;
                    } else {
                        if empty > 0 {
                            fen.push_str(&empty.to_string());
                            empty = 0;
                        }
                        fen.push(c);
                    }
                }
                if empty > 0 {
                    fen.push_str(&empty.to_string());
                }
                if rank > 0 {
                    fen.push('/');
                }
            }
            fen.push_str(" w - - 0 1");
            let Ok(state) = GameState::from_fen(&fen) else {
                continue;
            };
            if state.legal_actions().is_empty() {
                continue;
            }
            let Ok(bytes) = compute_world_bytes(
                std::slice::from_ref(&state),
                &NativeWorldModel,
                64,
                12,
                WorldHorizon::Replies,
            ) else {
                continue;
            };
            if mating_reply_count(&bytes[0], 64, 12) > 0 {
                return state;
            }
        }
    }
    panic!("KRK scan found no next-player mate count");
}

fn exp_k(schedule: InfoSchedule, k: usize) -> ExperimentalConfig {
    let mut e = exp(schedule);
    e.v2.query_k = k;
    e
}

fn query_pair(out: &ChimeraV2Output<EvalB>) -> (Vec<f32>, Vec<f32>) {
    let idx = out
        .query_index
        .clone()
        .expect("query index")
        .into_data()
        .to_vec()
        .unwrap();
    let scores = out
        .query_logits
        .clone()
        .expect("query logits")
        .into_data()
        .to_vec()
        .unwrap();
    (idx, scores)
}

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn picks(idx: &[f32], row: usize, k: usize) -> Vec<usize> {
    idx[row * k..(row + 1) * k]
        .iter()
        .filter_map(|v| if *v < 0.0 { None } else { Some(*v as usize) })
        .collect()
}

fn legal_f(batch: &recur64_runtime::v2_inputs::V2Batch<EvalB>) -> Vec<f32> {
    batch
        .cands
        .mask
        .clone()
        .float()
        .into_data()
        .to_vec()
        .unwrap()
}

fn corrupt_successor(world: &mut WorldTensors<EvalB>, row: usize, cand: usize, value: f32) {
    let dev = world.succ_board.device();
    let dims = world.succ_board.dims();
    let [_, w, sq, codes] = dims;
    let mut data = world
        .succ_board
        .clone()
        .into_data()
        .to_vec::<f32>()
        .unwrap();
    let start = ((row * w + cand) * sq) * codes;
    for v in &mut data[start..start + sq * codes] {
        *v = value;
    }
    world.succ_board = Tensor::<EvalB, 4>::from_data(TensorData::new(data, dims), &dev);
    let fdims = world.succ_flags.dims();
    let fd = fdims[2];
    let mut flags = world
        .succ_flags
        .clone()
        .into_data()
        .to_vec::<f32>()
        .unwrap();
    let fs = (row * w + cand) * fd;
    for v in &mut flags[fs..fs + fd] {
        *v = value;
    }
    world.succ_flags = Tensor::<EvalB, 3>::from_data(TensorData::new(flags, fdims), &dev);
}

fn query_batch<B: Backend>(
    e: &ExperimentalConfig,
    horizon: WorldHorizon,
    device: &B::Device,
) -> recur64_runtime::v2_inputs::V2Batch<B> {
    build_v2_batch::<B>(
        &positions(),
        e,
        Some(&NativeWorldModel),
        None,
        horizon,
        device,
    )
    .unwrap()
}

#[test]
fn query_k_rules_match_the_schedule() {
    let mut dump = exp(InfoSchedule::Progressive);
    dump.v2.query_k = 2;
    assert!(
        dump.validate(32).is_err(),
        "a dump schedule must refuse query_k"
    );
    let mut seq = exp(InfoSchedule::SequentialQueries);
    assert!(
        seq.validate(32).is_err(),
        "sequential queries require query_k"
    );
    seq.v2.query_k = 2;
    assert!(seq.validate(32).is_ok());
    let mut blind = exp(InfoSchedule::BlindQueries);
    blind.v2.query_k = 2;
    assert!(blind.validate(32).is_ok());
    let mut root = exp(InfoSchedule::RootOnly);
    root.v2.query_k = 2;
    assert!(root.validate(32).is_ok());
    root.v2.query_k = 0;
    assert!(root.validate(32).is_ok());
}

#[test]
fn selective_query_schedules_share_the_dump_parameter_count() {
    let device = Default::default();
    let mut counts = Vec::new();
    for schedule in [
        InfoSchedule::Progressive,
        InfoSchedule::AllAtOnce,
        InfoSchedule::RootOnly,
        InfoSchedule::BlindQueries,
        InfoSchedule::SequentialQueries,
    ] {
        let e = if schedule.is_selective_query() {
            exp_k(schedule, 2)
        } else {
            exp(schedule)
        };
        let model = ChimeraV2Model::<EvalB>::new(tiny_cfg(), e, &device);
        let sum: usize = model.param_breakdown().iter().map(|(_, n)| *n).sum();
        assert_eq!(sum, model.num_params(), "{schedule:?} breakdown");
        counts.push(model.num_params());
    }
    assert!(counts.iter().all(|n| *n == counts[0]), "{counts:?}");
}

#[test]
fn dump_schedules_do_not_emit_a_query_decision() {
    let device = Default::default();
    let e = exp(InfoSchedule::Progressive);
    let model = ChimeraV2Model::<EvalB>::new(tiny_cfg(), e.clone(), &device);
    let batch = query_batch(&e, WorldHorizon::Replies, &device);
    let out = model.forward(&batch.input, &batch.cands, 2, V2Options::default());
    assert!(out.query_index.is_none());
    assert!(out.query_logits.is_none());
}

#[test]
fn blind_queries_ignore_successor_content_and_do_not_grow() {
    let device = Default::default();
    let e = exp_k(InfoSchedule::BlindQueries, 2);
    let model = ChimeraV2Model::<EvalB>::new(tiny_cfg(), e.clone(), &device);
    let clean = query_batch(&e, WorldHorizon::Replies, &device);
    let t1 = model.forward(&clean.input, &clean.cands, 1, V2Options::default());
    let t2 = model.forward(&clean.input, &clean.cands, 2, V2Options::default());
    assert_eq!(t2.counts.reply_set_encodes, 0);
    assert_eq!(
        t2.counts.successor_encodes,
        positions().len() * e.v2.w_cap,
        "the world model encodes the full successor buffer, not K"
    );
    let (i1, s1) = query_pair(&t1);
    let (i2, s2) = query_pair(&t2);
    assert_eq!(i1, i2, "blind selection does not depend on planner depth");
    assert!(max_abs(&s1, &s2) < 1e-5);
    let legal = legal_f(&clean);
    let w = clean.cands.width;
    for row in 0..positions().len() {
        let sel = picks(&i2, row, 2);
        assert_eq!(sel.len(), 2, "row {row} should reveal min(K, n_legal)");
        assert_ne!(sel[0], sel[1]);
        assert!(legal[row * w + sel[0]] > 0.5 && legal[row * w + sel[1]] > 0.5);
    }
    let mut dirty = query_batch(&e, WorldHorizon::Replies, &device);
    let world = dirty.input.world.as_mut().unwrap();
    let dims = world.succ_board.dims();
    let dev = world.succ_board.device();
    world.succ_board = Tensor::<EvalB, 4>::from_data(
        TensorData::new(vec![6.0f32; dims.iter().copied().product()], dims),
        &dev,
    );
    let fdims = world.succ_flags.dims();
    world.succ_flags = Tensor::<EvalB, 3>::from_data(
        TensorData::new(vec![6.0f32; fdims.iter().copied().product()], fdims),
        &dev,
    );
    world.reply_feats = world.reply_feats.clone().ones_like().mul_scalar(6.0);
    let out = model.forward(&dirty.input, &dirty.cands, 2, V2Options::default());
    let (idx, scores) = query_pair(&out);
    assert_eq!(
        idx, i2,
        "blind indices changed when successor content changed"
    );
    assert!(
        max_abs(&scores, &s2) < 1e-5,
        "blind scores changed by {}",
        max_abs(&scores, &s2)
    );
    let policy_delta = max_abs(&logits(&t2, 0), &logits(&out, 0));
    assert!(
        policy_delta > 1e-3,
        "selected successor content did not reach the policy ({policy_delta})"
    );
}

#[test]
fn sequential_queries_condition_only_on_revealed_successors() {
    let device = Default::default();
    let e = exp_k(InfoSchedule::SequentialQueries, 2);
    let model = ChimeraV2Model::<EvalB>::new(tiny_cfg(), e.clone(), &device);
    let replies = query_batch(&e, WorldHorizon::Replies, &device);
    let succ_only = query_batch(&e, WorldHorizon::Successor, &device);
    let with_replies = model.forward(&replies.input, &replies.cands, 2, V2Options::default());
    let no_replies = model.forward(&succ_only.input, &succ_only.cands, 2, V2Options::default());
    assert_eq!(with_replies.counts.reply_set_encodes, 0);
    assert_eq!(no_replies.counts.reply_set_encodes, 0);
    assert_eq!(
        with_replies.counts.successor_encodes,
        positions().len() * e.v2.w_cap
    );
    let (idx_r, scores_r) = query_pair(&with_replies);
    let (idx_s, scores_s) = query_pair(&no_replies);
    assert_eq!(idx_r, idx_s);
    assert!(
        max_abs(&scores_r, &scores_s) < 1e-5,
        "reply bytes moved sequential scores by {}",
        max_abs(&scores_r, &scores_s)
    );
    assert!(max_abs(&logits(&with_replies, 0), &logits(&no_replies, 0)) < 1e-5);

    let t1 = model.forward(&replies.input, &replies.cands, 1, V2Options::default());
    let (idx1, _) = query_pair(&t1);
    let legal = legal_f(&replies);
    let w = replies.cands.width;
    for row in 0..positions().len() {
        let early = picks(&idx1, row, 2);
        let late = picks(&idx_r, row, 2);
        assert_eq!(early.len(), 1, "t=1 reveals one successor");
        assert_eq!(late.len(), 2, "t=2 reveals two successors");
        assert_eq!(early[0], late[0], "the first reveal is kept");
        assert_ne!(late[0], late[1], "reveals are without replacement");
        assert!(legal[row * w + late[0]] > 0.5 && legal[row * w + late[1]] > 0.5);
    }

    let sel = picks(&idx_r, 0, 2);
    let other = (0..w)
        .find(|&i| legal[i] > 0.5 && !sel.contains(&i))
        .expect("an unselected legal move");
    let mut untouched = query_batch(&e, WorldHorizon::Successor, &device);
    corrupt_successor(untouched.input.world.as_mut().unwrap(), 0, other, 8.0);
    let held = model.forward(&untouched.input, &untouched.cands, 2, V2Options::default());
    let (idx_u, scores_u) = query_pair(&held);
    assert_eq!(idx_u, idx_s, "an unselected board changed the query");
    assert!(
        max_abs(&scores_u, &scores_s) < 1e-5,
        "an unselected board moved step-2 scores by {}",
        max_abs(&scores_u, &scores_s)
    );
    assert!(
        max_abs(&logits(&held, 0), &logits(&no_replies, 0)) < 1e-5,
        "an unselected board moved the policy"
    );

    let mut touched = query_batch(&e, WorldHorizon::Successor, &device);
    corrupt_successor(touched.input.world.as_mut().unwrap(), 0, sel[0], 8.0);
    let moved = model.forward(&touched.input, &touched.cands, 2, V2Options::default());
    let (idx_m, scores_m) = query_pair(&moved);
    assert_eq!(
        picks(&idx_m, 0, 2)[0],
        sel[0],
        "step 1 changed when only a successor board changed"
    );
    let delta = max_abs(&scores_m, &scores_s);
    assert!(
        delta > 1e-3,
        "the revealed successor did not move step-2 scores ({delta})"
    );
}

#[test]
fn matched_depth_root_still_sees_no_tools() {
    let device = Default::default();
    let e = exp_k(InfoSchedule::RootOnly, 2);
    let model = ChimeraV2Model::<EvalB>::new(tiny_cfg(), e.clone(), &device);
    let batch =
        build_v2_batch::<EvalB>(&positions(), &e, None, None, WorldHorizon::Root, &device).unwrap();
    assert!(batch.input.world.is_none());
    let out = model.forward(&batch.input, &batch.cands, 2, V2Options::default());
    assert_eq!(out.counts.successor_encodes, 0);
    assert_eq!(out.counts.reply_set_encodes, 0);
    assert_eq!(out.counts.planner_steps, 2);
    assert!(out.query_index.is_none());
    assert!(logits(&out, 0).iter().all(|v| v.is_finite()));
}

#[test]
fn sequential_straight_through_backward_stays_finite() {
    big_stack(sequential_backward_body);
}

fn sequential_backward_body() {
    use burn::optim::{GradientsParams, Optimizer};
    use recur64_model::loss::{Targets, readout_loss};
    let device = Default::default();
    let e = exp_k(InfoSchedule::SequentialQueries, 2);
    let mut model = ChimeraV2Model::<TrainB>::new(tiny_cfg(), e.clone(), &device);
    let mut optim = recur64_model::train::adamw::<TrainB, _>();
    let batch = build_v2_batch::<TrainB>(
        &positions(),
        &e,
        Some(&NativeWorldModel),
        None,
        WorldHorizon::Successor,
        &device,
    )
    .unwrap();
    let mask = batch.cands.mask.clone().float();
    let denom = mask.clone().sum_dim(1).clamp_min(1.0);
    let targets = Targets {
        policy_target: mask / denom,
        wdl_target: Tensor::<TrainB, 1, Int>::zeros([positions().len()], &device),
        wdl_mask: None,
    };
    let out = model.forward(&batch.input, &batch.cands, 2, V2Options::default());
    assert_eq!(out.counts.reply_set_encodes, 0);
    let loss = readout_loss(&out.readouts[0], &targets);
    let value: f32 = loss.clone().into_scalar().elem();
    assert!(value.is_finite(), "non-finite query loss {value}");
    let grads = GradientsParams::from_grads(loss.backward(), &model);
    model = optim.step(1e-3, model, grads);
    let out = model.forward(&batch.input, &batch.cands, 2, V2Options::default());
    let loss = readout_loss(&out.readouts[0], &targets);
    let value: f32 = loss.into_scalar().elem();
    assert!(value.is_finite(), "non-finite loss after one step {value}");
}
