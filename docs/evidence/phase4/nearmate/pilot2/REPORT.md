# Larger near-mate reverse-curriculum pilot (pilot 2) — result

**Date:** 2026-11-29  
**Status:** bounded data-quality + held-out screening pilot. Not a strength evaluation.  
**Pre-registration:** `PREREGISTRATION.md`; methodological amendment:
`PREREGISTRATION_AMENDMENT.md`.  
**Recorded run revision:** `6deb893cb0bb19b35698b2436fe3a23011d1ff17` (clean).

## Verdict

- **Primary data-quality screen: GO for a larger training run.**
  Treatment **31/96** decisive (all stronger-side wins) versus matched control
  **0/96**; both decisive and conversion shares are **+0.32292 absolute**
  (required +0.15), with clean audits and zero inference errors.
- **Held-out conversion: no evidence of improvement.** On the 16 held-out
  near-mate positions, the treatment candidate delivered **2/16**, the control
  candidate **3/16**, and the shared reference **2/16**. This is descriptive and
  small, but it means the GO is for **more data/experiment**, not a claim that
  training on this set improves conversion.

## Design

The first pilot used the D51 random generator as control, which included both
sides to move. Pilot 2 removes that confound: both arms use fixed `start_fens`
sets of 48 positions (24 KQvK + 24 KRvK), strong side to move, and the same
frozen step-0 Micro reference. The only difference is the start set:

- **Treatment:** the 48 exactly verified near-mate train FENs (mate ≤7 plies).
- **Control:** 48 uniform random legal KQ/KR positions with the strong side to
  move, explicitly **not** forced mates within 7 plies
  (`nearmate_random_control_v1`, seed `20261130`).

Both arms: seed `20261130`, 16 simulations/move, `c_puct = 1.0`, argmax from
ply 0, root Dirichlet noise 0, solver off, 64-ply cap, 3 cycles × 32 games
(8 concurrent), 64 updates/cycle, train batch 16, effective batch 16,
`fixed_updates_per_cycle = 64` (1,024 examples/cycle), `replay_reuse_target =
2.0`, Micro width 192, head v2, reference `7556657b...`.

The fixed update budget was added after a calibration execution where the
reuse-target plan produced 97 treatment updates versus 181 control updates.
The calibration is retained under `calibration/`; the recorded rerun uses 64
updates/cycle in both arms (192 total each).

## Results (recorded run)

| metric | treatment (verified near-mate) | control (random strong-side) |
|---|---:|---:|
| games | 96 | 96 |
| positions | 770 | 1,467 |
| decisive | **31** | **0** |
| stronger-side wins | **31** | **0** |
| weaker-side wins | 0 | 0 |
| draws | 65 | 96 |
| truncated | 0 | 0 |
| decisive share | **0.32292** | **0.00000** |
| conversion share | **0.32292** | **0.00000** |
| draw share | 0.67708 | 1.00000 |
| checkmates | 31 | 0 |
| insufficient material | 25 | 15 |
| threefold repetition | 40 | 81 |
| mean game plies | 8.02 | 15.28 |
| completed updates | 192 | 192 |
| inference submitted/completed/errors | 11,628 / 11,628 / 0 | 22,998 / 22,998 / 0 |
| replay audit | clean (96 games) | clean (96 games) |
| wall time | 238.5 s | 295.6 s |

Per cycle:

| run | cycle | games | positions | decisive | draws | stronger wins | checkmates | insufficient | threefold | mean plies | updates | loss first→last | reuse |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| treatment | 0 | 32 | 246 | 11 | 21 | 11 | 11 | 9 | 12 | 7.69 | 64 | 3.483→1.964 | 4.16 |
| treatment | 1 | 32 | 197 | 13 | 19 | 13 | 13 | 8 | 11 | 6.16 | 64 | 2.272→2.327 | 5.20 |
| treatment | 2 | 32 | 327 | 7 | 25 | 7 | 7 | 8 | 17 | 10.22 | 64 | 2.114→2.573 | 3.13 |
| control | 0 | 32 | 420 | 0 | 32 | 0 | 0 | 9 | 23 | 13.13 | 64 | 3.064→2.330 | 2.44 |
| control | 1 | 32 | 517 | 0 | 32 | 0 | 0 | 4 | 28 | 16.16 | 64 | 2.535→2.128 | 1.98 |
| control | 2 | 32 | 530 | 0 | 32 | 0 | 0 | 2 | 30 | 16.56 | 64 | 1.863→2.211 | 1.93 |

Every draw in both arms was a failed conversion according to `draw-report`
(the side with the major piece did not convert). The treatment won 31 games
and lost none; all wins were by the stronger side.

## Pre-registered decision

| criterion | treatment | control | difference | required | result |
|---|---:|---:|---:|---:|---|
| decisive share | 0.32292 | 0.0 | +0.32292 | +0.15 | passes |
| stronger-side conversion share | 0.32292 | 0.0 | +0.32292 | +0.15 | passes |
| audit clean / zero inference errors | yes | yes | — | required | passes |

**GO for a larger training run** under the pre-registered data-quality rule.

## Held-out evaluation

After the recorded runs, the last candidates and the shared reference were
evaluated on the 16 held-out near-mate positions with the existing PUCT
(16 sims, temperature 0, argmax from ply 0, solver off, 32-ply cap):

| checkpoint | model id | step | delivered / 16 | within verified bound | draws | truncated | seconds |
|---|---|---:|---:|---:|---:|---:|---:|
| treatment candidate | `78527233...` | 192 | **2** | 2 | 14 | 0 | 12.0 |
| control candidate | `8dd7136d...` | 192 | **3** | 2 | 12 | 1 | 15.6 |
| shared reference | `7556657b...` | 0 | **2** | 2 | 14 | 0 | 12.2 |

- The treatment candidate delivered one KQ mate-in-1 and one KR mate-in-1.
- The control candidate delivered one KQ mate-in-1, one KR mate-in-1 and one
  KR mate-in-3.
- The reference delivered one KQ and one KR mate-in-1.
- No candidate converted a held-out mate-in-5 or mate-in-7.
- The treatment candidate did **not** beat the control or reference on the
  held-out set. The difference is 2 vs 3 vs 2 on 16 positions and is not a
  strength result either way.

## Reading

1. **The data-quality result is strong and now less confounded.** With material,
   family balance and side to move matched, verified near-mate starts produced
   31/96 decisive games while the random strong-side control produced 0/96.
   The first pilot's 11/32 vs 0/32 result reproduces at a larger sample
   (31/96 = 0.323 vs pilot 1's 11/32 = 0.344).
2. **The control is now matched in side-to-move and examples consumed.** Both
   arms ran 192 updates (64/cycle, 1,024 examples/cycle). The treatment reused
   its smaller position set 3.1-5.2×; the control reused its larger set
   1.9-2.4×. Both were above the 0.8× reuse-target health line; neither was
   flagged `unhealthy`.
3. **Longer control games did not create labels.** The control generated
   almost twice as many positions (1,467 vs 770) and still produced zero
   decisive games; all 96 were failed conversions. More data alone did not
   help a weak converter.
4. **Held-out transfer is not demonstrated.** The near-mate training data
   improved the *self-play label mix*, but the resulting candidate did not
   deliver more held-out near-mates at 16 sims. This is the key limitation and
   the reason the next step is a larger, properly powered experiment rather
   than a strength claim.
5. **No promotion occurred.** All cycles were held because the Micro arena was
   uninformative. `trainer_policy = continuous` kept the learner state, but
   self-play still used the frozen reference. The held-out candidates are the
   last trained checkpoints, not promoted players.

## Calibration note

The first pilot 2 execution (commit `0b1cea0`, `calibration/`) produced the
same self-play metrics — 31/96 vs 0/96 — but 97 vs 181 updates because the
reuse-target plan scaled with each arm's position count. The amendment added
`fixed_updates_per_cycle = 64` and forced the recorded rerun to 192 updates per
arm. The calibration is kept for transparency; it is not the recorded verdict.
The self-play outcome metrics are identical between calibration and recorded
run, as expected from the same reference, starts, seed and search.

## Limitations

- 96 games per arm, Micro width 192, 16 sims, CPU. This is not comparable to
  the F10 64-sim Windows Phase 4 runs.
- The control is uniform random and not matched on king geometry; the
  treatment is edge-biased near-mate. The near-mate property and geometry
  differ, even though material, family and side to move match.
- The held-out set is 16 positions; it can detect only a large difference and
  cannot support a strength claim.
- No promotion; the arena is uninformative. Training only affected the
  candidate checkpoints, not self-play.
- The treatment repeats its smaller position set more than the control; matched
  examples do not mean matched unique data.
- Training loss is reported but was not part of the pre-registered decision.

## Next recommended experiment

1. **A larger, properly powered training/evaluation run** with more unique
   near-mate positions (e.g., 128-256 per family), a matched strong-side random
   control, fixed examples/cycle, and a held-out suite of at least 64 positions
   per family. Use a larger model or more simulations if the Micro/16-sim
   converter cannot deliver the held-out mates.
2. **Evaluate conversion, not just self-play labels.** The next gate should be
   held-out conversion of the candidate versus the reference/control at matched
   search. The current 2/3/2 result is not enough.
3. **Keep the data-quality screen as a prerequisite, not a result.** The GO is
   for data generation; it does not establish that training improves play.
4. **If an F10 checkpoint is available,** run the same treatment/control at
   matched 64 simulations and use the F10 model. Do not compare Micro 16-sim
   numbers to the Windows F10 evidence.

## Reproducibility

- Pre-registration and amendment: `PREREGISTRATION.md`,
  `PREREGISTRATION_AMENDMENT.md`.
- Configs: `configs/experiments/nearmate-pilot2-treat.toml`,
  `configs/experiments/nearmate-pilot2-control.toml`.
- Control set: `control-set/control-positions.jsonl`, `summary.json`,
  `audit-control.json`; independent audit script `audit_control.py`.
- Start audit: `start-audit.json` (48 train-only treatment FENs; 48 control
  FENs, 0 overlap with treatment/held-out; 24/24 each; fixed updates 64).
- Recorded evidence: `treat/` and `control/` (pilot, cycles, identity,
  metadata, resolved config, lineage, replay identity/manifest, replay audit,
  draw reports, console logs).
- Held-out evidence: `heldout/{treat-candidate,control-candidate,reference}.json`
  and logs.
- Calibration evidence: `calibration/`.
- Replay shards and checkpoints remain under the gitignored `runs/` tree; they
  are reproducible from the configs, seed and frozen reference.
