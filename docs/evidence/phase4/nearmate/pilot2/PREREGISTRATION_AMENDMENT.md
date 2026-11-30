# Pilot 2 pre-registration amendment — matched update budget

**Written before the recorded rerun:** 2026-11-29  
**Original pre-registration:** `PREREGISTRATION.md` (unchanged).

## Observed issue in the first execution

The first pilot 2 execution used the original reuse-target plan
(`replay_reuse_target = 2.0`). Because the update plan scales with each arm's
new positions, the treatment (shorter games, fewer positions) ran **97**
updates across three cycles, while the control (longer games, more positions)
ran **181**. That is not the intended matched training-example budget.

The self-play data-quality comparison still completed with clean audits and
zero inference errors, but the training volume was not matched. The first
execution is therefore retained as **calibration**, not as the recorded
verdict.

## Amendment

- Add `fixed_updates_per_cycle = 64` to both pilot 2 configs.
- Keep `max_updates = 64`, `train_batch = 16`, `accumulation_steps = 1`, and
  `replay_reuse_target = 2.0` in both arms.
- This forces 64 updates × 16 = **1,024 examples/cycle** in each arm (capped by
  `max_updates`), while leaving the reuse-target health threshold unchanged.
- Rerun both arms with the same seed `20261130`, same frozen reference, same
  start sets, same 3 × 32 games, same 16 simulations, same search/learner
  settings. Only the fixed update budget is added.
- The primary decision rule is unchanged: treatment decisive share and
  stronger-side conversion share each at least **+0.15 absolute** over control,
  with clean audits and zero inference errors.
- The held-out evaluation remains descriptive and non-gating.

The calibration evidence is kept under
`docs/evidence/phase4/nearmate/pilot2/calibration/`; the recorded run uses new
run directories and the fixed update budget. The report will show both, clearly
labelled.
