# V666 partial — stopped after one recurrent cycle

**Status: STOPPED BY DECISION. The pre-registered 192-game gate was not run.**

Measured on this RTX 2050, binary git `d22783d`, CUDA FP32 with fusion and
autotune. The one-pass seed-1 arm finished its six cycles. The recurrent
seed-1 arm finished cycle 0. The driver was then stopped, before recurrent
cycle 1, before seed 2, and before either confirmation arena.

The checker that wraps the pilot failed on Windows PowerShell 5.1 after the
one-pass arm (`[System.Double]` has no `IsFinite`). The arm's report was
already on disk. The fixed check accepted it: 6 cycles, peak 1,971 MB,
finite losses, update cap not bound. That failure did not change a weight.

## Chess

Score is the adjudicated arena against the frozen reference. Draws count as
one half. Each cell is 32 games. The interval is the Wald interval written
in the cycle report.

| arm | cycle | updates at end | score | 95% interval |
|---|---|---|---|---|
| one pass | 0 | 102 | 0.500 | 0.341 to 0.659 |
| one pass | 1 | 194 | 0.594 | 0.445 to 0.743 |
| one pass | 2 | 313 | 0.562 | 0.418 to 0.707 |
| one pass | 3 | 400 | 0.703 | 0.565 to 0.841 |
| one pass | 4 | 485 | 0.812 | 0.707 to 0.918 |
| one pass | 5 | 604 | 0.625 | 0.493 to 0.757 |
| recurrent, R=4 | 0 | 76 | 0.516 | 0.360 to 0.671 |

The one-pass arm's last interval includes one half. The recurrent arm's only
interval includes one half. Neither finished measurement shows a chess
result above or below the reference.

## Value loss

Uniform guess is about 1.099. First update to last update of the cycle:

- One pass, cycle 0: 1.099 to 0.862, 102 updates, 6,498 trainable positions.
- One pass, cycle 5: 0.781 to 0.706, trainer step 604 of a planned 800.
- Recurrent, cycle 0: 1.099 to 0.958, 76 updates, 4,835 trainable positions.
  Gradient norm 1.39. Draw share 0.16. One truncated game.

The recurrent value head moved less in its first cycle than the one-pass
head did in its first cycle. Both ended under 1.099. This is not the gate.

## Cost of the cycle that was kept

Recurrent cycle 0 took 1,344 seconds: collect 529, train 122, eval 692.
Train peak 1,927 MB. Eval peak 2,119 MB. Both under the 3,072 MB stop.

## What was not run

Seed 2. Recurrent cycles 1 through 5. Both 192-game confirmation arenas.
No learning rate was changed. No third arm was added.

Logs and reports: `runs/v666/`. Checkpoints stayed on this machine and are
not in git.
