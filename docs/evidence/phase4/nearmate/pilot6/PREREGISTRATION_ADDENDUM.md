# F10 low-dose scaling addendum — pre-registration

**Written before the run:** 2026-11-30
**Parent:** `PREREGISTRATION.md` (six-arm F10 LR/dose sweep).

## Sweep outcome

The six-arm sweep used 3 cycles x 32 games and 8/16 updates/cycle. Validation
against the F10 reference (20/120):

| LR | updates | validation |
|---|---:|---:|
| 3e-5 | 8 | **21/120** |
| 3e-5 | 16 | 16/120 |
| 7.5e-5 | 8 | 16/120 |
| 7.5e-5 | 16 | 11/120 |
| 1.5e-4 | 8 | 16/120 |
| 1.5e-4 | 16 | 14/120 |

Only **LR 3e-5, 8 updates/cycle** exceeded the reference on validation (by one
game). Its 128 final test was **31/128** vs reference **32/128** — preserved,
not improved. High LR or higher dose degraded.

## Scaling run

Scale exactly the safe recipe to the full curriculum:

- LR 3e-5; max 8 updates/cycle.
- 8 cycles x 64 games.
- Stages 3/3/2: 134 mate-in-1, 314 mate-in-3, 345 all.
- F10 reference generates all self-play; candidate only trains.
- Validation 120; final test 128; same split and seed family as pilot 5/6.
- Per-cycle candidates saved.

## Decision

1. Evaluate the final candidate on validation (120, 16 sims).
2. If validation ≤ 20/120 (F10 reference), **stop**: the safe recipe does not
   scale; no final test.
3. If validation > 20/120, run the 128 final test:
   - **GO** if final ≥ 42/128 (F10 reference + 10 points).
   - **PARTIAL** if final ≥ 32/128 (preserved) but < 42.
   - **NO-GO** if final < 32/128.
4. No strength/Elo claim.

If this fails, the near-mate training line is closed: the data is useful, but
the current learner/recipe cannot beat the reference.
