# Near-mate curriculum feasibility — nearmate_feasibility_v1

Data-quality experiment only. No training, no strength claim, no tablebase or engine labels.

## Identity
- generator: `edge_biased_v1`
- verifier: `exhaustive_minimax_v1`
- split: `sha256_d4_color_v1`
- seed: `20261129`
- max mate bound: 7 plies
- families: KQvK, KRvK
- rules/action/observation: 1/1/1

## Per-family result
| family | attempts | legal | accepted | acceptance | verified/legal | train | held-out | stopped by | depth histogram (plies:count) | nodes | seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| KQvK | 37 | 37 | 32 | 0.8649 | 0.8649 | 24 | 8 | TargetReached | 1:8, 3:9, 5:4, 7:11 | 3646961 | 0.59 |
| KRvK | 64 | 64 | 32 | 0.5000 | 0.5000 | 24 | 8 | TargetReached | 1:10, 3:11, 5:6, 7:5 | 302476 | 0.52 |

## Totals
- positions: 64 (train 48, held-out 16)
- attempts: 101
- verification nodes: 3949437
- family generation wall time: 1.11s
- uniform-probe wall time: 7.91s
- depth histogram: 1:18, 3:20, 5:10, 7:16

## Uniform-placement prevalence probe (secondary)
| family | requested | attempts | legal | verified | prevalence | prevalence/legal | depth | stopped by | seconds |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| KQvK | 200 | 200 | 121 | 27 | 0.135000 | 0.223140 | 1:2, 5:6, 7:19 | AttemptsCompleted | 6.15 |
| KRvK | 200 | 200 | 137 | 14 | 0.070000 | 0.102190 | 1:1, 3:8, 5:5 | AttemptsCompleted | 1.76 |

## Process / machine
- wall: 9.02s
- CPU: user=Some(8.98)s system=Some(0.0)s cores=Some(0.9956114369189238)
- peak RSS: Some(9008) kB, current RSS: Some(9008) kB
- host: linux x86_64; CPU Some("AMD Ryzen 5 7535HS with Radeon Graphics"); threads Some(12); RAM Some(32025788) kB
- toolchain: rustc Some("rustc 1.97.1 (8bab26f4f 2026-07-14)"), cargo Some("cargo 1.97.1 (c980f4866 2026-06-30)")
- git: Some("8dbc5727ad0a22cb02bb918e2f26febac16f1534") branch Some("experiment/nearmate-feasibility") dirty Some(false)

## Method notes
- The proposal is edge-biased (`edge_biased_v1`), so the acceptance rate is a property of the proposal, not a uniform prevalence estimate.
- Every accepted position was checked by exact adversarial minimax (`exhaustive_minimax_v1`) up to 7 plies; stalemate and every draw fail.
- Canonical keys are the minimum over the 8 board symmetries after mapping the strong side to White; split ranks are SHA-256 based, so symmetry equivalents cannot cross the split.
- The held-out set is `round(n * heldout_fraction)` = the lowest split ranks; train is the remainder.

## Positions
`positions.jsonl` contains every accepted position with family, FEN, side to move, mate bound, canonical key, split rank, split and verification nodes. Total points: 64.
