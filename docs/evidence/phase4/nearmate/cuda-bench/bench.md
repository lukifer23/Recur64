# Recur64 bench: micro

- recur64 0.1.0 | burn 0.21.0 | fp32 | device cuda (Burn 0.21.0) | synchronized true
- unique params: 1352032 | unique blocks: 4

- cuda (Burn 0.21.0), fp32 precision.
- Cold = first invocation; warm = mean of steady-state iterations.
- Not chess learning; synthetic fixtures only.
- Device synchronized around each timed region.

| kind | batch | R | blocks | cold ms | warm ms | ex/s | finite |
|---|---:|---:|---:|---:|---:|---:|:--:|
| inference | 1 | 1 | 4 | 2702.84 | 1.60 | 624.4 | true |
| inference | 16 | 1 | 4 | 1982.73 | 4.83 | 3311.1 | true |
