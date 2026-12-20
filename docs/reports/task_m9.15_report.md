# M9.15 — parallel selection of a sampler workgroup

The previous distribution draw summed up to 64 slice masses serially and searched those masses a second time for the owner. Every workgroup now assigns a wave to each distribution. A lane handles two adjacent slices in token order. The wave prefix scan yields the row total and this group's half-open interval. Only the group containing the draw walks its local tokens. Residual sampling uses the same scan over the full grid, including groups unused by the target rows. A zero-mass ordinary row retains the last group's argmax fallback. The residual-empty flag and fallback are unchanged.

The former 320-element shared table of 64-bit masses becomes two bounds. The kernel retains the existing grid barriers and RNG indices. The seven-workgroup regression covers an empty middle slice, odd group counts, a bonus token and a residual owned by a group outside the two rows.

## Isolated measurements

Local evidence under `bench/results/m9.15/`. The five focused GPU checks passed in `check.log`, including 960 single draws, 150 batched draws, 150 verification rounds and the boundary tests. The paired sampler driver ran eight alternating process pairs against M9.14 under one GPU lock. Start load 0.73, MemAvailable 28777924 kB. No competing jobs observed. Logs, observations and arm hashes accompany `interval/summary.json`.

| T=0.7, top-k 20, top-p 0.95 | Mean B − A in µs | Paired 95% t interval |
|---|---:|---|
| Plain draw | -2.150000000000013 | [-3.647092235206081, -0.6529077647939447] |
| Synchronous draft | -1.8499999999999988 | [-2.7928272688719655, -0.9071727311280321] |
| Two-draft verification | -2.399999999999997 | [-3.699213378081405, -1.1007866219185884] |

Twelve of fifteen cases improved and two were unresolved. The isolated greedy draft with a repeat penalty regressed by 0.9124999999999996 µs, 95% t interval [0.024851081721756096, 1.8001489182782433]. Greedy verification with the same penalty improved by 3.350000000000005 µs. This timing harness synchronizes after each draft and also runs a CPU reference between iterations.
