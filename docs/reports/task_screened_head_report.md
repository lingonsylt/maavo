# The output head computes only the rows that matter (2026-12-30)

The output matrix is the largest thing a pass reads: 248,320 rows, 417 MB in the regular model, 540 MB in the abliterated one. A sampler with top-k 20 uses 20 of the 248,320 logits. The head now looks for them in a sketch, a copy of the matrix with two bits per weight (131 MiB more VRAM), and computes the real logits only of the rows that can be among the best. Those logits have the same bits as before. Raw data: `bench/results/hotpath/` (D/) and `bench/results/head/` (H/), this machine only.

## Result

Sampled rounds as in production (server defaults, monitors settings), regular model, 8 prompts of 19K to 40K tokens, order A B B A in one lock hold, 1052 paired rounds, all replies token for token the same (`D/stD.*`):

| | before | this change | difference (95% interval) |
|---|---|---|---|
| ms per round | 10.577 | 10.159 | **-0.418 [-0.522, -0.315], -3.95%** |
| tokens/s (two runs each) | 207.34, 206.96 | 216.82, 214.42 | |

The script that paired the rounds first counted the warm-up run of every prompt too. The differences here were computed again without it on 2026-12-30; the tokens/s never included it.

The sketch takes the place of two expert slots per layer, which costs two more misses per round (43.5 instead of 41.5). That is included.

One pass at a depth of 16384 tokens, all experts resident, both heads in one process on the same kernels (`D/ab3_sh1.log`, abliterated `D/ab3_sha.log`):

| tokens per pass | full head, µs | screened: bounds + best rows, µs | pass, difference |
|---|---|---|---|
| 1 | 734 | 234 + 18 | -0.481 ± 0.003 ms |
| 2 | 773 | 242 + 28 | -0.499 ± 0.005 ms |
| 3 | 844 | 255 + 39 | -0.550 ± 0.006 ms |
| 4 | 1094 | 259 + 55 | -0.780 ± 0.010 ms |
| 2, abliterated | 932 | 244 + 27 | -0.692 ± 0.056 ms |
| 4, abliterated | 974 | 260 + 48 | -0.604 ± 0.203 ms |

## How it works

- **Sketch** (`src/engine/head_sketch.*`). Four levels per weight, one step for 64 weights, one unit per row, and for every row the root mean square error. The engine makes it from the model file when it opens (0.2 s). The unit is chosen so that a row and its sketch have the right scalar product. The one with the smallest error would make every estimate of a large logit too low.
- **Bounds** (`phase_screen` in `decode_head.h`). An estimate of every logit, and a bound: the estimate plus 7 standard deviations of its error.
- **Best rows** (`phase_exact`). Every wave names the row with the best estimate among its own; the logits of these 416 rows are computed. The 20th best of them is a floor that the 20 best logits of the matrix reach. Then the logits of all rows whose bound reaches the floor are computed, with the arithmetic of the full head.
- What the sampler sees: exact logits for every row that can matter, and for the others a value below the floor.

The full head stays for everything that needs all logits: penalties, top-k off or above 48, and callers that copy the logits to the host. `Engine::eval_window_keep` takes the sampling parameters for this reason, and a draw that would need more than the pass has kept is refused.

## Can it miss a row?

In principle. The bound is statistical: the error of an estimate is a sum of 2048 rounding errors, each times an activation. For the 20 best rows of 1536 positions (30,720 samples) it had a mean of -0.21, a standard deviation of 1.08 and a largest value of 4.36, in units of what independent errors would give (`H/fmt3_gen.log`). At 7 the chance to lose a row near rank 20 is of the order of 1e-10 per token [estimate from that distribution]. The sampler would then draw from 19 candidates.

## Checks

- `window_screened_head` runs 241 positions with both heads from the same state, for passes of 1 to 4 tokens and top-k 1, 5, 20 and 48: the best logits have the same bits, all others are lower, no bound is below its logit, argmax and draws are the same. The screened head computed 1100 to 3112 of the 248,320 logits per position.
- `window_head_sketch` compares the sketch with its definition.
- `window_ms_exact_quick` draws from passes over four sessions with and without a penalty.
- The other tests that sample (`spec_`, `specsmp_`, `sched_`, `gated_sessions_`) run on the screened head by default.
- ctest on the final build: all 24 entries passed. `gpu_spec` (606 s) and `gpu_spec_sampling` (667 s) ran last, on 2026-12-30.

Not run: timing with 60 workgroups, server-level timing with the abliterated model.

## Tried and dropped (H/)

- One bit per weight, or one and two bits mixed by row: too many rows left.
- A step per 32 or 16 weights, clipping the largest weights, sorting or normalizing columns: no gain that pays for the bytes.
