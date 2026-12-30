# Experts fetched ahead by a forecast (2026-12-30): rejected

In a round of a long reply about 35 of the chosen experts are not in VRAM (counted per token). The lanes fetch them when the router has chosen them, and the block waits. The idea: a small matrix on the input of block L names the experts that block L + 1 will choose, and a workgroup that computes nothing copies the missing ones ahead of time.

It works, the replies stay the same, and it does not pay. Even a perfect forecast of the next block would save only 0.28 ms of a round of 8 ms, and a real one costs more than it brings. The code is on branch `parked/expert-forecast`, the raw data in `bench/results/hotpath/fx*.m.*` (this machine only).

## What was built

- **Forecast:** per block a linear map from the expert input of the block before to the router logits (2048 x 256, in BF16 like the routers), fitted by ridge regression on texts that the batched prefill evaluated. The kernel computes it together with the router.
- **Fetching:** one of the two workgroups that read weights ahead copies the experts whose probability passes a threshold into the pass's landing cells. The lanes skip what has already been fetched.

On held-out text, with 30 copies per pass, it finds 50.9% of the missing experts when it was trained on replies of the same kind, and 36.2% when trained on general text. The router of block L + 1 itself, applied one block early, finds 22.6%.

## Whole replies

8 prompts, two repetitions, paired by round against the same build without a forecast (7.972 ms per round, 274.58 tokens/s). The forecast was trained on replies of the same kind.

| threshold | ms per round | 95% interval | fetched per round | of use |
|---|---|---|---|---|
| 0.4 | +0.120 | [+0.086, +0.154] | 18.5 | 7.0 |
| 0.55 | +0.045 | [+0.015, +0.075] | 14.6 | 7.4 |
| 0.7 | +0.021 | [-0.012, +0.053] | 11.4 | 7.3 |

The phases of the experts get faster (gate and up 228 µs per round, down 57 to 83). The others lose more: the matrix costs 41 to 51 µs in the routers' phase, and the blocks' projections wait longer for weights, because the workgroup that copies no longer reads ahead.

## The most a forecast could bring

The same fetching, told by the routes of the same reply, which had been recorded before: nothing to compute and no wrong expert (base 7.985 ms per round).

| known ahead | ms per round | 95% interval | fetched per round |
|---|---|---|---|
| 1 block | -0.276 | [-0.421, -0.130] | 17.1 |
| 2 blocks | -0.487 | [-0.623, -0.351] | 21.0 |
| 4 blocks | -0.528 | [-0.667, -0.390] | 21.6 |

A forecast from one block ahead finds half of these experts at best, needs about 45 µs for its matrix and copies as many wrong ones as right ones. A forecast from two blocks ahead was not trained. Nothing is left of the gain.

A forecast could also tell the streamers which resident experts to read ahead. With the recorded routes that saves 79 µs per pass of 2 tokens and 474 per pass of 4 (`task_shorter_rounds_report.md`); with a forecast of the quality above, 31 µs (± 29) and 19 (± 63). Not worth its cost either.

## What stays

- The first run on the card changed 61 of 72 replies: an expert was fetched that the lanes and the host counted differently, and from then on 16 experts lay in the cells of others. It never was in production, but nothing would have noticed it there. Now the kernel counts the experts it takes for missing, and the host compares the number with the pass's routing record. A difference stops the engine with an error instead of wrong text.
- A test compares every expert in VRAM with the model file after its cells have churned (`cache_miss_lane_bit_exact`).
- The emulator recognises a wave that waits for one of two words, and knows one more instruction.
