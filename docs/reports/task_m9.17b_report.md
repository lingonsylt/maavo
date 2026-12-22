# M9.17b: shorter wait before the reply to a follow-up

Follow-up to `task_m9.17a_report.md` (items 1 and 2). 2026-12-22, UD-IQ4_XS, `--wgs 52`, 119 expert slots per layer (desktop setting, monitors connected) unless stated.

## Changes

1. **Chunks are counted from the start of the run** (`MAAVO_PF_RUNGRID`, default 1). Prefill used to end its chunks at absolute multiples of 4096, so a 1,408-token follow-up could become two chunks, and each chunk copies the experts it misses. Chunk ends now sit at `(run start rounded down to 64) + k * 4096`. `prefill_part`, `prefill_piece_len` and the checkpoint rule use the same grid. A checkpoint inside a long follow-up is taken at the first chunk end at or after each multiple of the interval.
2. **Chunks of any size copy their missing experts first** (`prefill_stage_min` 48 to 1). Below 48 tokens the kernels read them over PCIe one by one.

`Prefiller::run`, `Prefiller::cut_base`, `Engine::prefill_part`, `Engine::prefill_piece_len`, `pf_ckpt_due`. No VRAM cost.

## Measurements

**Chunk grid**, code text after 23,808 tokens, 6 interleaved pairs per length, load 2.47 to 2.42 (`bench/results/m9.17/rungrid_ab2.log`; the first run, at load 8.27, is discarded):

| New tokens | Before, median | After, median | Mean difference, 95 % interval |
|---:|---:|---:|---:|
| 1,408 | 565.0 ms | 427.3 ms | -131.52 ms [-147.00, -116.05] |
| 2,816 | 782.5 ms | 694.0 ms | -74.87 ms [-90.41, -59.33] |
| 5,632 | 1385.4 ms | 1322.0 ms | -62.66 ms [-70.35, -54.97] |

This is the position where the old grid cuts. A follow-up that does not cross a multiple of 4096 gains nothing.

**Short follow-ups**, one conversation that starts with 28,332 tokens (mostly code) and 16 different short questions (18 to 23 new tokens), old build against new, two servers each in the order old, new, new, old:

| | Old build | New build |
|---|---:|---:|
| Prefill of a follow-up, lowest / median / highest | 199.764 / 251.072 / 369.9435 ms | 78.868 / 91.93425 / 121.886 ms |

- Mean difference -168.34 ms, 2 standard errors 16.07 ms, 16 turns.
- With 160 slots (`stage_min` 48 against 1, same build): -98.35 ms, standard error 6.54.
- Repeating the same text hides this gain, because the cache has learned it after the first run: that is why the earlier A/B in this task was inconclusive at 28 and 40 tokens.

**Decode and long prompts**, old build against new, 24 greedy requests: decode -0.01 % [-0.64, +0.62], interval 2 standard errors, repeats counted separately. The only prompts whose prefill changed are the two below 48 tokens (39 and 44 tokens: about 563 to 181 ms and 513 to 166 ms). All replies identical to the old build's.

## Several agents on the desktop, and reserving the park pool at start

Replay of 3 agents x 5 turns in desktop mode (`bench/results/m9.17/desktop/`), pool grown on demand against `--park-prealloc`, two servers each, load at most 2.36 in the log:

- Follow-ups with 1,071 to 6,591 new tokens reached the client after 0.690 to 2.546 s. The longest part is the prefill of the new tokens (`prefill` 584 to 2098 ms in the first server).
- Growing the pool cost 14.6 to 154.8 ms on 6 of 15 requests. With the reservation these are 0, and the mean time to the first token is 23.8 ms shorter over the 15 requests.
- **Not adopted.** The reservation pins 2 GiB of RAM from the start (117 ms), also for a single session that never uses it, and the gain is only in the first switches.

## Exactness

- `sched_prefill_part_exact` compares runs cut into pieces with the uncut run (state, checkpoints, last token). Its first starts, 300 and 301, both round down to a multiple of the test's chunk of 256, so they did not exercise the new grid. Starts at 364, at 361 after decoding (really odd) and at 364 after decoding were added after the review.
- The full test suite passes on the final build (21 of 21 ctest entries, run one by one, `bench/results/m9.17/ctest13.log`).
- A run that starts on an **odd** position pairs its tokens from there to its first chunk end. That end moved, so such a follow-up can round differently in the last bits from the build before. This is the same kind of difference as between any two odd starts. The replies in the tests above did not change.

## Side effects

- A follow-up of at most one chunk no longer leaves a checkpoint at a multiple of 4096 inside it, only the one at its end. If a later prompt differs in the middle of it, more is read again.
- With `--concurrent` (not used by `maavo start`), a follow-up that starts on an odd position is not cut inside its first chunk. That chunk now usually reaches a full 4096 tokens, so another request that is writing waits longer; before, it ended at the next multiple of 4096. The longest possible wait is unchanged. Not measured.

## Not tested

- Headless with 178 or more slots. The 160-slot test points the same way.
