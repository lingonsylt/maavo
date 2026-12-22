# M7.21b: draft length and expert refill in desktop mode

Follow-up to `task_m7.21a_report.md`. 2026-12-22, UD-IQ4_XS, desktop setting (`--cache-reserve 5120 --wgs 52`), 256 tokens per reply unless stated. Every arm has two servers in the order A, B, B, A (or A, B, C, C, B, A). Intervals are 95 % t intervals over prompts (the two runs of a prompt are averaged first) or over seeds. A first version of this report counted the two runs of a prompt as independent, which made the intervals too narrow; an independent review found it.

## Accepted: the adaptive draft length uses the cost table

Today's controller times each draft length once, in the slow first rounds after prefill, and rarely corrects it. Two prompts therefore lost 5 to 7 %, by accident of timing. The server now uses the cost table of M9.5b (`--spec-static-cost` had it as an option).

| Workload | Table against measured times |
|---|---:|
| Greedy, 12 prompts, each twice | +1.31 % [-0.45, +3.07]; best +6.7 %, worst -1.5 % |
| T=1, 9 prompts x 4 seeds | +1.30 % [-1.90, +4.50] |
| T=1, agent replay of 12 turns, 6 seeds | +1.49 % (+1.55 tok/s [-2.22, +5.32]) |

- The preset limit was 3 % on `math_1`: 124.18 to 128.33 and 124.16 to 128.12 tok/s, so it is met.
- **All three intervals include zero, so a general speed gain is not proven.** The change is accepted because no test shows a loss, all three point the same way, and the draft length no longer depends on the clock: 36 of 36 sampled replies were the same in both runs, against 32 of 36.
- `--spec-static-cost` used to do two things. It keeps the second: a sampled request then never shares its passes, which costs speed when several requests run. The new default does not do that.
- `--spec-clock-cost` brings the old behaviour back.
- **Not tested:** headless. The only headless comparison (M9.5b) leaned the other way (-1.35 %) but ran above the load limit.

## Rejected

| Idea | Result |
|---|---|
| Allow 256 refills at once instead of 64 | Not built. 4 refills dropped in 243 passes at 16,384 tokens, so there is nothing to win while decoding |
| After prefill, refill the borrowed slots by current score instead of restoring the old contents | Short prompts +0.37 % [-0.23, +0.97]; all three long prompts slower, -3.81 % on average [-8.62, +1.00] (table controller in both arms). Removed: no gain shown |
| The same, with the last 512 prompt tokens instead of 128 | Long prompts were slower still (up to -8.9 % on one), with the old controller. Removed |

| Copy missing experts to VRAM while the hits compute (M7.21a item 4) | Not built. The two expert phases take 4552.2 us per N=3 pass at 119 slots and 3990.0 at 160, a difference of 562.2 us; the preset limit was 2 ms (`bench/results/m7.21c/phase_*.log`). This replay misses 5.5 experts per token, real desktop use about 27 selections (M7.21a), so the limit may be too strict here. The change is risky either way: it touches the persistent kernel |
| UD-IQ3_XXS as a faster desktop setup | See below |

The first 25 rounds after a prompt did become faster on most short prompts, but not enough to show in the whole reply.

## UD-IQ3_XXS on the desktop

Same 12 prompts twice, two servers each, order IQ4, IQ3, IQ3, IQ4 (`bench/results/m7.21c/`), same VRAM reserve:

| | UD-IQ4_XS | UD-IQ3_XXS |
|---|---:|---:|
| Expert slots per layer | 119 | 143 |
| Decode, difference over 12 prompts | | +7.03 % [+3.66, +10.41] |
| Prefill of a 28,331-token prompt | 8017 to 8064 ms | 20254 to 20516 ms |

- The mean is below the preset limit of 10 % (the interval just reaches it), so it is **not proposed**. It would also cost quality, which was not measured here.
- The slow prefill is a limit of today's code: batch copying needs one expert record size for every layer, and this file has several, so it ran with `--prefill-stage 0`. Without that option the server refuses the file. M12.1 lifts the limit.

Data: `bench/results/m7.21/`, `bench/results/m7.21b/` (`an.py`, `an2.py`).
