# M7.21b: draft length and expert refill in desktop mode

Follow-up to `task_m7.21a_report.md`. 2026-12-22, UD-IQ4_XS, desktop setting (`--cache-reserve 5120 --wgs 52`), 256 tokens per reply unless stated. Every arm has two servers in the order A, B, B, A (or A, B, C, C, B, A). Intervals are 2 standard errors over prompts, or a t interval over seeds.

## Accepted: the adaptive draft length uses the cost table

Today's controller times each draft length once, in the slow first rounds after prefill, and rarely corrects it. Two prompts therefore lost 5 to 7 %, by accident of timing. The server now uses the cost table of M9.5b (`--spec-static-cost` had it as an option).

| Workload | Table against measured times |
|---|---:|
| Greedy, 12 prompts, each twice | +1.31 % [+0.19, +2.42]; best +6.7 %, worst -1.5 % |
| T=1, 9 prompts x 4 seeds | +1.30 % [-0.51, +3.11] |
| T=1, agent replay of 12 turns, 6 seeds | +1.49 % (+1.55 tok/s [-1.39, +4.48]) |

- The preset limit was 3 % on `math_1`: 124.18 to 128.33 and 124.16 to 128.12 tok/s, so it is met.
- The interval includes zero in both sampled tests. The change is accepted because all three point the same way and because the draft length no longer depends on the clock: 36 of 36 sampled replies were the same in both runs, against 32 of 36.
- `--spec-static-cost` used to do two things. It keeps the second: a sampled request then never shares its passes, which costs speed when several requests run. The new default does not do that.
- `--spec-clock-cost` brings the old behaviour back.
- **Not tested:** headless. The only headless comparison (M9.5b) leaned the other way (-1.35 %) but ran above the load limit.

## Rejected

| Idea | Result |
|---|---|
| Allow 256 refills at once instead of 64 | Not built. 4 refills dropped in 243 passes at 16,384 tokens, so there is nothing to win while decoding |
| After prefill, refill the borrowed slots by current score instead of restoring the old contents | Short prompts +0.37 % [-0.05, +0.80], long prompts -3.81 % [-5.23, -2.39] (table controller in both arms). Removed |
| The same, with the last 512 prompt tokens instead of 128 | Long prompts were slower still (up to -8.9 % on one), with the old controller. Removed |

The first 25 rounds after a prompt did become faster on most short prompts, but not enough to show in the whole reply.

Data: `bench/results/m7.21/`, `bench/results/m7.21b/` (`an.py`, `an2.py`).
