# Refilling lent expert slots after a short prefill, 2026-12-23

Two experiments on the first decode round after a prefill, both **rejected**. No product code changed. Follow-up to [short Pi turns](pi_short_workspace.md).

## The cost

After a prefill, `unlend()` refills the slots it borrowed while the first decode round runs. A diagnostic build called `cache_sync()` between the prefill and the decode, which finishes the refills first. Over the seven short requests of one run per arm (headless, `bench/results/pi23/diagrun1`):

| | Refills during decode (today) | Refills finished first |
|---|---:|---:|
| First k=3 verify, ms | 36.0571 to 38.9341 | 18.4052 to 20.7932 |
| First draft, ms | 5.5412 to 25.4772 | 1.6943 to 2.2536 |
| Time spent waiting for the refills, ms | 0 | 30.013 to 31.519 |

So the refills do slow the first round, but waiting for them costs more than it saves.

## Status of the numbers

All runs in this report are **exploratory**: one or two runs per setting, with a one-minute load average between 1.1 and 4.5, partly above the project's limit of 3. They were used to reject ideas, not to claim a speed. Prompts, generated tokens and round counts were equal for the requests that are compared.

## Rejected: hold the refills until later

`MAAVO_CACHE_HOLD=N` started the refills after N passes, after 20 ms without a pass, or when `sync()` waited (`holdprobe1`, patch `bench/results/pi23/diag/rejected_hold.patch`). Sum of `req_total` in ms:

| | Off, two runs | N = 24 | N = 64 | no limit |
|---|---:|---:|---:|---:|
| Four Pi requests, 2 to 5 rounds | 1192.9, 1194.9 | 1158.2 | 1148.8 | 1169.0 |
| Three HTTP follow-ups, 49 to 67 rounds | 3729.6, 3726.3 | 3751.5 | 3747.1 | 3740.4 |

Short replies gained and longer ones lost. While the refills wait, misses fill the free slots, and the next prefill has more experts to stage.

## Rejected: keep the borrowed rows as permanent scratch

`MAAVO_CACHE_KEEP=10` left the 10 rows of a short loan out of the cache between loans, so there was nothing to refill (`keepprobe1`, patch `bench/results/pi23/diag/rejected_keep_probe.patch`):

| | Off, two runs | 10 rows kept, two runs |
|---|---:|---:|
| Four Pi requests, 2 to 5 rounds | 1179.1, 1180.5 | 1086.9, 1082.0 |
| Three HTTP follow-ups, 49 to 67 rounds | 3724.6, 3735.9 | 3714.9, 3710.0 |

This helps short replies clearly. But the cache is 10 rows smaller for the whole reply, and the later rounds were slower: the median later k=3 verify rose by 0.1 to 0.6 ms on the three follow-ups. For the request with 58 rounds the sum of all draft and verify times was already equal (966.6 and 973.4 ms off, 966.5 and 964.6 ms kept).

Real replies are longer than that. In the dashboard's history, 323 requests had a prefill of one chunk with at most 1,024 new tokens. Their median reply took about 135 decode rounds, and 29 of the 323 took 64 rounds or fewer. The history also contains test traffic, which was not separated. Giving the rows back near the break-even point would limit the loss, but then about nine in ten of these replies would gain nothing.

## Consequence

For real use the cost of each decode round matters more than the first one. The next work on Pi latency should target the verify pass of long replies.
