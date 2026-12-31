# The server against the version before, 2026-12-31

Each step since `67ae0e9` has its own measurement in its own report. This is the sum: two complete servers, each with the settings that its launcher gives it (monitors profile), on the same conversations. The new one is `15ac2cc`.

## Result

Change of the new server against the old one, with 95% intervals from the logarithms of the pairs:

| | Regular | Abliterated |
|---|---|---|
| Time per token | -11.70% [-12.81, -10.57] | -20.45% [-22.17, -18.70] |
| Speed of all replies | 277.5 → 314.2 tokens/s | 210.8 → 266.5 tokens/s |
| Prefill of the first prompt (20K or 30K tokens) | -5.24% [-5.59, -4.89] | -7.39% [-7.90, -6.88] |
| Prefill of a follow-up (about 300 or 1000 tokens) | -21.89% [-22.84, -20.93], 343 → 269 ms | -19.40% [-20.24, -18.55], 442 → 357 ms |
| Whole request | -10.78% [-11.79, -9.75] | -17.05% [-18.96, -15.10] |
| Whole follow-up request | -13.04% [-14.08, -12.00] | -20.14% [-21.65, -18.61] |
| Rows of the expert cache at the start | 123 → 156 | 91 → 119 |
| Pinned host memory | 17072 → 17514 MiB | 18192 → 18775 MiB |
| Time to open the engine | 6284 to 6490 → 6580 to 6636 ms | 6775 and 6945 → 7418 and 7461 ms |

## How it was measured

- 8 conversations per process: four prompts of 20K and four of 30K tokens, then two follow-ups each. Replies of up to 300 tokens with the server's default sampling and fixed seeds. The replies of the two servers differ, because the draft gate differs.
- Processes in turns, A B B A A B B A for the regular model (96 pairs of requests) and A B B A for the abliterated one (48), each batch in one hold of the lock through `scripts/timing_run.sh`.
- Other programs held 451 MiB of VRAM, one monitor on the card, 52 workgroups.

## The first attempt was not valid

In a first run both servers fell to about half speed for seconds at a time: 6 ms per token instead of 3.3, follow-up prompts 1030 ms instead of 300, experts over the bus at 4.4 to 6.7 GB/s instead of 20 to 22. The clocks and the PCIe link did not change. `/proc/vmstat` showed the kernel swapping out 53,138 to 108,304 pages per second.

The experts lie in shared anonymous memory that the driver registers and does not lock. When the kernel tries to take such a page away, the driver stops the queues of the process and brings the page back. `maavo start` has forbidden the service to swap since 2026-12-27, so the production server did not have this. The runs were started by hand and did. `scripts/gpu_run.sh` now runs every command in a control group that may not swap, and in the runs above no request was slow.

## A fourth draft on agent sessions

A simulation had expected 1% from a fourth draft in agent turns. Six pairs of sessions with 20 turns each (`scripts/bench/agent_replay.py`, 120 pairs of replies): +0.32% [-1.11, +1.77] time per token. 2.465 → 2.511 tokens per round, 7.540 → 7.709 ms per round. Three drafts stay the default.

## Validation of the new build

- All GPU test programs, all CPU tests, the build without a GPU. `gpu_images` was skipped in the full run, because the test program before it had not given its memory back yet. It passed after the fix of that check (`tests/gpu_room.h`).
- KL gate against the F32 reference: mean KLD 0.006118 and 98.3683% equal top tokens through the decode window, 0.012477 and 97.5134% through the batched prefill. The limits are 0.021615 and 96.590%.
- Needles at 32K and 64K tokens: 6 of 6 found. Follow-up turns against a full prefill: 5 of 5 identical.

Not measured: headless settings, `--concurrent`, prompts beyond 30K tokens in this comparison, a screen in use beside the engine.
