# One set of decode kernels (2026-12-29)

Follow-up to `task_hotpath_report.md`. That change made the decode window of the regular model faster, but only its windows of 2 to 4 tokens. Everything else still ran on older kernels: windows of 1 token, the draft chain, the abliterated model, images, several sessions. Now all of them run on the same phase functions, and the older kernels are deleted. Raw data: `bench/results/hotpath/` (D/ below, this machine only).

## Result

Sampled rounds as in production (server defaults, monitors settings: 52 workgroups, 5120 MiB reserve), 8 prompts of 19K to 40K tokens, order A B B A in one lock hold, 1052 paired rounds, all replies token for token the same. For the abliterated model 1230 paired rounds of 1250 and 1243, because its replies differ in places (see below):

| | main (`e431abc`) | this change | difference (95% interval) |
|---|---|---|---|
| Regular, ms per round (`D/stA.*`) | 12.723 | 11.820 | **-0.903 [-0.950, -0.856], -7.09%** |
| Regular, tokens/s (two runs each) | 172.35, 172.12 | 185.07, 185.67 | |
| of it the draft chain, ms per round | 1.137, 1.140 | 0.817, 0.816 | |
| Abliterated, ms per round (`D/stAbl.*`) | 20.012 | 13.787 | **-6.225 [-6.798, -5.652], -31.11%** |
| Abliterated, tokens/s (two runs each) | 95.82, 95.92 | 139.23, 140.18 | |

The script that paired the rounds first counted the warm-up run of every prompt too. The differences here were computed again without it on 2026-12-30; the tokens/s never included it.

With the regular model the logits are the same, bit for bit, as before: 204 positions each at a depth of 300 and 700 tokens (60 workgroups, windows of 1, 2 and 4) and of 3000 and 16384 tokens (52 workgroups, windows of 1 to 4). Two things are rounded in another order now:

- the first 255 positions of a text. Tokens that attend to fewer than 256 cells had an attention path of their own; it is gone;
- the abliterated model, whose old kernels added up the rows of a matrix differently.

## What changed

- **One program.** `decode_window.hip` is built once per window size and once more for several sessions, `decode_mtp.hip` is the draft chain. Both are a loop over phase functions (`decode_shell.h`), which are written once for all types of weights (`decode_{hc,gdn,qsa,ple,moe,head,draft}.h`). 36 source files became 14, and the model's file decides which functions run. Before, every file type, image input and sampling mode had its own object.
- **Every matrix phase is pipelined** (`decode_flow.h`): the weights of the next step are on their way while a wave computes the current one, and the first ones are requested in front of the barrier. In one process, pass by pass, with every expert resident: -0.567 ms [-0.582, -0.553] at N = 2, -0.674 [-0.716, -0.633] at N = 3, -1.414 [-1.523, -1.304] at N = 4 (`gpu_run.sh`, a screen and not a timing claim; `D/ab3_v1.log`).
- **Windows of 1 token** get the miss lanes and the code fetching too. In a run that was not paired, a pass took 7.641 ms instead of 10.837 at a depth of 16384.
- **The draft chain** has 60 barriers per 3 drafts and takes 960.3 µs on the GPU instead of 1562.9 (one call with 3 drafts and 1 catch-up token, profiled).
- **The engine** describes its passes in one place (`decode_program.cpp`). `engine.cpp` went from 6157 to 5147 lines. The working memory of the passes is smaller: the expert cache got 119 instead of 115 slots per layer in the same VRAM.

Removed with it: the persistent single-token kernel and `--exec persistent`, plain launches (`--coop` is what always happens now), engram prestaging, draft embeddings in F32, the switches `MAAVO_SHELL_KERNELS` and `MAAVO_HC_FUSED`, and 87 scripts of finished tasks. All of it was off in production or slower. It is in git before this change.

New for users: `--miss-lanes N` on the server (`MAAVO_MISS_LANES` in `scripts/serve.sh`), default 8.

## Checks

All on the final kernels, regular model unless it says otherwise:

- Every ctest entry (24), in chunks. 23 passed. `gpu_cache` failed in one of its 8 subtests, `cache_miss_lane_bit_exact`: it expected copies into the expert cache after windows of 1 token, and those have miss lanes now, so nothing is left to copy. The test now covers both cases and passes.
- KL gate, windows of 4, 60 workgroups: mean KLD 0.005774, top-1 98.3977% over 20,470 positions (limits 0.021615 and 96.590%). The kernels before gave 0.005586 and 98.4270%. Every chunk of this test starts at position 0, so it meets the changed first 255 positions.
- Needles: 6 of 6 at 32,768 and 65,536 tokens. Prefix reuse: 5 of 5 turns identical to a full prefill.

Not run: timing with 60 workgroups (headless; a monitor is attached), with images, with `--concurrent` or with UD-IQ3_XXS; needles and prefix reuse with the abliterated model.

## For the next change

- A phase function that uses all 256 vector registers makes the kernel around it spill to scratch memory. The compiler does not warn; `llvm-readelf`'s metadata shows it.
- The compiler puts one wait in front of a group of loads and takes the strictest one of all paths, so a pipelined loop must not issue loads under a run-time condition. The rules are at the top of `decode_flow.h`.
- Deeper pipelines than two steps were slower in every matrix phase.
