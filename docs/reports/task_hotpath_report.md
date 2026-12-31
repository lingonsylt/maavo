# Decode window: code, weights and missing experts ahead of time (2026-12-29)

Three changes to the decode path of the regular model. Raw data: `bench/results/hotpath/` (D/ below, this machine only).

## Result

Sampled rounds as in production (server defaults, monitors settings: 52 workgroups, 5120 MiB reserve), 8 prompts of 19K to 40K tokens, two builds in the order A B B A in one lock hold, 1052 paired rounds, all replies token for token the same (`D/m1.*`):

| | main (`6708f00`) | this branch | difference (95% interval) |
|---|---|---|---|
| ms per round | 16.021 | 12.753 | **-3.267 [-3.500, -3.035], -20.39%** |
| ms per round, without the first 8 rounds of a reply | 15.443 | 12.499 | -2.945 [-3.031, -2.859] |
| tokens/s (two runs each) | 137.13, 136.71 | 171.45, 172.20 | |

The script that paired the rounds first counted the warm-up run of every prompt too. The differences here were computed again without it on 2026-12-30; the tokens/s never included it.

About a third of it comes from the expert cache: an earlier build with only that change took 16.037 → 14.939 ms per round, -1.098 [-1.335, -0.862], and wrote 147.10 and 146.95 tokens/s (`D/land1.*`).

The first two rounds after a prefill took 44.242 ms on average on main and take 15.463 ms now. That is the stall the drafting report saw.

## 1. Missing experts are computed beside the hits

The expert cache had a policy thread, two pools, epochs and copies by the DMA path, and a window that missed an expert made every workgroup read it over PCIe. Now:

- One pool of cells for all 40 layers, changed only between passes and only by the thread that runs the passes. A kernel in the stream applies the table changes in front of the next pass.
- In a window the last 8 workgroups (`MAAVO_MISS_LANES`, 0 = off) read the missing experts of a layer from system memory, compute with them and write them to free cells, while the others compute the resident ones. After the pass the host only has to publish the cell.

`expert_cache.cpp` went from 900 to 544 lines. How it works is described at the top of `expert_cache.h`.

## 2. Code is fetched before its phase starts

A window is one kernel launch that runs about 510 phases. Between two uses of a phase's code a layer streams about 65 MB of weights, far more than the L2 holds, so every phase began with cold instructions. A benchmark of straight-line code, 52 workgroups, µs per workgroup (`D/ifetch/run3.out`):

| code | cold | touched as data by one wave of one workgroup | touched, then run once with EXEC = 0 | hot |
|---|---|---|---|---|
| 4 KB | 3.81 | 1.33 | 0.84 | 0.82 |
| 16 KB | 14.81 | 5.51 | 2.81 | 2.78 |
| 32 KB | 29.10 | 10.64 | 5.70 | 6.15 |

The shell of the N = 2 to 4 windows calls each phase as a function. The host reads the functions' addresses and sizes from the symbol table of the code object, and two waves touch the next phase's code while the current phase runs. In one process, pass by pass, with every expert resident, this and section 3 without the down phase saved 1.901 ms [1.882, 1.920] of 11.401 at N = 2 and 2.483 ms [2.416, 2.550] of 16.339 at N = 4 (`gpu_run.sh`, so a screen and not a timing claim).

A side effect of calling functions: a register that lives across the calls is saved to scratch memory, and its reload costs 0.5 to 1.2 µs in front of a barrier. The shell keeps only scalars across calls. Several phases still have reloads (section 6).

## 3. Weights are requested before the barrier

`gemv_flow.h` splits a matrix into small tiles and keeps a fixed number of them in flight, so a wave computes on one tile while the next one arrives. The first tile is requested before the barrier in front of the phase, because its address does not depend on the phase before. Used by the qkv/gate projection of the GDN layers, by the hyper-connection phases, and in `moe_flow.h` by the down phase of the experts. The down phase alone saved 0.291 ms [0.267, 0.316] at N = 2 and 0.426 ms [0.340, 0.511] at N = 4 (same kind of screen).

## 4. The tool

`maavo-long --mode ab --ab a.co,b.co` runs several builds of the window kernel in one process, alternating pass by pass on the same state, and reports the difference per window size with an interval, the time per phase, and how many windows gave another token or other logits.

## 5. Checks

With the production kernels (`MAAVO_SHELL_KERNELS=1 MAAVO_HC_FUSED=1`) unless it says otherwise:

- The kernels of sections 2 and 3 give the same logits, bit for bit, as the ones before them, at N = 2, 3 and 4.
- KL gate, windows of 4: mean KLD 0.005586, top-1 98.4270% over 20,470 positions, the same figures as the fused kernels before (limits 0.021615 and 96.590%).
- Every ctest entry once, in chunks, 0 failed. With the production kernels: `gpu_spec`, `gpu_spec_sampling`, `gpu_cache`, `gpu_window`, `gpu_images`, `gpu_gated_sessions`, `gpu_persistent`, `gpu_variant`, `gpu_backend` and `gpu_scheduler`. With the engine's defaults, which still select the older kernels: the other 15, `gpu_quick` among them.

Not run: 60 workgroups (headless; a monitor is attached), and any timing of several sessions at once, images or the abliterated model. The abliterated model gets section 1 without the lanes and nothing of sections 2 and 3, because it has no shell kernels.

## 6. What is left

- Phases that still start with scattered loads or scratch reloads: the output projections (`ssm_out`, `o`), q/k/v, the gate/up phase of the experts, the head.
- The N = 1 window is still one large kernel without lanes or code fetching.
- The memory bus is idle for almost half of a pass. An experiment that streams weights into the Infinity Cache ahead of the phases is on branch `parked/streamer`.
