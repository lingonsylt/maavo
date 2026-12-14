# TASK M3.3 report: persistent decode, from 88.2 toward the bytes roofline

Status: **partial**. Persistent decode on UD-IQ2_XXS went from 88.2 to **95.1-95.4 tok/s** (chat_1, 64 tokens), i.e. 33% of the 287.77 tok/s roofline.
The target of 150 tok/s was **not reached** and the stretch of 200 was not approached.
Greedy ids are bit-identical to `--exec ops` on all 9 prompts (3 runs each). No reduction order was changed, so the KL gate was not needed and was not run.
`ctest --test-dir build_gpu`: 9/9 pass. `docs/archive/MASTER_PLAN.md` and `src/platform/windows` were not touched.

Setup: RX 7800 XT, Strata stopped, persistent + cooperative launch (`--exec persistent --coop`), model `UD-IQ2_XXS`, prompt `bench/prompts/chat_1.txt` unless stated, `--n 64`, one process per run (`scripts/bench/m3_3_ab.sh`). "tok/s" is the decode line of maavo-run. Roofline = 3.475 ms/token (287.77 tok/s) as given in the task.

## 1. Per-step tok/s (chat_1, n=64)

| step | change | tok/s (all runs) | ids md5 (first 8) |
|---|---|---|---|
| 0 | M3.2 baseline (value from the task text, not re-measured here) | 88.2 | 4be7cac0 |
| 1 | specialised epilogues (`EpPlain` / `EpConv` / `EpHd`) replacing the generic epilogue in the tile loop, weight type switched outside the tile loop, per-phase job resolution hoisted (`run_jobs_t`) | about 93.5 (runs not retained; only the mean was kept before the context was summarised) | 4be7cac0 |
| 2 | rows-per-wave retune: G1=2, G3=1, Q1=1, HEAD=2 (R=1, GU=1, DN=4) | 94.71, 95.34, 95.42 | 4be7cac0 |
| 3 | final shipped state (same code, macro cleanup only) | 95.14, 95.13, 95.35, 95.44, 95.28 | 4be7cac0 |

Tried and **not kept** (all measured in the same way, ids unchanged):

| experiment | tok/s | verdict |
|---|---|---|
| blocking cross-barrier weight prefetch, issued before barrier arrival (`M33_PF=1`, depth 8) | 86.96-87.05 (4 runs) | worse: the release fence and `__syncthreads` wait on vmcnt(0), so the prefetch loads are waited on before arrival |
| prefetch issued by the WGs that are still waiting at the barrier (`M33_PF=2`) | 92.69, 92.77, 92.86, 92.93 | worse than 95.1 |
| batching the DN quantize-h blocks with `quant_wave_n<8>` | 93.87-93.92 (4 runs) vs 95.07-95.23 same-session baseline | worse (probably register pressure; not examined) |
| non-temporal weight loads (`MAAVO_NT_W=1`, kept in `gemv_common.h` as a compile-time switch, default 0) | no gain (exact numbers not retained) | off |
| touching the next phase's descriptor (`M33_EXP=5`) | no gain (exact numbers not retained) | off |

## 2. Nine-prompt comparison against ops (final build)

Command: `scripts/bench/m3_2_compare.sh <model> /tmp/m33_cmp 3 64` (3 runs per prompt and mode, 64 tokens).
Greedy ids: **persistent == ops for all 9 prompts in all 3 runs** (md5 of the ids line identical).

| prompt | ids md5 | persistent tok/s (3 runs) | ops tok/s (3 runs) |
|---|---|---|---|
| chat_1 | 4be7cac0 | 95.22 95.17 95.31 | 87.31 87.37 87.53 |
| chat_2 | a82dda61 | 94.86 94.72 94.90 | 81.59 87.40 87.37 |
| chat_3 | 13f2d850 | 95.21 94.99 94.93 | 81.67 87.37 87.23 |
| code_1 | 83e9c0be | 94.52 94.01 94.37 | 66.33 87.01 87.04 |
| code_2 | 7d7cbff6 | 94.09 94.19 94.49 | 71.68 87.11 87.18 |
| code_3 | 3a347020 | 93.95 94.26 94.30 | 78.76 87.14 87.14 |
| math_1 | 812c7212 | 92.64 93.20 93.54 | 77.04 86.86 86.85 |
| math_2 | 6e647e11 | 94.32 94.77 94.66 | 79.27 86.33 86.67 |
| math_3 | 319617a0 | 94.41 94.49 94.43 | 78.28 86.92 87.19 |

The first ops run of each prompt is slower (66-82 tok/s); I did not investigate the cause. A single persistent code_1 run in the A/B script also gave 87.03 (the other two 93.98 and 94.28). These are cold-start / run-to-run effects, reported as measured.

Exactness beyond the ids was **not** checked (no tap-level comparison of intermediate tensors was run). The ids comparison is 9 prompts x 64 tokens, which is weaker than a bitwise tensor comparison. Because every change keeps the operation order of `ops.hip` (explicit fmaf kept, same per-element quantizer), I expect bit-equal tensors, but that is argued from the code, not measured.

Note: the persistent path is only about 8-9% faster than the per-op path on this build (95 vs 87 tok/s); the per-op path itself is far from the roofline.

## 3. Phase profile after M3.3 (`--prof`, chat_1, 63 decode tokens)

Phase time = wall time between consecutive barriers seen by WG 0; sum 10 489.8 us/token = 95.3 tok/s equivalent (the decode line of the `--prof` run itself says 72.83 tok/s because of the profiling overhead; it is not a throughput number). 415 barriers per token.

| phase | us/token | count/tok | us each | wait each |
|---|---|---|---|---|
| ple: key/value gemv | 91.0 | 1 | 90.97 | 5.17 |
| ple: inject | 21.6 | 1 | 21.58 | 1.39 |
| hc attn: down | 410.7 | 40 | 10.27 | 2.38 |
| hc attn: up+mix+quant | 405.2 | 40 | 10.13 | 0.86 |
| gdn: qkvz/beta gemv+conv | 1257.9 | 30 | 41.93 | 5.63 |
| gdn: step+norm+quant | 459.3 | 30 | 15.31 | 1.30 |
| gdn: ssm_out gemv | 650.3 | 30 | 21.68 | 2.25 |
| qsa: q/k/v/idx gemv | 455.9 | 10 | 45.59 | 3.75 |
| qsa: prep+pool | 47.2 | 10 | 4.72 | 1.58 |
| qsa: attention | 323.7 | 10 | 32.37 | 3.29 |
| qsa: o gemv | 169.9 | 10 | 16.99 | 1.53 |
| hc ffn: down | 412.0 | 40 | 10.30 | 2.43 |
| hc ffn: up+mix+quant | 389.3 | 40 | 9.73 | 0.86 |
| moe: router+shared gate/up | 692.0 | 40 | 17.30 | 2.74 |
| moe: gate/up+swiglu | 972.5 | 40 | 24.31 | 3.26 |
| moe: down+combine (+shared down) | 265.2 | 40 | 6.63 | 1.28 |
| head: hc down | 10.3 | 1 | 10.26 | 2.66 |
| head: hc up+mix+quant | 14.3 | 1 | 14.34 | 0.93 |
| head: output gemv | 857.9 | 1 | 857.86 | 130.79 |

Marks inside phases (they overlap the phases above, they are not additional time): a1 loads 414.2, a1 rms 37.8, a1 quant 1042.9, gu top-8 268.2, gu table 40.5, dn quant-h 266.3, dn table 47.7, dn routed 466.2 us/token.

Per-workgroup timeline (new in `--prof`; per phase: mean own work / slowest work / lag = last arrival minus mean arrival / barrier = release seen minus last arrival / spread = release skew):

- Barrier latency is **0.67-0.72 us** and release skew 0.29-0.31 us in every phase, so the 415 barriers cost about 0.3 ms/token of pure latency (415 x 0.7 us). The larger "wait" numbers in the table above are imbalance, not the barrier.
- Lag (imbalance) per GEMV phase is 0.4-4 us; the big ones are `head: output gemv` 73.5 us (work mean 783.6 us, max 857.1 us), `qsa: attention` 22.9 us, `ple: inject` 18.6 us, `hc attn: down` 12.9 us, `hc ffn: down` 11.7 us, `gdn: step+norm+quant` 7.6 us.

## 4. Percent of roofline

- 10.49 ms/token against 3.475 ms/token: **33.1%** of the roofline (95.3 / 287.77), up from 31.1% at 88.2 tok/s.
- The standalone streaming micro-benchmark (`bench/spikes/m3.3/stream_bench.hip`, same tile code, persistent grid of 60 WGs, isolated) reaches **85-93% of 616 GB/s** on the large shapes, so the tile code itself is not the limit. Inside the real kernel the same GEMV phases run about 2x slower than in the micro-benchmark. This was the main finding of the task.
- Per-phase GEMV times in the real kernel are 1.5-2x the micro-benchmark even when the weights are already resident in L2/MALL, so it is not (only) DRAM behaviour.

## 5. What did not work and why

- **Blocking weight prefetch across the barrier (87.0 tok/s).** On gfx11 the release fence and `__syncthreads` wait for all outstanding loads (vmcnt(0)), so loads issued before arrival delay the arrival by their full latency. A non-blocking variant needs a custom barrier that polls with scalar loads and waits only on the store counter. Not built.
- **Prefetch while waiting (92.7-92.9 tok/s).** Prefetching by the WGs that arrived early did not help and made the late WG's release slower (the loads compete with the descriptor/flag traffic and with the late WGs' own streams). I did not separate the two causes.
- **Batched DN quantize-h (93.9 vs 95.1).** More blocks in flight did not shorten the 266 us/token; it got slower. I did not look at VGPR/spill output for this change, so the cause is a guess.
- **Non-temporal weight loads, descriptor touch:** no measurable change.
- **Shader-clock based timing:** `__builtin_amdgcn_s_memtime` is not available on gfx1101 and `__builtin_readcyclecounter` returned nonsense, so I used `wall_clock64` for all timelines (converted to us by the engine; I did not independently verify its tick rate).
- **Idle-spin experiments in the micro-benchmark** (is there a memory "cool-down" after idle?) were unreliable (mis-scaled durations, the second barrier cost 5 us). They are not evidence either way and I draw no conclusion from them.
- **Per-op counters:** rocprofv3 on gfx1101 exposes no instruction-cache counters, so the code-cache hypothesis (181 KB code object vs 32 KB I-cache) is **unverified**. I-cache invalidation in the micro-benchmark and a descriptor touch showed nothing.

What I did establish (measured with per-tile timestamps on ssm_out, layer 20):

- the first tile of every GEMV phase costs about 3-4 us more than later tiles on the same WG;
- about 1.7 us pass between barrier release and the start of the first tile;
- phases have few tiles per WG (ssm_out: 128 tiles over 60 WGs, so 8 WGs do a third tile; 2-13 tiles per WG elsewhere), so latency and tile quantisation dominate and there is no steady-state streaming to hide them.

## 6. Next biggest leaks (measured costs, us per token)

Sum of phases 10 490 us vs roofline 3 475 us: 7 015 us leak. Largest known contributors:

1. **A1 prologue (quantize the activations 60x redundantly in every WG): about 1 500 us** (loads 414 + rms 38 + quant 1 043 marks, plus the barrier after hc up). Distributed A1 (quantize once, publish int8 plus one barrier; the sum-of-squares order can be preserved by 32 wave-chunk sums) is the biggest single item, expected gain at most about 0.65-0.8 ms/token (7%), **not implemented**.
2. **Head output GEMV: 858 us for 1 token** with 73-130 us imbalance. Pure bytes of the Q5_K head at 616 GB/s are well below that; a dynamic tile scheduler (atomic counter) or splitting the last tiles would recover part of the imbalance. Not implemented.
3. **gdn qkvz/beta GEMV 1 258 us, moe router+shared 692 us, moe gate/up 972 us, ssm_out 650 us:** all phases with the cold-start and dispatch costs per phase (3-4 us first tile, 1.7 us dispatch) times 415 phases = about 2 ms/token of fixed per-phase overhead. Fusing phases (fewer barriers) or software-pipelined tile loads attack this; neither is built.
4. **top-8 routing: 268 us/token** (done redundantly by every WG, mark4); **dn quantize-h 266 us** (mark6). Both small, both exactness-sensitive (top-8 is last-bit sensitive).
5. **Barrier latency: about 0.3 ms/token** (415 x 0.7 us). A hierarchical barrier would not change this by much; reducing the barrier count would.

## 7. Items from the task not done

- Distributed A1, once-only top-8, dynamic tile scheduling, head imbalance fix, hierarchical/per-tile-flag synchronisation, custom non-blocking barrier, prefetcher kernel on a second stream: **not built** (analysis only, see above).
- Exactness gate: only ids identity on 9 prompts x 3 runs. No tap comparison, no KL run (no reduction order changed).
- **IQ4_XS per-op reference: unavailable.** The only IQ4_XS file on this machine is `~/ai/models/gguf/qwen4-uncensored/Qwen4-35B-A3B-Uncensored-AD-IQ4_XS.gguf`; `maavo-run` refuses it with `engine: unsupported: vector tensor blk.1.ple_conv1d.weight has type BF16`. There is no UD-IQ4_XS file locally (only UD-IQ2_XXS and UD-IQ3_XXS directories under `unsloth-qwen4`). Not measured.
- Windows build not checked (shared code has no OS ifdefs added).

## 8. Proposed plan changes

1. The 150 tok/s target is not reachable by tuning this kernel structure. Per-phase fixed costs (cold first tile, dispatch, barrier, tile quantisation) times 415 phases are about 2-2.5 ms/token and no GEMV tuning removes them. Options: (a) fewer, larger phases (fuse G1+G2, Q1..Q6, R+GU, DN and the next layer's A1 via distributed A1 and per-tile dependency flags instead of grid barriers); (b) accept about 100-110 tok/s as the persistent-kernel ceiling and put effort on the speculative path (MTP) instead.
2. Make distributed A1 the first task of the next milestone, together with a custom barrier that waits only on the store counter (needed for any non-blocking prefetch).
3. The persistent path is only 8-9% faster than ops; before investing further, decide whether the per-op path with graph/batched launches could reach the same level with less risk.
4. Add a per-phase timeline to the regular `--prof` output (already in this build) and keep it as a regression guard.
5. Hardware: get an I-cache counter or a different profiler for gfx1101 if the code-size hypothesis matters; right now it is untested.

## 9. Files changed

- `src/kernels/hip/decode_persistent.hip`: specialised epilogues, hoisted job resolution, RPW retune, per-WG timeline marks, experiment switches (`M33_EXP`, `M33_PF`, `M33_PF_DEPTH`, all off), prefetch helpers (unused when `M33_PF=0`).
- `src/kernels/hip/gemv_common.h`: `ldw16`/`ldw8` weight loads with optional non-temporal hint (`MAAVO_NT_W`, default 0, identical code at 0).
- `src/engine/engine.cpp`, `src/engine/engine.h`: larger prof buffer, `wg_timeline_*` stats, `MAAVO_TILE_DUMP` env for the tile dump (only meaningful with `M33_EXP` 3/4).
- `src/tools/run/main.cpp`: `--prof` prints the per-workgroup timeline table.
- New: `bench/spikes/m3.3/stream_bench.hip`, `bench/spikes/m3.3/build.sh`, `scripts/bench/m3_3_ab.sh`, `scripts/bench/m3_3_prof.sh`.
