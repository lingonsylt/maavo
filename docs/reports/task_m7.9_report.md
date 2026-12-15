# Task M7.9 report: more per-phase fixed costs off the critical path

Result: **no change reaches the keep threshold (>= 0.2 ms per pass at N=1 or N=3, bit-exact). Nothing is kept.** Every kernel change was bit-exact (logit hashes equal M7.8 for the variants that were hashed), but none saved 0.2 ms in the interleaved A/B, several were slower, and the best single-phase census gains (up to 2.3 us per gate/up phase) were offset by an equal loss in the neighbouring phase or vanished inside the A/B noise. The kernel sources are back at HEAD `03aaa18` (the M7.8 kernel). The tree differs from HEAD only by one diagnostic in `maavo-long` and one script.

Tree: HEAD `03aaa18` plus uncommitted `src/tools/long/main.cpp` and `scripts/bench/m79_run.sh`. Build dir `build_m79` (final tree), `build_m78` (HEAD, used as the HEAD side of `quick.sh`). Nothing committed, `docs/archive/MASTER_PLAN.md` not touched.

## 1. What was tried

All variants were built as code objects (`scripts/bench/m3_6_build.sh`, outputs in `bench/results/m7.9/co/`) and compared against the HEAD code object built from `git archive HEAD` (`head.co`) with `scripts/bench/m78_ab.py` (interleaved, 3 processes per variant, 4K depth, median of process medians). Hashes: `scripts/bench/m78_hash.sh`. Census: `scripts/bench/m79_run.sh` + `scripts/bench/m78_table.py` (tables `bench/results/m7.9/table_<variant>.md`).

Delta in ms per pass against `head` (negative = faster). The keep rule needs <= -0.2.

| variant | what | N=1 | N=3 | hash vs M7.8 |
|---|---|---:|---:|---|
| u1 | M7.9 item 3: WG 0 of the T phase waits (counter in `Ctl`) for the top-8 WGs, builds the expert union and publishes it as a record behind `G->ids`; the other WGs load that record in the gate/up phase instead of `build_union` | +0.085 | -0.047 | not run (g1/t1 stand in) |
| g1 | u1 + gate/up prologue that issues the union-record loads and the `stage_x` loads together (one commit, one barrier) | +0.050 | +0.042 | not run |
| t1 | g1 + the shared-expert gate and up GEMVs of the T phase as one two-matrix job (64 pair tiles instead of 128 tiles) | +0.117 | +0.719 | equal (12/12) |
| p1 | item 3, second form: the top-8 WG of each token publishes the expert table entries (`ld_expert`) of its 8 experts; the gate/up phase builds the union from ids and entries in one round trip, token masks from the same shuffle loop, no counter, no wait | +0.048 (ab_p1), +0.028 (ab_a1) | +0.100, +0.141 | equal (12/12) |
| a1 | p1 + item 1 variant: the 4 WGs that have a second hc-up tile touch its weights (about 35 KB) at the start of the phase | +0.075 | -0.045 | equal (12/12) |
| pq8 | `M36_PIPE_Q8_MAXN=4` (existing switch: hc down and shared experts use the pipelined tile loop) | +0.393 | +0.302 | n/a (existing switch) |
| pd4 | `MAAVO_PIPE_DENSE_MAXN=4` (existing switch: all dense jobs use the pipelined tile loop) | +0.090 | +0.888 | n/a |

Against `t1` as the same-session base (the WRPW and F32 variants were built on t1):

| variant | what | N=1 | N=3 |
|---|---|---:|---:|
| shd3 | `WRPW_SHD=WRPW2_SHD=WRPW4_SHD=3` (shared down: one round instead of three at N=1) | +0.283 | +0.494 |
| g3a | `WRPW_G3=2` (ssm_out / attention o at N=1: 128 instead of 256 tiles) | +0.138 | +0.070 |
| g3b | `WRPW_G3=3` | +0.192 | +0.063 |
| q1a | `WRPW_Q1=2` | -0.089 | -0.008 |
| f8 | `M36_F32_UNR=8` (router and indexer F32 row loop) | -0.068 | +0.109 |
| f16 | `M36_F32_UNR=16` | -0.048 | +0.009 |

Static resources of the variants (VGPR 256 everywhere, LDS 31472 B everywhere, scratch bytes per lane n1/n2/n3/n4/ns1/ns2/ns3/ns4): HEAD 712/968/852/432/240/856/740/332, u1 712/968/856/436/240/852/740/328, g1 712/976/868/524/228/860/756/352, t1 728/988/948/524/232/892/924/364, p1 728/976/860/520/236/864/748/344, a1 744/980/868/504/236/872/760/348. TPAIR raised n3/ns3 scratch by about 100 to 180 B, which is the likely reason for its +0.72 ms at N=3 (the census shows the down phase at N=3 going from 48.5 to 59.0 us per phase, a phase TPAIR does not touch).

Noise reference: the final build against `head.co` (identical kernel source, one embedded and one loaded as code object) differs by -0.064 to +0.037 ms in table 2, and HEAD itself measured 9.857 to 9.895 ms at N=1 across A/B sessions. So differences below about 0.1 ms are not resolved by any of these A/Bs.

### Census (per-phase critical path, us per pass, `--prof`, 4K; from `bench/results/m7.9/table_*.md`)

| phase class, N | head | u1 | g1 | t1 | p1 | a1 |
|---|---:|---:|---:|---:|---:|---:|
| moe gate/up, N=1 | 994.8 | 906.4 | 906.0 | 901.2 | (run 2 had one stall, see below) | 948.0 |
| moe gate/up, N=3 | 2376.0 | 2221.6 | 2279.2 | 2301.2 | 2336.8 | 2330.4 |
| moe top-8 + shared gate/up, N=1 | 407.6 | 515.2 | 492.8 | 474.8 | 443.2 | 441.2 |
| moe top-8 + shared gate/up, N=3 | 572.4 | 634.8 | 628.4 | 647.2 | 564.4 | 570.0 |
| hc up (attn), N=1, median work per phase us | 7.88 | 8.00 | | | 7.80 | 9.02 |
| sum of critical path, N=1 | 9921.7 | 9991.9 | 9897.9 | 10105.0 | | 9898.4 |
| sum of critical path, N=3 | 16736.0 | 16658.6 | 16825.6 | 17508.6 | 16822.6 | 16636.0 |

Reading:
- The union change does remove 2.3 us per gate/up phase at N=1 (994.8 -> 906 us per pass), but u1 and g1 move the same time into the T phase (+107 us at N=1, +62 us at N=3): WG 0 then runs top-8, waits, builds the union and publishes, and it becomes the slowest WG of that phase (T-phase max work 9.70 -> 12.39 us). The pointer-publish form (p1) avoids the wait and the build, and gives -40 us in the gate/up phase at N=3 and no change at N=1 in the A/B (+0.03 to +0.05 ms, i.e. nothing).
- The prologue fusion (`gu_prologue`, g1) adds nothing to u1: gate/up 906.4 vs 906.0 us.
- The pair job (t1) lowers the median T-phase WG (7.66 -> 6.77 us) but raises the maximum (9.70 -> 11.39): the Q8_0 tile is compute-bound at this size (my inference, not measured separately: a pair tile costs more than a single tile, so 2 rounds of pair tiles on 6 WGs take longer than 3 single rounds), so halving the tile count does not shorten the critical WG.
- p1 run 2 at N=1 contained one pass that stalled for about 1.4 s inside the gate/up phase (mean 22.3 ms against median 10.92 ms per pass, gate/up 9300 us per pass averaged). The stall is not in the A/B (3 processes, ranges 9.86 to 9.92) and the other p1 runs and the hash runs are normal; I did not find the cause (a host-side expert-cache or zero-copy stall is possible, since the phase reads expert tables). Not pursued because p1 is not kept.
- a1: the hc-up phase gets slower (median 7.88 -> 9.02 us) when the 4 WGs touch their second tile first; the pass time does not improve (+0.075 / -0.045).

## 2. Per-pass time, final tree against HEAD (ms per pass)

Both sides have the same kernel source (nothing is kept), so this table is a noise measurement. Interleaved, 3 processes per side, `bench/results/m7.9/ab_final.txt`; HEAD = `head.co` loaded with `MAAVO_CODE_decode_window`, final = the kernel embedded in `build_m79`.

| depth | N | HEAD | final | delta |
|---|---|---:|---:|---:|
| 4K | 1 | 9.868 | 9.897 | +0.029 |
| 4K | 2 | 13.431 | 13.430 | -0.001 |
| 4K | 3 | 16.655 | 16.692 | +0.037 |
| 4K | 4 | 18.784 | 18.778 | -0.009 |
| 32K | 1 | 10.199 | 10.216 | +0.017 |
| 32K | 2 | 13.935 | 13.909 | -0.064 |
| 32K | 3 | 17.370 | 17.342 | -0.040 |
| 32K | 4 | 19.702 | 19.647 | -0.055 |

## 3. quick.sh, HEAD build and final build, same session

`scripts/bench/quick.sh build_m78 m79_head` then `scripts/bench/quick.sh build_m79 m79` (logs `bench/results/quick/m79_head`, `bench/results/quick/m79`). The kernels are identical, so the differences are session and acceptance noise.

| prompt | HEAD plain | HEAD spec | HEAD tok/round | final plain | final spec | final tok/round |
|---|---:|---:|---:|---:|---:|---:|
| chat_1 | 102.59 | 141.71 | 2.179 | 105.97 | 139.52 | 1.984 |
| code_1 | 105.63 | 129.22 | 2.297 | 105.53 | 130.71 | 2.339 |
| math_1 | 106.54 | 170.45 | 3.018 | 106.55 | 170.03 | 3.168 |
| median | 105.63 | 141.71 | | 105.97 | 139.52 | |

Prefill L=16384: 3050.2 / 3049.7 tok/s (HEAD / final), L=32768: 3017.1 / 2933.4 (1 run each). Decode at depth 32768: plain 91.86 / 91.96, spec 115.21 / 115.93 tok/s. All exactness checks passed on both (spec == plain, restored runs == first run). The spec tok/s differences follow committed tokens per round (adaptive speculation, +-2 to 3 % between runs), as in earlier reports; the plain numbers agree within 0.4 %.

## 4. Correctness

- Final tree: kernel sources equal HEAD, so the logits are the M7.8 logits by construction. Measured anyway: KL gate (`maavo-run --exec window --coop --kl-base bench/results/m2.3/ref-f32/base.kld`, `bench/results/m7.9/kl.log`): mean KLD 0.012322, top-1 97.5769 % over 20470 positions (exactly the required value; limit 0.021615 / 96.590 %).
- `ctest -L full` in the documented chunks on `build_m79`: chunk 1 (gemv, moe, ops, forward, persistent, window, prefill, sampling, backend) 9/9 passed, 84.8 s; chunk 2 (spec, cache, spec_sampling) 3/3 passed, 760.6 s; CPU tests 6/6 passed. Logs `bench/results/m7.9/ctest_chunk1.log`, `ctest_chunk2.log`, `ctest_cpu.log`.
- Logit hashes (`m78_hash.sh`, replay positions 0..83, N=1..4) of the variants t1, p1 and a1 equal the M7.8 values for chat_1 `5b976da7017bb9f0`, code_1 `ff28d659f8b13e12`, math_1 `0a8fc3e6633f3be6` (the mismatch counts 0 / 1 / 2 are the HEAD counts). Files `hash_t1.txt`, `hash_p1.txt`, `hash_a1.txt`. u1, g1 and the WRPW/F32/pipe variants were not hashed (rejected on speed first).
- Not measured: int8 KV, the `ns*` kernels' timing (only their static scratch), any KL gate on a rejected variant.

## 5. Why each open item did not pay (analysis, with what was and was not verified)

1. **hc up, 64 tiles on 60 WGs.** One tile is exactly one 32-channel quantization block of the output (`quant_wave` needs all 32 values), so the 4 surplus tiles cannot be split over more WGs without a cross-WG exchange between the GEMV and the quantization, and a 60-tile layout or uneven row split is not possible under the bit-exact rule. What is possible inside one WG is hiding the second tile's cold weight fetch. I tried that (a1: touch the second tile's 35 KB at the phase start): the touched WGs did not get faster and the phase median rose by 1.1 us. A single-round variant (RPW doubled for those 4 WGs) was not built: it would put 16 rows per wave and 2 x 16 accumulators of N=4 into a kernel that is already at 256 VGPRs. Open.
2. **stage_x and the job plan.** Tried: stage_x and union loads issued together (g1, no gain), one shared stage_x for the two shared-expert GEMVs plus half the tiles (t1, slower). The descriptor-plan hoist was not implemented: M7.8 already measured L2 warm-up of descriptors as no gain, and M3.7 measured extra live registers before the barrier costing more than they save; with the build noise of +-0.1 to 0.2 ms the 0.1 to 0.2 us per phase it could give is not measurable. Open.
3. **GU union build.** Done in two forms (u1/g1, p1). It removes 2.3 us per gate/up phase at N=1 (census) but the A/B shows no pass-time gain: the time reappears in the T phase (u1/g1) or is below the noise (p1: -0.04 ms in the census at N=3, +0.05 to +0.14 ms in the A/B). Not kept.
4. **Barrier release / producer-consumer counters.** Not built. Reasons from the census: the 0.49 us release is about two L2 traversals (the arrival atomic and one scalar poll) and a counter-based pair needs the same two, so replacing a grid barrier by a producer counter does not shorten it; it only helps a consumer that does not need the slowest participant, and in the candidate pairs (GDN step -> ssm_out, hc up -> next GEMV) every consumer WG needs all producers' output (ssm_out needs all 32 heads, the next GEMV needs all 2048 channels). The idle WGs of those phases already arrive immediately, so the barrier waits only on the producers. Pipelined polling (several scalar loads in flight) cannot be done safely, since SMEM loads may return out of order and only `lgkmcnt(0)` is a valid wait; a vector-load poll would sit behind vmcnt. Estimated gain of a better poll: below 0.1 us per barrier (below 0.06 ms per pass), so not tried.

## 6. What the sweep of existing knobs says

The WRPW row-per-wave settings (G3, SHD, Q1) and the F32 unroll are at or near their optimum for the current kernel: every non-default value was slower or inside the noise (table in section 1). `M36_PIPE_Q8_MAXN` and `MAAVO_PIPE_DENSE_MAXN` are slower at N=1 and N=3 now as they were when they were switched off.

## 7. Open items

- hc up: a layout with one round on 60 WGs needs either a cross-WG exchange before the quantization or a single-round GEMV with 16 rows per wave (register budget); neither tried.
- GU phase: 512 tiles on 60 WGs at N=1 is 8.53 rounds, so 32 WGs run 9 and 28 run 8; the 28 idle slots in the last round could hold the shared-expert tiles (the T-phase GEMV does not depend on the router), but at about 3.3 us per tile the saving is about 2 us per layer at best (0.08 ms per pass), under the keep threshold.
- The T-phase shared gate/up GEMV does not depend on the router output: it could run in the router phase on its 28 idle WGs. Estimate from the census numbers (not built): R + T from 19.1 us to about 17.4 us per layer, about 0.07 ms per pass.
- The GDN step (13 to 20 us per phase on 32 WGs, 631 us per pass at N=1) is the largest single imbalance in the census (work med 13.2 / max 20.6 us). A split of the state rows over two WGs is not bit-exact (the output norm sums over all 128 rows and the dot products over a row are sequential). The census tool can now show per-WG times (`MAAVO_WG_KIND=7` prints the mean work of every WG for the GDN step) to see whether the slow WGs are a fixed set (shared WGP); I did not run it on the GPU.
- The 1.4 s stall seen once with p1 (section 1) was not investigated.
- The cold ramp of about 6 us per phase (instruction-latency-bound chains) is untouched.

## 8. Files

Changed: `src/tools/long/main.cpp` (diagnostic: with `--prof`, env `MAAVO_WG_KIND=<phase kind number>` prints the per-workgroup mean work time of that phase kind as a `WG79` line; default off, no effect otherwise).
New: `scripts/bench/m79_run.sh` (generic `maavo-long` call that writes `bench/results/m7.9/<tag>.log`), `docs/reports/task_m7.9_report.md`, `docs/reports/task_m7.9_tried.patch` (the p1 + a1 kernel changes, `git apply`-able on `03aaa18`; the u1/g1/t1 forms are described in section 1 only), results in `bench/results/m7.9/` (gitignored; includes the code objects in `co/`, about 47 MB, can be deleted).
Kernel and engine sources are unchanged from HEAD. Not committed. Scratch build dirs: `build_m79` (final tree).
