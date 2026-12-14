# Design proposal: a (nearly) flat speculative verify pass

Status: design only. Nothing was run on the GPU, nothing was built, no source or plan file was edited. Sources read: `AGENTS.md`, `docs/archive/MASTER_PLAN.md` section 7 (D4, M3.1 to M3.7, M5.1, M5.2), `docs/reports/task_m3.1`, `m3.4`, `m3.5`, `m3.6`, `m3.7`, `m5.2` reports (plus `m2.4` for the two-term cost), `src/kernels/hip/decode_window.hip`, and the parts of `gemv_v2.h` / `window_common.h` needed to see the tile structure (`a2_phase`, `tiles_ep`, `stage_x`, `run_jobs`).

Convention: **[MEAS]** = a number taken from a report, **[EST]** = my estimate or arithmetic on measured numbers (basis stated), **[MISSING]** = no data exists. Per-phase profiles come from different kernel versions and `--prof` runs, so deltas between them are indicative, not exact.

## 0. Summary

1. The verify pass costs 8.40 / 11.04 / 14.35 / 17.06 ms for N = 1..4 **[MEAS, M3.7]**. Every extra token costs 2.64 / 3.31 / 2.71 ms. The expert-union bytes explain only about a fifth to a quarter of that **[EST]**; the weight bytes of everything else do not change with N. The rest is time, not bytes.
2. About half of the N=1 to N=2 growth is MoE (router group, gate/up, down: +1.43 of +2.69 ms in the M3.6 profile **[MEAS]**) and about 45% is dense work and the hyper-connection (hc) chain. The dense part is **not intrinsic to the GEMV tile arithmetic**: the same shapes run nearly flat in N standalone (M3.1: +0.6% to +9% at N=2) but grow 24 to 29% inside the monolith **[MEAS both]**. About 0.9 ms of the N=1 to N=2 growth is therefore "in-kernel excess" **[EST, section 2.3]**. Its cause is not isolated by any existing measurement.
3. My back-of-envelope says instruction issue is not the limit of the dense phases (about 1.5 us of a 39 us qkvz phase at N=1, 6 us at N=4 **[EST, section 3]**). This argues against WMMA for the dense GEMVs. It argues for attacking tile quantisation, per-phase fixed latency, and the monolith itself.
4. Recommended next task (section 5): **M3.8, "attribute, then balance and fuse"**. A GPU-free checklist, one attribution harness (cold/hot x N x isolated/monolith), then exact (bit-identical) changes: balanced row partition for the phases that use fewer than 60 workgroups or 2 to 3 uneven rounds, GQ fused into the gate/up epilogue, a dense-pipelining probe at N<=2. Target **[must]**: N=2 <= 10.3 ms, N=3 <= 13.2, N=4 <= 15.8, N=1 <= 8.45 (noise), logits bit-identical. These targets are my estimate of what the listed changes can do, not a promise (section 5.4).
5. True flatness (N=2 within about 1 ms of N=1) needs structural work (MoE bytes-in-flight without registers, splitting the monolith, possibly wider workgroups). Those are ranked in section 4 and gated on the attribution results.

## 1. Baseline facts

Per-pass times, UD-IQ2_XXS, all resident, 60 WG x 256 threads, cooperative **[MEAS, M3.7 "default" column, median of 12 run-medians]**:

| N | ms/pass | marginal vs N-1 (ms) | ratio to N=1 | mean experts per MoE layer **[MEAS, M3.6]** |
|---|---:|---:|---:|---:|
| 1 | 8.399 | | 1.00 | 8.00 |
| 2 | 11.036 | +2.637 | 1.31 | 12.91 |
| 3 | 14.349 | +3.313 | 1.71 | 16.91 |
| 4 | 17.058 | +2.709 | 2.03 | 20.29 |

Bytes roofline at N=1: 3.475 ms **[MEAS, M3.2]**. N=1 is at 2.4x of it, with 577 barriers (about 14.6 us per phase on average against about 6 us per phase of bytes time **[EST: 8.4/577 and 3.475/577]**).

Why the pass time matters (a consistency check of the M5.2 numbers). One verify round at k=1 yields 1 + a1 tokens (a1 = first-draft acceptance). Chat, V=32768: a1 = 0.668, N=2 pass 11.06 ms, draft call 0.44 ms **[MEAS, M5.2]**.

| pass time | tok/s, k=1 chat V=32768 **[EST: 1.668 / (T2 + 0.44)]** |
|---|---:|
| 11.06 ms (today) | 145.0 (measured 143.7) |
| 10.30 ms | 155.3 (+7.1%) |
| 10.00 ms | 159.8 (+10.2%) |
| 9.50 ms | 167.8 (+15.7%) |

(Percentages are against the modelled 145.0.) For math k=3, V=32768: 3.379 tokens per round, T4 = 17.06 ms, draft call 1.21 ms: 3.379 / 18.27 = 185.0 tok/s (measured 181.2). At T4 = 15.8 ms: 3.379 / 17.01 = 198.6 tok/s **[EST]**, +7.4%. So 1 ms off the N=2 pass is worth about +8 to +9% tok/s on chat/code, and 2 ms off the N=4 pass about +12% on math.

Exactness gates already in place: logit FNV hashes of replay positions 0..83, `chat_1 f61d92e2c0a6f839`, `code_1 ccdc8f9e4a2efeb5`, `math_1 a873629f6b1f9175`, identical for N=1..4 and identical to the M3.6 kernel **[MEAS, M3.7]**; ctest `gpu_window` (window vs sequential, rollback, position 2048) and `gpu_spec` (speculative output equals plain greedy).

## 2. (a) Where the N=1 to N=2 growth comes from

### 2.1 Per-group table

M3.6 `--prof` profile (chat_1, us per pass, sum of phases of a group as seen by WG 0, M3.6 kernel, pre-M3.7 barrier). N=1 uses the old per-token GDN code, N>=2 the register-resident GDN (`M36_GDN_MINN=2`), so the GDN row is not an apples comparison. Share = share of the sum of the group deltas (+2693 us).

| group | N=1 | N=2 | delta N=1→2 | share | N=1→4 delta |
|---|---:|---:|---:|---:|---:|
| hc (prep streams, down, up+mix+quant; 80 half layers x 3 phases) | 2196 | 2755 | +559 | 20.8% | +1460 |
| MoE gate/up + swiglu (expert union) | 687 | 1223 | +536 | 19.9% | +1884 |
| MoE down + combine | 845 | 1434 | +589 | 21.9% | +1356 |
| MoE router + top-8/shared gate-up + quantize hidden | 938 | 1238 | +300 | 11.1% | +646 |
| GDN qkvz + conv + beta | 1169 | 1508 | +339 | 12.6% | +1116 |
| GDN ssm_out | 618 | 768 | +150 | 5.6% | +551 |
| QSA q/k/v/idx GEMV | 451 | 558 | +107 | 4.0% | +390 |
| QSA prep + attention + o | 349 | 427 | +78 | 2.9% | +317 |
| head (output GEMV, hc) | 733 | 773 | +40 | 1.5% | +391 |
| PLE | 117 | 163 | +46 | 1.7% | +143 |
| GDN step (see caveat) | 620 | 569 | -51 | -1.9% | +342 |
| sum of group deltas | | | +2693 | | +8596 |
| reported profile total | 8611 | 11256 | +2645 | | +8484 |

The group sums exceed the reported totals by 112 us (N=1) and 160 us (N=2); the M3.6 report does not say why (probably overlapping accounting at group boundaries). The M3.7 timed delta (+2.637 ms) agrees with the profile delta (+2.645 ms) **[MEAS]**. MoE (the last three MoE rows) is 52.9% of the delta, the dense GEMV groups (qkvz, ssm_out, QSA, head) 24.5%, hc 20.8%.

### 2.2 What the MoE delta is made of

Union growth N=1→2 is 4.9 extra experts per layer **[MEAS]**. Taking about 0.9 MB per IQ2_XXS expert (the M3.6 estimate; not read from the file) gives 4.9 x 40 x 0.9 MB = about 176 MB, which is about 0.29 ms at 616 GB/s **[EST]**. Measured gate/up + down delta: +1125 us. So bytes explain about a quarter (N=3: 0.52 of 2.54 ms, 20%; N=4: 0.72 of 3.24 ms, 22% **[EST]**). The rest is tile structure: M3.6 found the MoE tile loops move expert bytes at only 200 to 300 GB/s even with all compute removed (N=4: gate/up 2554 → 1612 us, down 2130 → 1450 us, loads only) **[MEAS]**, and M3.7 found the same row pattern streams at about 580 GB/s net in a microbenchmark, so the loss is per-phase fixed cost plus too few bytes in flight per wave under a 256-VGPR cap (deeper rings spill: DEP=3 gate/up 682 → 907 us at N=1) **[MEAS]**. Compute is not zero: at N=4 about 1.7 ms of the 4.8 ms gate/up + down time **[MEAS, loads-only vs full]**; no such split exists for N=2 **[MISSING]**.

The small MoE phases (router GEMV, top-8, shared-expert gate/up, quantize hidden) grow by +300 us; per M3.4 this is router +91, top-8 + shared gate/up +62, quantize hidden +22 us (older kernel) **[MEAS]**; the rest is not itemised for the M3.6 kernel.

### 2.3 What the dense and hc delta is made of

Standalone, M3.1 (one-term activations, cold, batched, N=1 → N=2 us): attn_qkv_gate 33.04 → 33.8 (+2.3%), ssm_out 18.58 → 18.7 (+0.6%), attn_q 33.37 → 33.8 (+1.3%), hc_down 7.47 → 7.5, hc_up (Q6_K) 4.50 → 4.9 (+8.9%), head 709.9 → 721.9 (+1.7%) **[MEAS]**. In the window kernel (two-term, N=1 → N=2, M3.6): qkvz group +29%, ssm_out +24%, QSA GEMV +24%, hc +25%, head +5.5% **[MEAS]**. The head, which has hundreds of tile rounds, stays flat in both settings. The phases with only 2 to 13 tile rounds do not.

Two-term activations add some cost standalone too (M2.4: all-GEMV sum +9% at N=2, MoE dominated, dense K-quants worse at N=4). Taking +5% as the standalone-like scaling of the five dense groups (N=1 sum 5167 us: hc 2196, qkvz 1169, ssm 618, QSA gemv 451, head 733) gives +258 us, against the measured +1195 us. **Excess about 0.9 ms [EST; the 5% is my assumption]**, about a third of the N=1→N=2 growth. Candidate causes, none isolated by any measurement:

* **Tile rounds x per-round growth.** M3.4 measured a steady tile at 3.4 us (27 KB, 2 sequential iterations, then reduce and store; latency-bound) and 2 to 3 rounds per phase for the small phases. If a round grows by about 0.8 us from N=1 to N=2 and the qkvz GEMV has about 13 rounds, that is +11 us per layer, which matches the observed 11 us per GDN layer (339 us / 30) **[EST, consistent with the numbers, not a measurement]**.
* **Tile quantisation and idle workgroups (documented, not fixed):** hc down uses 34 of 60 WGs (272 rows / 8 per tile; tile 9.5 us at N=1, 16.4 us at N=4); hc up has 64 tiles for 60 WGs, so 4 WGs run two (19.6 us vs 17 us at N=4); QSA attention has 64 jobs for 60 WGs; GDN step uses 32 of 60 WGs (one per V head); ssm_out and attention-o have 2048 rows / 16 rows per tile = 128 tiles for 60 WGs, i.e. 3 rounds where 2.13 are needed **[MEAS for the first three (M3.6), EST for the last two from row counts]**. Because the per-tile time grows with N, every wasted round also grows with N.
* **x not staged in LDS:** hc down needs 10 B x 8192 = 82 KB at N=4, 41 KB at N=2, 61 KB at N=3 against the 20 KB stage (32 KB LDS limit), so it reads x from global memory at N>=2; M3.5 measured hc down 762 → 1457 us for N=1 → 4 and a regression at N=4 (462 → 688 us attn, 574 → 769 us ffn per 40 phases) **[MEAS]**.
* **Register spills in hot loops:** scratch per lane 200 / 848 / 688 / 296 B for N=1..4 (M3.6); disassembly in M3.4 showed scratch operations inside dense loops at N=2 and N=4. Whether the spills cost time is "not established" in M3.4, M3.5 and M3.6 **[MISSING]**.
* **Serial per-token epilogue work inside phases:** hc up lo-quantisation 0.5 → 3.7 us (N=1 → 4), conv/beta epilogue of qkvz, PLE inject (4 WGs loop over tokens, 14 → 30 us) **[MEAS for the first and last]**.

### 2.4 Other contributors

Bytes of the GDN ring: each extra token writes one more state snapshot, 66 MB written per token (plan section 4.3), about 0.11 ms at 616 GB/s **[EST]**; this is inside the GDN step group. QSA +78 us and PLE +46 us are small.

### 2.5 Data that is missing (and would change the ranking)

1. **No per-phase profile of the M3.7 kernel at N>=2** (the M3.7 profile is N=1 only). The M3.6 profile pre-dates the new barrier.
2. **No hot-vs-cold split at N>=2.** M3.4 re-ran G3 and R at N=1 only: 21.78 → 11.56 us and 17.42 → 8.55 us (this includes the I-cache, 1.1 to 1.55 us, so it is not a pure weight-cache effect).
3. **No isolated-vs-monolith comparison at N>=2** with the real tile code. M3.3 did it for N=1 only (85 to 93% of 616 GB/s isolated vs about 2x slower in the kernel). This is the single most informative missing number for the "split the monolith" question.
4. **No compute-only / loads-only split for the dense phases** at any N (the M3.5 `M35_MEMONLY` numbers were not kept; M3.6 did it for MoE at N=4 only).
5. **Spill cost:** never isolated (e.g. by compiling the same N=2 source with a smaller live set).
6. **MoE tile balance at N=2..4** (per-WG work times: `MAAVO_WGDUMP` exists, but only the N=4 hc/head results are reported).
7. **Expert size in the IQ2_XXS file** (the 0.9 MB is an estimate), and union sizes for prompts other than chat_1.
8. Dense two-term cost standalone at N=2 per shape (M3.1 is one-term).

## 3. A check on the compute side (why WMMA is not first)

The M3.6 report said the dense GEMVs at N=4 are at "the ALU / bandwidth balance point (6.7 B per cycle needed per CU against about 4.9 available)" **[EST in M3.6]**. A different back-of-envelope, same inputs: a GDN qkvz GEMV is 17.3 MB per layer (0.52 GB / 30, plan section 4.2 for IQ4_XS; same dense tensors in the IQ2_XXS file), about 0.51 M Q8_0-sized 32-weight blocks (an upper bound on instruction count). At about 14 instructions per (block, activation vector) (M3.6, 8 of them dot4) and 2N vectors (two terms), one lane per block, wave32: 0.51 M x 14 x 2N / 32 lanes = 0.446 M x N wave-instructions per layer; over 120 SIMDs at 1 instruction per clock and about 2.4 GHz that is **1.5 us x N [EST]**, against a phase of 39 us at N=1 and 50 us at N=2 [MEAS, 1169 and 1508 us / 30 layers]. Even at 2x this is well below the +11 us seen at N=2. LDS reads of x (2N vectors x 32 B per lane-block) add about 1.75 us x N [EST]. So issue throughput and LDS bandwidth do not explain the dense N-scaling; latency chains per tile round, tile counts, spills and fixed per-phase work do. This is why WMMA for the dense GEMVs is ranked low below.

A correction to the M3.6 reasoning about WMMA exactness. M3.6 (a) argued a WMMA version cannot be bit-identical because C tiles cannot reproduce the per-lane float accumulation order. That holds only if the float accumulation lives in the C tile. The dot per 32-block is an **integer** sum (int8 x int8 into int32, 32 terms, cannot overflow), and integer addition is exact in any order. WMMA can therefore compute the per-block (or per-sub-block) int32 dot (two k=16 WMMAs with C = 0), and the float epilogue (scale multiply, accumulate in the same block order, same xor-tree) can be left exactly as it is, extracting the int32 from the C registers. That would be bit-identical to the current kernel; it saves only the 8 dot4 of the 14 instructions, with half-empty B tiles (2N = 4..8 of 16 columns).

## 4. (b) Options, ranked

Gains are per pass, in ms off the N=2 / N=4 pass time, **all [EST]** with the basis given; "tier X" = bit-identical to the current hashes, "tier W" = window ≡ sequential for the new kernel but the engine output may differ from the old one at the 1e-7 level (needs the 10-chunk KL gate, 757 s, plus gpu_window/gpu_spec); see section 6.

| # | option | mechanism attacked | gain N=2 / N=4 (EST) | confidence | risk | exactness |
|---|---|---|---|---|---|---|
| 1 | Attribution harness (cold/hot x N x isolated/monolith, loads-only/compute-only) | decides everything below | none (enabler) | | low | n/a |
| 2 | Balanced row partition + hc/QSA/ssm_out tile fixes | tile quantisation, idle WGs | -0.15..-0.40 / -0.3..-0.8 | medium | low | X |
| 3 | Fuse GQ into the gate/up epilogue (32-row tiles) | 40 barriers + ramp per pass | -0.08..-0.20 / same | medium | low-medium | X |
| 4 | Dense tile pipelining probe at N<=2 | exposed load latency per round | 0..-0.30 / none | low | low | X |
| 5 | MoE: more bytes in flight without VGPRs (LDS landing, producer waves, wider WGs) | 200..300 GB/s tile loops | -0.2..-0.5 / -0.6..-1.5 | low-medium | high | X |
| 6 | Wider workgroups (12 waves per CU, or 30 WG x 512 with 64 KB LDS) | MLP, hc down x staging, barrier count | -0.2..-0.8 / -0.3..-1.0 | low | medium-high | X |
| 7 | Split the monolith into per-class kernels | spills, I-cache, noise floor | -0.3..+0.3 direct | low | medium-high | X |
| 8 | WMMA (exact integer partials) for MoE tiles at N>=3 | dot4 issue | -0.05..-0.2 / -0.3..-0.7 | low | high | X (with the float epilogue unchanged) |
| 9 | Cross-phase prefetch from dedicated streamer WGs | cold DRAM ramp | N-independent, up to -0.3..-0.6 | low | medium-high | X |
| 10 | Allow reassociation (tier W): K-split hc down, fp16 helper math | tile critical path | -0.1..-0.3 | low | medium | W |
| 11 | GDN: base state + rank-1 replay | state writes | <-0.05 / -0.1..-0.3 | low | high | X but changes rollback |
| 12 | Phase merges in the hc chain | 240 barriers | not possible exactly | | | |

### Option 1. Attribution harness (do first)

A spike in `bench/spikes/m3.8/` (modelled on `bench/spikes/m3.3` and `m3.7/stream_probe.hip`) that instantiates the real tile code (`gemv_v2.h`, `tiles_ep`, `moe_gu_run`, `moe_dn_run`, `a2_phase`) for: (i) one GDN qkvz-shaped phase, (ii) ssm_out, (iii) hc down + hc up + A0, (iv) MoE gate/up + down with a synthetic union of 8, 13, 17, 20 experts, each at N=1,2,3,4, in four conditions: cold (weights rotated through more than 64 MiB), hot (second run), loads-only, compute-only; plus the same phases in the real kernel via `--prof` (M3.7 barrier). Outputs a table: isolated vs monolith (the monolith effect), cold vs hot (the DRAM-ramp effect), loads-only vs full (compute exposure). This resolves missing items 1 to 5 and 8 of section 2.5. It needs the GPU, so run it; the harness is delivered as a script. Cost: about one session.

### Option 2. Balanced row partition and tile fixes

All of these are exact because rows are independent and the per-lane block order inside a row is unchanged (the M3.5 note "lane order of a row must stay" is respected: no K-splitting).

* hc down (272 rows, tile = 8 rows, 34 of 60 WGs): use 5 rows per WG (5 of 8 waves busy), giving 55 tiles in a single round with 37% fewer bytes per WG (43.5 KB vs 70 KB). Basis: M3.6 per-tile times 9.5 us (N=1) and 16.4 us (N=4); if the tile time falls by about 25% (the latency part stays): -2.4 us (N=1) and -4 us (N=4) x 80 = -0.19 / -0.33 ms **[EST]**.
* ssm_out and attention o (2048 rows, 128 tiles of 16 rows = 3 rounds for some WGs): contiguous slices of ceil(2048/60) = 35 rows per WG, distributed over the 8 waves; 5 rows per wave against 6 today (2.13 average rounds vs 3): about -17% on the ssm_out phase = -100 us at N=1, more at higher N **[EST]**.
* hc up: 64 tiles for 60 WGs. Either split the GEMV part finer (the quantisation blocks of the mix output are 32-wide, so the tile of the *mix/quant* part must stay 32) or let the four extra tiles run on WGs that ended the previous phase early; M3.6 stamps show 17 vs 19.6 us at N=4, about 0.2 ms over 80 phases **[EST from MEAS]**.
* QSA attention: 64 jobs on 60 WGs (4 WGs run two): 204 us at N=4; bounded at about -0.07 ms.
* An audit of the tile count of every one of the roughly 20 phase types against 60 is missing and is part of the task.

Not exact and therefore not in this option: splitting a row's columns across waves or WGs.

### Option 3. GQ fused into the gate/up epilogue

The quantisation unit is one 32-element block of the hidden vector (`quant_wave`, one wave, lane = element). Gate/up tiles are 8 rows (one per wave), epilogue = swiglu into `moe_h` (floats). If a WG owns 32 consecutive hidden rows of an (expert) for all its tokens (4 tile rounds in a row), the 32 hidden values of each (expert, token) block are complete in that WG, so after one `__syncthreads` a wave per token can quantise them with the same `quant_wave`/`put_q` call, bit-identical, with no GQ phase and no barrier. The shared-expert hidden (the second half of GQ today) has to move the same way, into the phase that computes it. GQ costs 130 / 152 / 209 / 263 us at N=1..4 (M3.4 table); the fused version adds about 0.5 to 1 us per tile row **[EST]** (40 layers: 20 to 40 us). Net **-80..-200 us [EST]**, independent of N, so it lowers both ends of the speculative trade-off (1 to 2%).

### Option 4. Dense tile pipelining at N<=2

`gemv_pipe` for dense jobs (`MAAVO_PIPE_DENSE_MAXN`) exists and was only evaluated at N=4 (25.4 vs 19.3 ms: registers and code size blow up) **[MEAS]**; for Q8_0 jobs M3.6 found the pipelined loop worse at every N. It was never measured for the K-quant dense jobs (qkvz Q5_K, head Q6_K) at N=1 and N=2 **[MISSING]**. The N=1 kernel has far fewer live registers than N=4, so the result may differ. A flag flip and a whole-pass A/B (the build noise is about 0.2 ms, so use the interleaved 12-run protocol), no new code. Gain 0 to -0.3 ms at N=2 **[EST, wide because untested]**.

### Option 5. MoE: bytes in flight without registers

The structural diagnosis (M3.6, M3.7): a gate/up tile has one wave per row; an IQ2_XXS row of 2048 columns is 528 B, so a wave has about 0.5 KB in flight, a WG about 4 KB, 60 WGs about 250 KB. Little's law at about 1 us loaded latency needs about 600 KB for 616 GB/s **[EST]**; this matches the measured 200 to 300 GB/s at N=4 and the 580 GB/s in the microbenchmark where each wave issues many independent loads. More bytes per wave are blocked by the 256-VGPR cap (DEP=3: scratch 608 B, slower). Three ways to get more bytes in flight without VGPRs:

* **LDS landing (LDS-DMA).** If gfx1101 has a global-to-LDS load (the `buffer_load ... lds` / `global_load_lds` family), the data bypasses VGPRs and the landing buffer is LDS. I did **not** verify that gfx11 has it (gfx9 does; gfx12 adds an async form). It can be checked with no GPU: assemble a one-line `global_load_lds_dwordx4` with `llvm-mc --triple=amdgcn -mcpu=gfx1101`. If it does not exist, a producer wave must go through VGPRs (load, then `ds_write`) and the data occupies VGPRs while in flight, which gains nothing in registers; only a dedicated low-register kernel (option 7) would then help.
* **Producer/consumer waves.** One or two of the 8 waves stream the expert rows of the next tile units into an LDS ring (about 12 KB of the 32 KB limit; x is staged in the same 20 KB region today, so the ring has to share or shrink it), the other waves compute from LDS. Synchronisation inside a WG is only `s_barrier` (no named barriers) or LDS flag polling. Because VGPR allocation is per kernel, producer waves do not lower the register cap; only LDS-DMA would make them cheap.
* **More waves** (option 6).

Gain **[EST]**: memory-only gate/up + down at N=4 takes 3.06 ms against a 1.2 ms bytes ideal (M3.6 estimate), so there is up to about 1.9 ms of structure loss plus 1.7 ms compute; recovering a third to a half of the structure loss gives about -0.6..-1.0 ms at N=4 and, scaled by the union ratio, -0.2..-0.4 ms at N=2. Two earlier attempts at restructuring (M3.6, M3.7 mo2/mo3, deeper rings, flood prefetch) were all negative, hence "low-medium confidence, high risk".

### Option 6. Wider workgroups

Currently 60 WG x 256 threads = 8 waves per CU = 4 per SIMD at 256 VGPRs. I do **not** know the VGPR file size for gfx1101 (my recollection is 192 KB per SIMD for RDNA3, which would allow 6 waves per SIMD at 256 VGPRs; **unverified**). The `-Rpass-analysis=kernel-resource-usage` output the earlier tasks already used prints the occupancy, so it can be read with no GPU. If 6 waves per SIMD are possible:

* 60 WG x 384 threads (12 waves per CU): +50% bytes in flight with the same per-wave registers, same 32 KB LDS per WG. The code has many hard-coded 256/8-wave assumptions (`bidx = wg*8 + w`, `s_cv[kWMax*8]`, `for (i = t; i < kE; i += 256)`, `launch_bounds(256)`, tile = 8 rows), so this is a parametrisation job, not a flag.
* 30 WG x 512 threads in WGP mode, with the 64 KB LDS of one WGP per WG (the user-stated 64 KB per WGP is consistent with the cooperative-launch limit of about 32 KB per WG at 2 WG per WGP; the origin of the limit is undocumented, query `hipDeviceAttributeMaxSharedMemoryPerMultiprocessor` to check). That halves the barrier participants (30 vs 60), lets hc down at N=2 and N=3 stage x (41 KB and 61 KB of the 64 KB), and gives the MoE tiles 16 waves of loads per WG. Cost: s_barrier across 16 waves, fewer independent WGs for tile rounds (each WG has twice the work; quantisation per WG gets coarser).

Gain **[EST]**: -0.2..-0.8 ms with low confidence (if the phases are latency-bound, more waves hide it; M3.4 says the dense loop is "latency-bound, not bandwidth-bound"). The microbenchmark `stream_probe` can test the wave count and ring depth effect on the real row pattern without touching the kernel.

### Option 7. Splitting the monolith

Facts: one kernel at the 256-VGPR cap, 200 / 848 / 688 / 296 B scratch for N=1..4, 181 to 249 KB of code against a 32 KB I-cache (about 1.1 to 1.55 us per phase when cold), and a ±0.2 ms build-to-build noise from register allocation that hides every change below that **[MEAS]**. Measured launch costs: 2.61 us per empty launch back to back, 1.04 us per node in a hipGraph chain of 400 (1041 us / 400), persistent barrier 0.74 us (M0.2) **[MEAS]**.

A split cannot raise the VGPR cap (still 256), it only removes the other classes' live state and code, and a separate code object per class cannot be called from a running kernel (no indirect cross-object calls), so each class is its own launch. Per-layer-type kernels (GDN layer, QSA layer, MoE half, head) are 41 to 120 launches per pass: 0.1 to 0.35 ms of launch floor **[EST: 41..120 x 2.6..2.9 us]**, comparable to the best-case gain. The existing hand-written barrier does not need cooperative launch if the grid is within residency (the harness already has a non-cooperative window mode), and per-class kernels could use different grid sizes (e.g. 120 WGs for the head and dense classes), which would deliver the wave-count benefit of option 6 per class. Main value: it ends the noise floor, so changes of 0.05 to 0.1 ms become measurable, and it lets option 5 use all registers for a ring. Direct gain **-0.3..+0.3 ms [EST]**; I would only do it if option 1 shows a large monolith effect.

### Option 8. WMMA

See section 3: dense instruction issue is not the bottleneck by my estimate, so the dense GEMVs gain close to nothing. For the MoE tiles at N>=3 the compute is about 35% of the phase time (loads-only vs full, M3.6) and WMMA (A = 16 weight rows, one row per lane, B = the 2N activation columns from LDS, k=32 as two WMMAs, integer partials extracted for the unchanged float epilogue) could remove the 8 dot4 of 14 instructions. Needs weights in a lane-per-row register layout (the maavo pack may be repacked for it, D3, lossless) and a uniform-token B tile (1.6 routed tokens per expert on average at N=4, so most B tiles are 2..4 columns of 16). Gain -0.3..-0.7 ms at N=4, -0.05..-0.2 ms at N=2 **[EST]**; risk high because it duplicates seven format-specific scale paths and adds registers to a kernel that already spills.

### Option 9. Streamer WGs for the next phases

Idea: a few WGs (or waves) that do nothing but touch the weights of phases k+1.. ahead so the compute WGs hit the Infinity Cache. Support: N=1 DRAM utilisation is about 41% (3.475/8.4), the M3.4 hot re-run halved two phases (but includes the I-cache part), M3.7 p3 showed the receiving phases gain 1.5 to 2 us each. Against: p1 to p4 (issue cost on the critical path, +0.43..+0.66 ms), flood (+0.2..+1.2 ms), and idle-WG prefetch (M3.6: -0.19 ms at N=4, +0.05..+0.06 at N=1/2, +0.5 for more targets) were all negative or neutral, so the benefit is not established and the concern is that extra traffic slows the current phase. It is N-independent, so it does not flatten the pass. The attribution harness (hot vs cold at N>=2) gives the upper bound before any build; until then not recommended.

### Option 10. Reassociation (tier W)

Allowing a different float summation order (K-split of a row across waves or WGs, a different lane-slot tree) would let hc down use all 60 WGs and halve its critical path, and would remove the tile-quantisation restrictions of option 2. Window ≡ sequential holds as long as N=1 uses the same code, but the output differs from the current engine at about 1e-7 and needs the KL gate. A design decision, not an implementer decision; gain **-0.1..-0.3 ms [EST]**; not needed for the first step.

### Option 11. GDN per-window algorithm

The step is already register-resident for N>=2 (M3.6: N=4 1651 → 962 us) and flat from N=1 to N=2 (620 vs 569 us). Remaining: about 6 us per layer of epilogue and 3.7 us per token of recurrence **[MEAS]**, only 32 of 60 WGs busy. "Base state plus rank-1 records" would remove (N-1) snapshot writes (0.11 ms per extra token **[EST]**) but changes rollback semantics and replays work; the N=2 gain is below the noise floor. Not recommended now.

### Option 12. Fusing phases in the hc chain

Per half layer the chain is [block end] → A0 (residual update, RMSNorm statistics over 2048 per stream, two-term quantisation) → A1 (down, 272 rows x 8192 cols, 2.4 MB) → A2 (up, mix, quantise) → block. Every step needs the complete result of the previous one from all WGs (the norm needs the full stream; the down GEMV needs the full quantised 8192-vector), so a barrier is needed each time, unless the previous step is recomputed redundantly (the M3.2 prologue, 1.5 ms, which cost more than the barrier). I found no exact fusion here, and the producer/consumer counters of M3.7 step 4 (never tried) do not help because every consumer needs data from every producer. The 240 barriers (42% of 577) stay. The only remaining hc levers are the tile fixes in option 2 and, under tier W, option 10.

## 5. (c) Recommended next task: M3.8 "attribute, then balance and fuse"

### 5.1 Why this and not the structural options first

The evidence in hand cannot separate the monolith effect from tile arithmetic, and four of the last five kernel tasks (M3.5, M3.6, M3.7 and their sub-experiments) ended with many negative results inside the monolith. Options 5, 6 and 7 are large and gated on facts that cost almost nothing to establish (GPU-free checks plus one harness). Options 2, 3 and 4 are exact, small, and independent of those facts. So: measure, then do the safe changes, then decide on the structural ones with data.

### 5.2 Steps

**A. GPU-free checks (first hour, no GPU, no build of the engine):**
1. Assemble-test a global-to-LDS load for gfx1101 (option 5).
2. Read the occupancy (waves per SIMD at 256 VGPRs) from the kernel-resource-usage remark of the current build, and the LDS limit from `hipDeviceGetAttribute` (allowed while the server runs) (option 6).
3. Audit tile counts: for each of the roughly 20 phase types, rows, rows per tile, tiles, rounds on 60 WGs. Output a table; this is a read of `window_common.h` plus the tensor shapes in `docs/spec`.

**B. Attribution harness (GPU with the server stopped and no other benchmark running):** option 1. Deliverable: `bench/spikes/m3.8/` source, a run script, and the attribution table (isolated vs monolith, cold vs hot, loads-only vs full, per N and phase type). Decision rules, set now so the result is not argued afterwards:
* if isolated N=2 is within 5% of isolated N=1 and the monolith N=2 is more than 15% above N=1 for the dense phases, the monolith (spills, layout, fixed costs) is the cause: do option 7 for the dense classes;
* if hot N=2 is much cheaper than cold N=2, the cold ramp is the cost: option 9 is worth a trial;
* if the isolated MoE gate/up at N=2..4 with an LDS ring (spike only) reaches 450 GB/s or more, do option 5; otherwise drop it.

**C. Exact changes, each behind a macro and A/B'd on the whole pass per instantiation (M3.6 protocol: interleaved, 12 run-medians, keep a change per N only if it wins at that N):**
1. Balanced row partition and tile fixes (option 2): hc down, ssm_out, attention o, hc up, QSA attention.
2. GQ fused into the gate/up epilogue, including the shared expert (option 3).
3. Dense pipelining probe for K-quant dense jobs at N<=2 (option 4).

### 5.3 Exactness constraints (hard)

* Tier X: for each kept change, the logit hashes `f61d92e2c0a6f839` (chat_1), `ccdc8f9e4a2efeb5` (code_1), `a873629f6b1f9175` (math_1) are identical for N=1..4 (`scripts/bench/m3_7_hash.sh`, 0 argmax mismatches vs sequential), plus ctest 11 of 11 including `gpu_window` and `gpu_spec`. No float re-association: per-row lane-slot block order, term order (term 0 then term 1) and the xor trees stay.
* If a change is wanted that breaks this (option 10), it becomes a separate reviewed step: window ≡ sequential of the new kernel at N=1..4 (same hash-per-N test), plus the 10-chunk KL gate (mean KLD <= 0.021615, top-1 >= 96.590%; today 0.002271, 98.8617%) **[MEAS, gate and current values M3.4]**.
* No change to rollback semantics (5-slot ring, `rollback` rules) and no change to the tail positions rules (position 2048 top-k test must pass).
* Whole-pass A/B only (build noise about ±0.2 ms): a change of less than 0.2 ms is accepted only if it wins in at least 10 of 12 interleaved run-medians at that N, or is shown in the per-phase profile and in the N=1..4 totals together.

### 5.4 Measurable targets (estimate-based; interleaved A/B vs the M3.7 kernel built the same session, 12 run-medians, chat_1/code_1/math_1)

| N | M3.7 today (ms) | must (ms) | stretch (ms) | basis (EST) |
|---|---:|---:|---:|---|
| 1 | 8.40 | <= 8.45 | 8.2 | no regression beyond noise; option 3 and tile fixes help a little |
| 2 | 11.04 | <= 10.3 (-0.7) | 9.9 | options 2 + 3 + 4: -0.15..-0.4, -0.08..-0.2, 0..-0.3 |
| 3 | 14.35 | <= 13.2 (-1.15) | 12.6 | N=2 gains plus the N=3/4 tile fixes |
| 4 | 17.06 | <= 15.8 (-1.25) | 15.0 | options 2 + 3 (N=4: -0.3..-0.8, -0.1..-0.2) |

Expected speculative effect if the must targets hold **[EST]**: chat/code k=1 about +7%, math k=3 about +7% over the M5.2 numbers (section 1). If option 1 shows a large monolith or ramp effect, the structural options (5, 6, 7) are the route to the 9.5 ms regime (+15% on chat k=1); that is a follow-up task, M3.9, scoped by the M3.8 attribution table.

### 5.5 Not in M3.8

WMMA (option 8), producer-wave rings (option 5, except as a spike), streamer WGs (option 9), reassociation (option 10), GDN rank-1 (option 11): either gated on the attribution results or ranked below the noise floor for N<=2.

## 6. Things I did not verify

* LDS-DMA on gfx1101, VGPR file size and the waves-per-SIMD limit, the origin of the 32 KB LDS limit: all stated as unverified above; each has a GPU-free check in 5.2.A.
* The 0.9 MB per IQ2_XXS expert (M3.6's own estimate), hence the 0.29 / 0.52 / 0.72 ms bytes figures.
* The standalone-like +5% dense scaling (section 2.3) is my assumption; M3.1 is one-term and cold, so the 0.9 ms "excess" has a wide error bar (roughly 0.6 to 1.1 ms for +10% to 0% standalone scaling).
* Tile quantisation figures for ssm_out and attention o (derived from row counts and the 16-row tile of the current RPW) were not read from the dispatch code; the audit in 5.2.A.3 settles them.
* All target numbers in section 5.4 are estimates built from the estimated ranges in section 4; they are not extrapolations of a measured trend.

Files touched by this task: this document only. `docs/archive/MASTER_PLAN.md`, sources and results are untouched; nothing was run on the GPU.
