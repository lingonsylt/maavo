# Task M6.6b report: chunked (WMMA) GDN prefill scan

Model UD-IQ4_XS, expert cache mode, chunk 4096, RX 7800 XT (gfx1101). Build `build_m66b` (uncommitted tree on fb541a3). Every number below is from a log in
`bench/results/m6.6b/` or from a `maavo_gpu_tests` run quoted here. Nothing is rounded beyond what the logs print.

## Summary

- `pf_gdn_c1` + `pf_gdn_c2` replace the per-token GDN scan with a chunked WY / UT formulation, 64-position sub-chunks, all products on WMMA (F16 operands, F32
  accumulation, F32 state).
- Kernel level, one 4096-token chunk of one layer: **0.969 ms** (c1 0.405 + c2 0.559) against **2.917 ms** for `pf_gdn_scan3_k4`.
- GDN scan phase, from the paired runs: 16K **361.7 → 126.5 ms**, incremental 8K@49K **179.1 → 63.0 ms**, 4K 88.5 → 31.8 ms, 32K 720.5 → 252.5 ms.
- Wall time, paired A/B: 4K **-53.82 ms** [-55.68, -51.96] (valid). 16K -213.61 ms, 8K@49K -104.61 ms, 32K -422.78 ms. These three are INVALID under the load rule
  (the 1-minute load passed 3 during the batch); the quiet rerun command is below.
- KL gate pass (0.012239 / 97.6063 %). Needles 6 of 6. Deterministic: two 16K dumps are bit-identical.
- **Not met: the exactness rules for cuts.** The chunked form is bit-identical across cuts at multiples of 64 positions only. A prefix-cache resume or a prefill() split
  anywhere else rounds differently from one uninterrupted run. The prefix replay gives **1 of 5 turns identical** (`MAAVO_PF_GDNC=0`: 5 of 5). The existing M6.3 test
  `prefill_split_identity` fails with the chunked path on. This is a design question; see "Decision needed".
- So the chunked path is **opt-in** in this tree: `MAAVO_PF_GDNC=1`. The default stays the M6.5 path (`pf_gdn_scan3_k4`).

## Algorithm

The recurrence of `pf_gdn_scan`, per value head j (32), key head kh = j mod 16, state S (128 value columns x 128 keys), per token t:
decay S by gamma_t = exp(g_t), then the delta update with beta_t. Over a sub-chunk of 64 rows with state S0 before it, G_t = the inclusive sum of the decay exponents
of the sub-chunk up to t, and all matrices indexed by rows t, s of the sub-chunk:

- A[t][s] = beta_t exp(G_t - G_s) (k_t . k_s) for s < t; Tm = (I + A)^-1 (lower triangular, unit diagonal).
- P[t][s] = exp(G_t - G_s) (q_t . k_s) for s <= t.
- R = diag(beta) (V - diag(gamma) K S0^T); U = Tm R. Row t of U is the delta beta_t (v_t - S~_t k_t) of the per-token form.
- O = diag(gamma) Q S0^T + P U (times 1 / sqrt(128)); S = gamma_last S0 + sum_s exp(G_last - G_s) u_s k_s^T.

The two kernels:

- **`pf_gdn_c1`** (parallel; grid 16 key heads x sub-chunks, the key heads fastest, 256 threads). Converts q, k of the sub-chunk to F16 (writes Kh, Qh and the
  transposed KhT), computes K K^T and Q K^T on WMMA (shared by the two value heads of the key head), the decay prefix sums, and the masked, decayed A and P. Then it
  forms Tm = (I + A)^-1 by F32 forward substitution: one column per thread, right-looking in blocks of 16 rows, with A held transposed in LDS so that a row gives
  16 coefficients as 4 broadcast float4 reads. Writes Tm and P (the 10 lower 16 x 16 tiles, F16) and gamma_t, exp(G_last - G_t), beta_t (F32).
- **`pf_gdn_c2`** (sequential over the sub-chunks; grid 32 value heads x 4 blocks of 32 value columns, 128 threads). Wave w owns rows 16w..16w+15: Y = K S0^T,
  Z = Q S0^T, R, U = Tm R and O. It also owns 4 state tiles, held in F32 in WMMA accumulator layout and rounded to F16 only as an operand. A sub-chunk costs three LDS
  barriers. The global inputs of each phase (fragments, v, scalars) are loaded as one batch before the barrier that precedes the phase.

The aligned sub-chunks are the heart of it. Sub-chunk c holds the absolute positions 64c .. 64c+63 (a0 = pos0 mod 64 padding rows in front of the first). Padding rows
have q = k = v = 0, beta = 0 and decay exponent 0, so they add exact zeros everywhere. A call cut at a multiple of 64 therefore gives the same bits as one
uninterrupted run. A cut elsewhere does not (see "Decision needed").

How c2 got from 2.10 ms to 0.559 ms per 4096-token chunk (micro benchmark `prefill_perf_scan`, best of 20, each step measured):

| step | c2 ms |
|---|---|
| first version: 8 waves / 256 threads, K^T staged in LDS per sub-chunk; 247 VGPRs and 41.7 KB LDS allow 2 blocks per WGP, so the 128 blocks run in 3 rounds | 2.101 |
| c1 also writes KhT (no LDS staging); LDS 23.3 KB; 127 VGPRs (`waves_per_eu` 10): all 128 blocks resident | 0.861 |
| batched loads with 8 waves (spills at the 144-VGPR budget: 308 B of scratch) | 1.357 (rejected) |
| 4 waves / 128 threads, 256 VGPRs, per-wave batched loads, 3 barriers per sub-chunk (this version) | 0.559 |

The ISA of the 8-wave version showed every global WMMA fragment load followed by `s_waitcnt vmcnt(0)`, and every v load in its own branch. That is about 30 dependent
round trips per sub-chunk. c1 went from 0.83 to 0.376 ms when I made the key heads fastest in its grid: the 16 key heads of one sub-chunk read the same token rows.
It is 0.405 ms with the KhT write.

`lds_sync()` (workgroup fence on LDS only + `s_barrier`) replaces `__syncthreads()` in c2. The ISA has `s_waitcnt lgkmcnt(0)` before each `s_barrier` and no vmcnt wait,
so outstanding global loads stay in flight across the barrier.

## Numerics and exactness

The unit test `prefill_gdn_chunked` (new) runs T in {1, 37, 64, 100, 200, 300} at pos0 in {0, 77, 64, 13, 63, 5}, weak (exponents in [-0.5, 0]) and strong ([-5, 0])
decay. It compares state and output (4 heads, all columns) against an F64 per-token recurrence:

| decay | worst output rms relative | worst state rms relative | worst against `pf_gdn_scan3_k4` (all heads) |
|---|---|---|---|
| weak | 4.715e-04 | 3.691e-04 | 4.654e-04 |
| strong | 4.405e-04 | 3.663e-04 | 4.562e-04 |

The error is the F16 rounding of the WMMA operands (q, k, S0, R, U, Tm, P). The state stays F32. The test also checks:

- determinism and in-place S_in = S_out;
- cuts at 128 and 192: 0 differing state and output values (bitwise);
- the cut at 138 (not a multiple of 64): 0 state values differ, but 261,835 output values (weak) and 27,547 (strong) do, rms relative 1.217e-04 and 2.706e-05.

End-to-end gates (logs in `bench/results/m6.6b/`, chunked path on):

| check | result | log |
|---|---|---|
| KL gate (`maavo-run --exec window --experts cache --ctx 4096 --kl-base .../base.kld`, 20,470 positions) | mean KLD **0.012239**, top-1 **97.6063 %** (gate <= 0.021615, >= 96.590 %): pass | `kl.log` |
| Needles, 32K and 64K, depths 0.1 / 0.5 / 0.9, F16 KV | **6 of 6 found** | `needle.log` |
| Determinism, two 16K dumps (last 256 positions) | KL 0, max \|logit diff\| 0, 256/256, greedy continuation identical over 256 | `cmp_ab.log` |
| Prefix replay (`--mode prefix --ctx 32768 --kv-int8 0 --chunk 4096 --prefix-mib 2048`) | **1 of 5 turns identical**: fail (top-1 of the first token the same in all 5) | `prefix.log` |
| Same with `MAAVO_PF_GDNC=0` | 5 of 5 identical, max \|logit diff\| 0 | `prefix0.log` |
| ctest `prefill_split_identity` (M6.3) | fail: split 138 + 202 differs in 248,320 of 248,320 logits, resume at 200 in 248,319; chunks of 64: 0 | `ctest_chunk1.log` |
| Speculation exact against plain decode (`gpu_spec`, `gpu_spec_sampling`) | passed with the chunked path on | `ctest_chunk2.log` |

The prefix replay resumes at 1510, 4298, 7120 and 9814: the end-of-prefill checkpoints of the previous turns, none of them a multiple of 64. Turns 2 to 5 give
first-token max |logit diff| 1.599 / 1.793 / 4.124 / 2.537 and KL 3.282e-03 / 6.184e-03 / 6.124e-02 / 5.986e-02. Their generated 48 tokens differ.

For scale: a 16K dump with the chunked path against `MAAVO_PF_GDNC=0` (last 256 positions) gives mean KL 0.349036, top-1 221/256 = 86.328 %, max |logit diff| 15.0710,
greedy continuation first different at token 43 (`cmp_gdnc0.log`). This is the same order as earlier accepted last-bit changes at 16K: M6.4 against M6.3
0.355370 / 89.062 %, M6.5 against M6.4 0.338530 / 88.672 %.

The speculation path (decode window kernels) and the MTP fill do not use these kernels. The GDN conv state is untouched (`pf_gdn_conv` is unchanged). The state handed
to decode is the F32 S_out of the last position, in the same ring slot and layout as before. The M6.3 odd-position rule is about the paired attention kernels and does
not involve GDN; the 64-alignment rule above is the GDN analogue.

## Decision needed

A resume or split at position P that is not a multiple of 64 cuts a sub-chunk in two. The uninterrupted run evaluates rows 64c..64c+63 in one WY step from S_{64c}. The
cut run evaluates 64c..P-1 from S_{64c}, then P..64c+63 from S_P. Mathematically equal, rounded differently. No GDN-local change can fix this: the cut run no longer
has S_{64c} or the rows before P. Options I see:

1. **Aligned end-of-prefill checkpoints** (engine, `Prefiller` run loop and the chunk hook). With the prefix cache on, cut the last chunk of a prefill() call at the
   last multiple of 64, as `lone_last` does for odd ends today, and take the end checkpoint there. A resume then re-prefills up to 63 extra tokens in its first chunk.
   That position is even, so it also satisfies the M6.3 pairing rule. Cost: one extra small chunk per prefill() call, not measured. "continue" (`restore_plan`) would
   need hs % 64 == 0 to be exact.
2. **Exact resume at any position**: the checkpoint keeps S at the last aligned position A plus the GDN inputs of rows A..P-1 (q, k as F16, which c1 rounds to anyway;
   v, beta, decay as F32). The first call after a restore feeds them as the head of the first sub-chunk. That is about 1.6 MB per layer at 63 rows, about 47 MB per
   checkpoint for 30 layers, plus a second state copy, since park / continue still need S_P. This touches the checkpoint, park and restore code in engine.cpp.
3. **Relax the rule** for unaligned resumes (aligned resumes stay bit-identical) and accept last-bit differences of the size above.

Until then the chunked path is opt-in (`MAAVO_PF_GDNC=1`), and the default tree passes `prefill_split_identity` and the prefix replay as before.

## Speed: paired A/B (`MAAVO_PF_GDNC` 0 = A: `pf_gdn_scan3_k4`, 1 = B: chunked)

One process per case, ABBA order, one untimed warm-up per arm (`scripts/bench/m66b_ab.sh`, which wraps `m65_run.sh` with output in `bench/results/m6.6b/`). The board
sat at its 211–212 W power cap in every batch.

| case | A median | B median | mean B - A | 95% CI | pairs | load start / end | sclk median | valid | log |
|---|---|---|---|---|---|---|---|---|---|
| 4096 cold | 1064.6 ms = 3,847.6 tok/s | 1011.9 ms = 4,048.0 tok/s | -53.82 ms (-5.053 %) | [-55.68, -51.96] | 6 | 2.18 / 2.87 | 2354 MHz | yes | `ab1_4k.log` |
| 16384 cold | 4491.5 ms = 3,647.8 tok/s | 4276.5 ms = 3,831.2 tok/s | -213.61 ms (-4.758 %) | [-217.46, -209.76] | 6 | 2.87 / 3.35 | 2302 MHz | **INVALID** (load > 3) | `ab1_16k.log` |
| 8192 at 49,152 | 2410.5 ms = 3,398.5 tok/s | 2306.8 ms = 3,551.3 tok/s | -104.61 ms (-4.340 %) | [-111.92, -97.31] | 5 | 2.99 / 3.72 | 2331 MHz | **INVALID** (load > 3) | `ab1_incr.log` |
| 32768 cold | 9082.5 ms = 3,607.8 tok/s | 8659.3 ms = 3,784.2 tok/s | -422.78 ms (-4.657 %) | [-433.56, -411.99] | 3 | 2.87 / 3.73 | 2324 MHz | **INVALID** (load > 3) | `ab1_32k.log` |

The next token after the prompt is the same in both arms in every case: 26 (4K), 535 (16K), 24 (incremental), 96158 (32K). Other agents' jobs pushed the
1-minute load above 3 during three of the four steps. The paired sd stayed small (3.67, 5.89, 4.34 ms), but under the rule those three need the quiet rerun:

    scripts/gpu_run.sh scripts/bench/m66b_ab.sh build_m66b quiet s4 s16 s32 incr

## GDN scan phase against the floor

Per-phase event ticks of the last run of each arm (`scripts/bench/m64_ceiling.py ... --ab A|B`; `ceil_16k_{A,B}.md`, `ceil_incr_{A,B}.md`). The "floor" column of the
script is the VALU floor of the sequential form (43.7 ms at 16K: 4 operations per state element, 48 KB per token per layer). The chunked form moves more bytes. I
computed its own floor the same way (each byte once from DRAM at 616 GB/s; WMMA at 512 FLOP/clk/CU x 60 CUs). That is 84,992 bytes per token per layer:

- c1: q, k F32 reads; Kh, KhT, Qh F16 writes; Tm, P, scalar writes.
- c2: v F32 reads; Kh, Qh, KhT, Tm, P, scalar reads; o F32 writes.
- WMMA: 2.029 TFLOP at 16K.
- The c1 and c2 traffic figures (85 KB per token per layer, 0.229 ms of DRAM time for c1 at T = 4096) are computed, not measured.

| case | A: scan3_k4 | B: chunked | VALU floor (sequential form) | chunked-form floor: DRAM (WMMA alone) | chunked floor / B |
|---|---|---|---|---|---|
| 4096 | 88.5 ms | 31.8 ms | 10.9 ms | 16.95 ms (7.02 ms at 2354 MHz) | 53.3 % |
| 16384 | 361.7 ms | 126.5 ms | 43.7 ms | 67.82 ms (28.70 ms at 2302 MHz) | 53.6 % |
| 8192 at 49,152 | 179.1 ms | 63.0 ms | 21.9 ms | 33.91 ms (14.17 ms at 2331 MHz) | 53.8 % |
| 32768 | 720.5 ms | 252.5 ms | 87.5 ms | 135.63 ms (56.85 ms at 2324 MHz) | 53.7 % |

The chunked floors are computed per case with that batch's sclk median (WMMA part); the 4K and 32K phase times are from `ab1_4k.log` and `ab1_32k.log`. The 43 ms figure in the task is the VALU floor of the sequential
form. The chunked form cannot reach it without cutting its traffic: it rereads q, k, v as F32 and writes o as F32.

What is left, from the micro benchmark: c1 0.405 ms, against 0.229 ms for its DRAM traffic (computed: 34,432 bytes per token). Its LDS (60 KB) allows 2 blocks per WGP, and the forward substitution runs
on 4 of 8 waves. c2 0.559 ms is still sequential latency: 64 sub-chunks x 3 barriers. A per-head fusion of `pf_gdn_norm` into c1 (F16 q, k straight from the norm)
would remove 32 KB per token per layer of traffic. I did not try it: it changes `pf_gdn_norm`'s output contract.

## Tests

- New `prefill_gdn_chunked`: against F64 and `pf_gdn_scan3_k4`, determinism, in place, aligned and unaligned cuts (numbers above). The final run passes.
- `prefill_perf_scan` (MAAVO_PF_PERF=1) also times c1, c2 and both at pos0 0 and 13. Final build: c1 0.405 ms, c2 0.559 ms, both 0.969 ms (pos0 0); 0.408 /
  0.569 / 0.985 ms (pos0 13); `pf_gdn_scan3_k4` 2.917 ms in the same run.
- While iterating: `maavo_gpu_tests prefill_gdn` only.
- `ctest -L quick`: 7 of 7 passed (`ctest_quick.log`).
- `ctest -L full`, chunk 1 (all but `gpu_spec`, `gpu_cache`, `server_api`, `gpu_spec_sampling` and the quick-only tests), **chunked path on by default at that
  time**: 8 of 9 passed. `gpu_prefill` failed in `prefill_split_identity` (above); every other `gpu_prefill` case passed (`ctest_chunk1.log`).
- Chunk 2 (`gpu_spec`, `gpu_cache`, `gpu_spec_sampling`), chunked path on: 3 of 3 passed (`ctest_chunk2.log`, 735.72 s). `server_api` passed in the quick run.
- After making the path opt-in (default `MAAVO_PF_GDNC=0`, final build): `gpu_prefill` passed, including `prefill_split_identity` and `prefill_gdn_chunked` (`ctest_prefill_final.log`, 21.02 s). The A/B, KL, needle, prefix and dump runs above ran on the build where the chunked path was the default, or set it explicitly (`--prefill-ab MAAVO_PF_GDNC:0:1`, `MAAVO_PF_GDNC=0` in `prefix0` / `dump0`). The kernels are the same in both builds; only the default changed.

## Files changed

- `src/kernels/hip/prefill_ops.hip`:
  - `pf_gdn_c1` and `pf_gdn_c2`;
  - helpers `gc_tri`, `lds_sync`, `gc_at` / `gc_atw`;
  - the occupancy attribute `GC_OCC`.
  - The old scan kernels are untouched.
- `src/engine/prefill.cpp` (GDN part only):
  - mode `gdnc` (`MAAVO_PF_GDNC`, default 0), logged in the mode line;
  - scratch Kh, KhT, Qh, Tm, P, scalars for nch = (T + 126) / 64 sub-chunks: 1,138,688 bytes per sub-chunk, 74,014,720 bytes (70.59 MiB) for 65 sub-chunks at the 4096 chunk. It is reserved in the prefill scratch whether or not the mode is on, which adds to what prefill() lends from the expert cache. Making it conditional on the mode would need the mode at allocation time; I left it unconditional;
  - kernel selection in `gdn_layer`.
- `tests/test_gpu_prefill.cpp`: `prefill_gdn_chunked` (with the `GdnChunked` launcher) and the chunked rows of `prefill_perf_scan`. This file is outside my ownership
  list; I only added tests for my kernels, as M6.4 and M6.5 did.
- `scripts/bench/m66b_check.sh` (correctness batch), `scripts/bench/m66b_ab.sh` (paired A/B batch).
