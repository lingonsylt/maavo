# Batched prefill design (task M6.1)

Status: written 2026-12-12 by the M6.1 implementation agent before the code. Numbers marked
[ESTIMATE] are derived here, not measured; section 9 says which ones the report replaces with measurements.
Spec of the math: `docs/spec/qwen4exp_model.md` section 3. Numeric ground truth: `src/models/qwen4/ref/layers.cpp` (already batched over T).

## 1. Scope and interface

`Engine::prefill(const int32_t* tokens, int n, PrefillResult*)` evaluates `n` prompt tokens starting at position `n_past()` in chunks of
`EngineOptions::prefill_chunk` tokens (default 2048). On return the engine state equals the state after `n` teacher-forced `eval()` calls:

| state | what prefill leaves | who reads it |
|---|---|---|
| GDN S (30 layers) | the state after position `p_last`, in place; the sequence then has no factors (`Recurrent::rebase`, `src/models/qwen4/engine/recurrent.h`) | decode / window kernel |
| conv state (30 layers), PLE history (9 x 8192) | the state after position `p_last` in ring slot `p_last mod kRing` | decode / window kernel |
| KV (F16 `Kc`, `Vc`), indexer raw keys (F16), pooled keys (F16) of the 10 QSA layers | every position `0..p_last`; pooled keys of every completed block | decode / window kernel |
| `n_past`, `history` (token list for the engram n-gram hash) | updated | engine |
| MTP block cache (block 40 K/V/indexer) | filled for every prefilled position when `mtp` is on (needs the trunk hidden state of the previous position: available in the chunk, section 7) | `mtp_draft` |
| expert cache policy | fed with the routing of the last `min(n, 128)` prompt tokens only (so the LFU state resembles the end of a teacher-forced prompt) | `ExpertCache` |

`PrefillResult`: the greedy token after the last position (and optionally its logits) and, for the KL gate, a callback that receives logits of a
position range (the head GEMM runs on the requested positions only). Teacher-forced prefill stays selectable (`maavo-run --prefill teacher`,
default `--prefill batched` once validated); no silent fallback: an unsupported file fails with a message.

Everything below runs on one stream, as separate kernel launches (no persistent kernel: a chunk has hundreds of ms of work, launch cost is
irrelevant). Code objects: `prefill_gemm.hip` (WMMA GEMMs), `prefill_ops.hip` (everything else). The decode and window kernels are untouched.

## 2. Precision decisions

| quantity | format | reason |
|---|---|---|
| residual H, all intermediate activations between ops | F32 | as the CPU reference and the decode path |
| GEMM A operand (activations) | **F16**, F32 accumulation | relative error 2^-11 per element, random; the decode path's two-term int8 reaches about 2^-15 and single-term int8 (about 2^-7 of the block max) failed the gate on IQ4_XS (KL 0.027). F16 sits between and is accepted only if the 10-chunk KL gate passes (section 8). F16 range (65504) is checked: a debug counter flags any activation above 6e4. |
| GEMM B operand (weights) | dequantised to **F16** per tile in LDS, product `d * q * scale` formed in F32 and rounded once | weight rounding error 2^-11 relative, below the quantisation error of every type here |
| BF16 weights (indexer q/k, PLE key/value) | BF16 x BF16 WMMA, activation rounded to BF16 | what the CPU path does (spec 3.11) |
| router (F32 weights), shared-expert gate | F32 SGEMM-style kernel, F32 x F32 | routing is near-tie sensitive (plan section 11); 0.7% of the FLOPs |
| GDN state, conv state | F32 | spec |
| KV, indexer cache | F16 (as decode) | spec |

int8 WMMA (`iu8`, twice the F16 rate) is deliberately not used in version 1: it needs per-32 activation scales and a per-sub-block integer
scale combination, i.e. the same two-term machinery as M2.4, for at most 1.3x on the GEMM part. It is the first thing to try if the GEMMs are the
largest cost after tuning (section 9).

## 3. Per-op algorithm and kernel plan for a chunk of T tokens

Notation: `[T][n]` = row-major, token-major buffer. All kernels are `extern "C"`, wave32.

### 3.1 Dense GEMM `pf_gemm_<type>` (every dense weight)

`C[m][n] = sum_k A[m][k] W[n][k]` for `m < T`, `n < N`. A: F16 `[T][K]` (or BF16 for BF16 weights), W: raw GGUF blocks (row n = `K/blk` blocks),
C: F32 `[T][N]`.

- Block 256 threads = 8 waves, tile 128 (tokens) x 128 (weight rows) x BK 64, waves 2 x 4, each wave 64 x 32 = 4 x 2 WMMA 16x16x16 accumulators.
- A tile: global to LDS, 16-byte loads, row stride padded (+8 halves).
- B tile: thread `t` = (row `t/2`, 32-element sub-block `t%2`) reads the quantised sub-block from global and writes 32 F16 values to LDS. Sub-block
  = 32 elements is the common unit of every type here (Q8_0, IQ4_NL: block; K-quants, IQ4_XS, IQ3/IQ2 families: 8 or 16 sub-blocks per 256-block). The
  per-type `deq32(row_ptr, sub_index, out[32])` is a device function that matches `src/core/quant/dequant.cpp` (and ggml) bit for bit before the F16 rounding.
- IQ grids and sign tables are read from the `iq_tables_dev.h` constant tables (L1/L2 cached).
- Epilogue: accumulators to an LDS C tile, then a coalesced store. Epilogue variants: plain F32 store; F32 + F16 copy (the next GEMM's A operand);
  gate/up SwiGLU (3.8); scatter (3.8).
- K tail: every K here is a multiple of 64 except none (2048, 4096, 8192, 512, 256 are all multiples of 64).
- Types instantiated: Q8_0, Q5_K, Q6_K, Q4_K, IQ4_XS (UD-IQ4_XS); IQ3_XXS, IQ3_S (UD-IQ3_XXS); IQ2_XXS, IQ2_XS, IQ2_S (UD-IQ2_XXS); BF16 (BF16 WMMA);
  IQ4_NL is not needed (the engram rows are expanded by `pf_engram`).
- N that is not a multiple of 128 (hc down: N = 260, ba: 64, indexer: 128/512, k/v: 512): the tile is predicated on `n < N`.

### 3.2 Hyper-connection mix (`pf_hc_norm`, GEMM, `pf_hc_lo`, GEMM, `pf_hc_mix`)

1. `pf_hc_norm`: per (token, stream) RMSNorm over 2048 with the gamma slice, F32 reduction; writes `xn` as F16 `[T][8192]` and keeps the F32 values
   (needed again in the mix; recomputed from H instead of stored: the mix kernel redoes the RMSNorm of its own row, identical arithmetic).
2. GEMM `hc_down` (`[T][8192] x [260][8192]`, Q8_0) -> `z [T][260]` F32.
3. `pf_hc_lo`: `lo = silu(z*0.25)` for 256 columns -> F16 `[T][256]`; `inj = z[256..260)*0.25` -> `[T][4]` F32.
4. GEMM `hc_up` (`[T][256] x [8192][256]`, Q6_K / Q5_K) -> `gate [T][8192]` F32.
5. `pf_hc_mix`: `a[t][i] = 0.25 * sum_s xn[t][s][i] * sigmoid(gate[t][s*2048+i])`, written as F32 `a32`, F16 `a16` and BF16 `abf`
   (one pass, three outputs: the three consumers are F32 router/shared gate, the F16 GEMMs and the BF16 indexer GEMMs).

`hc_combine` (`pf_combine`): `H[t][s] += 2 * sigmoid(inj[t][s]) * y[t]` in place on the F32 residual. The final head mix is the same kernels with the
head weights and without inject, on the requested positions only.

### 3.3 PLE (block 1 only, once per chunk)

Engram rows are gathered on the host exactly like `eval_window` (`ple_rows`, memcpy of 16 x 72 B per token from the mmap into pinned staging, the n-gram
context crosses chunk boundaries through `history`). `pf_engram` dequantises IQ4_NL to F32 `[T][2048]`; two BF16 GEMMs give `key [T][8192]` and
`value [T][2048]`. `pf_ple_gate` (one block per (token, stream)): RMSNorms, gate `sigmoid(sgn(s) sqrt(max(|s|,1e-6)))`, `G = value * gate`, the
norm_conv RMSNorm -> `Nn [T][8192]` F32 (and `G`). `pf_ple_conv`: the dilated causal conv `C[t][c] = sum_k w[c][k] * Nn[t - (3-k)*3][c]`, where positions before the chunk
come from the 9-vector history (`hist[9 + t - d]`); `H += G + silu(C)`. The new history is the last 9 `Nn` vectors of the sequence, written to the ring slot of the last position.

### 3.4 Gated DeltaNet (30 layers)

1. GEMM `qkvz` (Q5_K, N = 12288) -> `[T][12288]` F32; GEMM `ba` (Q8_0, N = 64) -> `[T][64]`.
2. `pf_gdn_conv`: depthwise causal conv (k = 4, taps in order, plain F32 sum as the CPU) over the 8192 qkv channels with the 3-column state, `silu`;
   writes `u [T][8192]`; also `beta = sigmoid(ba[0:32])`, `g = softplus(ba[32:64] + dt) * A`; the new conv state is the last 3 inputs (if `T < 3` the older state shifts in).
3. `pf_gdn_norm`: per (token, QK head) L2 normalisation of q and k exactly as the CPU (`rmsnorm(x, eps/128) * 1/sqrt(128)`), in place on `u`.
4. **`pf_gdn_scan`: the recurrence.** The state column `S[:,c]` (key dim `i` = 128) of one value channel `c` evolves independently of every other column:
   `S <- exp(g) S; d = beta (v_c - S_c . k); S_c += k d; o_c = S_c . q / sqrt(128)`. One thread owns one (head, c) column (128 F32 registers); a block of 128
   threads = one head; the 32 heads give 32 blocks, and splitting `c` into two blocks of 64 gives 64 blocks (one per CU). q, k of 16 tokens are staged through LDS.
   This is arithmetically the CPU recurrence (same fma order inside a column up to the block-sum-free dot), so it matches the decode kernel numerically and
   needs no new numerics validation. Cost [ESTIMATE]: about 600 cycles per token step (3 dependent 128-long loops, 4 independent accumulators) = 0.3 us;
   2048 tokens x 30 layers x 0.3 us / (parallel blocks do not add) = 18 ms per 2048-token chunk, i.e. 2.8% of the chunk at target speed.
   After the scan: `pf_gdn_out`: gated RMSNorm per (token, head): `rmsnorm(o) * ssm_norm * sigmoid(z)` -> F16 `og [T][4096]`. The final S replaces the one the chunk started from.
   **Chunked WY form** (the form the task asks to design): for a chunk of C tokens with cumulative log-decay `G_t = sum_{s<=t} g_s`:
   `d_t = beta_t (v_t - e^{G_t} S_in^T k_t - sum_{r<t} e^{G_t-G_r} (k_r . k_t) d_r)`, i.e. `(I + L) D = R`, `L[t][r] = beta_t e^{G_t-G_r} k_t.k_r` (r < t),
   `R_t = beta_t (v_t - e^{G_t} S_in^T k_t)`; `o_t = (e^{G_t} S_in^T q_t + sum_{s<=t} e^{G_t-G_s} (q_t.k_s) d_s) / sqrt(128)`;
   `S_out = e^{G_C} S_in + sum_s e^{G_C-G_s} k_s d_s^T`. Everything except the C-long triangular solve is a matrix product (`K S_in`, `Q S_in`, `K K^T`, `Q K^T`, `K^T D`)
   and runs on WMMA with C = 64; all exponents are of non-positive numbers. The FLOP count equals the scan's (about 2.1M MAC per token and layer), so the WY form
   only pays when the scan's latency chain is the bottleneck; it is implemented second, if the measured scan share justifies it (section 9).
5. GEMM `ssm_out` (Q8_0, K = 4096, N = 2048) -> `y [T][2048]` F32.

### 3.5 Qwen Sparse Attention (10 layers)

1. GEMMs on `a16`: `q` (Q8_0, N = 8192), `k`, `v` (N = 512 each); BF16 GEMMs on `abf`: indexer `q` (N = 512), `k` (N = 128). All F32 outputs.
2. `pf_qsa_prep` (one block per (token, item)): q/k RMSNorm + IMRoPE (NeoX on 64 dims, angle built by repeated multiplication of `theta_scale` exactly as `ops.hip`),
   K and V rounded to F16 into the cache at `pos`, raw indexer key to F16, indexer q RMSNorm + RoPE. Q normalised F32 `Qn [T][4096]`; the gate half stays in `Qf`.
3. `pf_qsa_pool`: for every block completed in this chunk (`4b+3` in `[p0, p0+T)`): mean of 4 raw F16 keys, RMSNorm, RoPE at `4b`, F16 -> `pooled`. Runs after prep (the raw keys of the
   block may belong to the previous chunk: they are already in the cache).
4. `pf_qsa_score`: `score[t][b] = sum_{h<4} max(IQn_h . pooled_b, 0) / sqrt(128)` for `b < (pos_t+1)/4`; F32 `[T][nblk]`. FMA kernel, one wave per (token, block range); cost
   `128 * 4` MAC per (token, block) [ESTIMATE: 0.6 us per 1024 blocks per wave]. Only needed for tokens with more than 512 visible blocks (`pos >= 2048`); for the others every block is selected.
5. `pf_qsa_topk`: one block of 1024 threads per query token with more than 512 visible blocks: radix-style threshold search on the monotone integer key of the score, ties to the lower
   block index, selected ids written ascending (identical algorithm to `qsa_topk` in `ops.hip`, which the decode path and its tests already validate against the CPU reference).
6. `pf_qsa_attn`: **one block per (token, KV group)**: 8 query heads share the same K/V cells, so each cell is read once for 8 dot products. Cells = selected blocks x 4 + the tail
   (`<= 2051`), built in LDS. Online softmax in tiles of 64 cells: scores `[8][64]` in LDS, K tile and V tile read as F16 from the cache, output accumulators `[8 heads]` per thread
   (thread = value channel `d` of 256). `o *= sigmoid(gate)` and rounded to F16 `O16 [T][4096]`. FMA version first; the 64-cell score and PV products map onto WMMA
   (M = 8 heads padded to 16) if attention shows up in the profile.
7. GEMM `attn_output` (Q8_0, K = 4096, N = 2048) -> `y [T][2048]`.
KV of the chunk is written (step 2) before any token reads it (kernel order), so intra-chunk causality needs no special case: cell lists are built per token from its own position.
MTP block 40 (when `mtp` is on) reuses steps 1-3 only (section 7).

### 3.6 MoE

1. `pf_router`: F32 x F32 tiled SGEMM `[T][2048] x [256][2048]` -> logits `[T][256]` (64 x 64 tile, 4x4 per thread); the weights are small (2 MB per layer) and stay in L2.
2. `pf_route`: one block of 256 threads per token: softmax (F32), top-8 with ties to the lower expert id, weights normalised with the double-precision sum and the `6.1035e-5` clamp,
   identical to `moe_route_k`; `ids [T][8]`, `wts [T][8]`; also the shared-expert gate `sigmoid(shexp_gate . a)` -> `sgate [T]`.
3. `pf_sort`: counting sort of the `T*8` (token, slot) pairs by expert (histogram in LDS, prefix over 256 experts, stable scatter by token order) -> `pair_tok`, `pair_slot`, expert offsets; and the tile table
   (`tile_expert`, `tile_m0`, `ntiles`) for the grouped GEMM kernels. Deterministic (stable) order.
4. **Grouped GEMM gate/up** `pf_moe_gu_<kind>`: tile = (expert tile of up to 64 gathered token rows) x (64 gate rows + the same 64 up rows), K = 2048. A rows are gathered from `a16` through
   `pair_tok`; the expert weights come from the engine's device expert table (`PExpert`: three pointers per expert, read with 64-bit atomic loads once per tile). Epilogue: `h = silu(g) * u` ->
   F16 `h16 [pair][512]` (pair row = sorted position).
5. **Grouped GEMM down** `pf_moe_dn_<kind>`: `[pair][512] x [2048][512]` -> `ypair [pair][2048]` F32.
6. Shared expert: dense GEMMs gate, up (Q8_0, N = 512, K = 2048) -> `pf_swiglu` -> F16 `[T][512]` -> GEMM down (K = 512, N = 2048) -> `shout [T][2048]`.
7. `pf_moe_combine`: per token `out = (((y_0 w_0 + y_1 w_1) + y_2 w_2) ...) + sg * shout` in selection order (the CPU order; `ypair` is read through the inverse permutation `slot_pos[t][k]`),
   then the FFN `hc_combine`. Written as one kernel (`pf_combine_ffn`), F32.

### 3.7 Head and logits

Only requested positions run it: `pf_hc_norm` (head weights, no inject), GEMMs `output_hc_down/up`, mix, then GEMM `output` (Q6_K, N = 248320, K = 2048) in sub-chunks of at most 256 positions
(`[256][248320]` F32 = 254 MB scratch is the largest allocation; it is the logits buffer of the KL path and is sized for the requested range, 1 position in the speed benchmark),
argmax kernel per row. For the speed benchmark only the last position is evaluated (one row of the head GEMM).

### 3.8 Expert residency during prefill

With `ExpertMode::Vram` the table points into VRAM and nothing is special. With `ExpertMode::Cache` the table points to a VRAM slot (hit) or to the pinned host record (miss). Rules (from
`task_m4.1c_report.md`, all kept):
- The whole chunk is one cache pass: `PassGuard` brackets the launches of the chunk (no slot is reused while the pass runs; refill copies follow from routing records, which are reported after the pass).
- The GEMM kernels read the table with 64-bit atomic loads and dereference only what the table holds (a host pointer reads over PCIe, a slot pointer reads VRAM: both hold the same bytes). The range
  check of `ld_expert` is applied (pointers outside the allowed ranges are counted and replaced by the host record), the counter is read after the chunk.
- No DMA writes into anything a kernel reads. Prefetching of the next layer's missing experts into a VRAM scratch ring (shader copies on the cache stream, as `cache_copy`) is the planned
  optimisation if the zero-copy GEMM turns out to be PCIe-latency bound; version 1 reads misses zero-copy inside the grouped GEMM.
- Routing records of the last `min(n, 128)` prompt tokens are reported to the policy after the final chunk.

## 4. Decode state after prefill (exactness requirements)

- GDN S is updated in place; conv state and PLE history go to ring slot `p_last mod kRing` (zeros elsewhere are never read before being written), the other ring slots are left as they are. A chunk that fails leaves a state that belongs to no position: `Recurrent::lose()` in front of it, `rebase()` behind it.
- `Kc, Vc, idxraw` for `0..p_last`, `pooled` for blocks `0..(p_last+1)/4 - 1`; the decode kernels read exactly these.
- `n_past = n`, `history` = prompt tokens; `win_start = n_past` (nothing to roll back).
- The first decode token uses `H` of its own embedding only, so no residual crosses the boundary. The MTP cache (7) is the only other state.

## 5. Memory (T = 2048, [ESTIMATE] from the buffer list; the report prints the allocated size)

| buffer group | bytes |
|---|---|
| H F32 `[T][8192]` | 64 MiB |
| hc: `xn16` 32 MiB, `gate32` 64 MiB, `a32/a16/abf` 28 MiB, `z`, `lo`, `inj` 3 MiB | 127 MiB |
| mixer set, aliased GDN or QSA: GDN `qkvz32` 96 + `u` 64 + `og16` 16 + `y` 16 = 192 MiB; QSA `Qf` 64 + `Qn` 32 + `scores` 64 (T x 8192 blocks at 32K context) + `O16` 16 + `y` 16 + small = about 200 MiB | 200 MiB |
| MoE set, aliased with the mixer set: `ypair` 128 MiB (T*8 x 2048 F32) + `h16` 16 MiB + shared 8 MiB + tables | 160 MiB |
| head logits sub-chunk | 254 MiB only when logits for a range are requested (allocated on demand outside the speed path: one row = 1 MiB) |
| **resident total** | **about 400-450 MiB** |

The scratch is allocated in `Engine::open` before the expert-cache arena is sized (the arena takes what is left), so it costs expert slots (about 8 slots per layer per 100 MiB at UD-IQ4_XS). `prefill_chunk = 1024` halves it.

## 6. FLOP and byte budget per chunk, and the tok/s ceiling

MACs per token, from the tensor shapes (UD-IQ4_XS, trunk; the output head is excluded: one row per prompt):

| item | per GDN layer (30) | per QSA layer (10) |
|---|---|---|
| hc down+up, attn and ffn halves | 8.45 M | 8.45 M |
| qkvz + ba | 25.30 M | |
| ssm_out / attn_output | 8.39 M | 8.39 M |
| q, k, v, indexer q, k | | 16.78 + 2.10 + 1.05 + 0.26 = 20.19 M |
| routed experts 8 x (2 x 2048 x 512 + 512 x 2048) | 25.17 M | 25.17 M |
| shared expert | 3.15 M | 3.15 M |
| **WMMA-able subtotal** | **70.46 M** | **65.35 M** |
| router (F32 FMA) | 0.52 M | 0.52 M |
| scan (F32 FMA, 4 x 128 x 128 x 32 heads) | 2.10 M | |
| attention (16 heads x 2051 cells x 256 x 2, only past 2K context; averaged over the prompt) | | up to 16.8 M |
| indexer scores (4 x 128 x visible blocks, F32 FMA; see the note below) | | 0.26 / 1.0 / 2.1 M at 4K / 16K / 32K |

(Indexer: `128 * 4 * (pos/4) = 128 pos` MAC for a token at `pos`; for a prompt of L tokens the mean is `64 L`: 0.26 M at 4K, 1.0 M at 16K, 2.1 M at 32K per QSA layer.)

Totals: WMMA-able 30 x 70.46 + 10 x 65.35 = **2,767 M MAC = 5.53 GFLOP per token**. 3,100 tok/s therefore needs **17.2 TFLOP/s** sustained on the matrix path.
The RX 7800 XT peak for F16 WMMA is about 512 FLOP / clock / CU: 60 x 2.124 GHz x 512 = 65 TFLOP/s [ESTIMATE from the architecture; not measured here]. The target is 26% of peak
for all GEMMs together including the dequantisation work in the same ALUs. A well-tuned LDS-tiled GEMM on RDNA3 reaches 40-60% of that peak with plain F16 weights; with per-tile dequantisation I assume
30-35% on the large GEMMs and 20% on the small-N ones [ESTIMATE].

Bytes per 2048-token chunk: dense weights 2.1 GB, read once per 128-token tile row from L2/MALL (16 x, about 34 GB of L2/MALL traffic, 11-20 ms at 1.5-3 TB/s measured in M0.2); routed experts: every expert is used
(16384 pairs over 256 experts, 64 per expert on average), so 17.45 GB are read once per chunk: 12.5 GB from VRAM slots (20 ms at 616 GB/s) and about 4.9 GB from pinned host memory over PCIe at
24-28 GB/s measured (M0.2): **175-205 ms per chunk**, which is 31% of the chunk time at 3,100 tok/s (661 ms). It can hide behind the compute only if the zero-copy reads overlap the tensor work
(they are issued by the same waves that dequantise; this is the main risk of version 1). At T = 512 the chunk compute is 165 ms against the same 175-205 ms of PCIe: prefill of short prompts is PCIe-bound
unless the cache holds more experts. With `ExpertMode::Vram` (UD-IQ2_XXS) there is no PCIe term.
Intermediate-tensor traffic (F32 activations written and read once per op): about 0.7 GB per layer per chunk, 28 GB total, 45 ms per chunk at 616 GB/s.

| ceiling by part [ESTIMATE, T = 2048] | time per chunk |
|---|---|
| WMMA GEMMs at 30% of peak (19.6 TFLOP/s) | 578 ms |
| scan (section 3.4) | 18 ms |
| attention + indexer, 4K prompt (mean 1K cells) / 16K / 32K (2K cells) at 40% of the F32 FMA peak | 20 / 70 / 90 ms |
| intermediates (memory bound) | 45 ms |
| expert PCIe (overlapped if it hides) | 0 to 205 ms |

Ceiling = 2048 / (sum): 4K prompt: 2048 / 0.68 s = 3.0 K tok/s (3.5 K if all misses hide, 2.4 K if none hide); 16K: 2.6 K; 32K: 2.5 K tok/s. So **the 3,100 tok/s target at 16K and 32K needs the GEMMs above 40% of peak
or int8 WMMA**; the plan is to measure, then decide. Strata's 1,411-1,574 tok/s is about 45-50% of these ceilings.

## 7. MTP cache during prefill

The MTP position `p` takes token `x_p` and the trunk residual of position `p-1` (8192 floats, zero at position 0), and its K/V/indexer entries depend only on the first half of block 40:
`H_s = eh_proj([enorm(emb(x_p)); hnorm(h_{p-1})_s])`, `a = hc_mix(H)`, then the k/v/indexer projections and the pool. The MoE and the head of block 40 are not needed to fill its cache. In a chunk `h_{p-1}`
is the final residual of the previous position (kept `[T][8192]` F32, 64 MiB: the buffer `H` after the last layer) plus the last position of the previous chunk (kept in `mtp.hprev`). This reuses `pf_hc_*`, the Q5_K GEMM
`eh_proj` and the QSA prep and pool kernels. It is implemented after the base path; until then `prefill()` with `mtp` on fills the MTP cache by the existing `mtp_draft` catch-up over the chunk (slow, correct) or fails
explicitly (the report says which).

## 8. Test plan

1. **Per-op GPU tests** (`tests/test_gpu_prefill.cpp`, ctest `gpu_prefill`, run through `scripts/gpu_run.sh`): each kernel against the CPU reference functions of `src/cpu/ref` and `src/models/qwen4/ref` or an F64 host computation, on real weights
   where a model file is present (skipped with a message otherwise): WMMA fragment layout probe; dense GEMM for each weight type with random A and real rows; grouped expert GEMM against `moe_forward`;
   GDN scan against `gdn_forward` (T = 70 over a non-zero initial state); QSA prep/pool/score/topk/attention against `qsa_forward` incl. positions beyond 2048 for top-k;
   PLE against `ple_forward`; hc mix against `hc_mix`.
2. **State equality**: prefill of N tokens versus N teacher-forced `eval()` calls: compare the residual after every layer (debug taps) on the first chunk and the final GDN/conv/KV/pooled state bytes (tolerance: relative
   L2 1e-3 for F16-activation drift) and the greedy continuation of 64 tokens.
3. **KL gate**: `maavo-run --kl-base bench/results/m2.3/ref-f32/base.kld --prefill batched` over the 10 chunks; gate mean KL <= 0.021615, top-1 >= 96.590%.
4. **Continuation**: the maavo-run prompts (`bench/prompts`), greedy 64 tokens after batched and after teacher-forced prefill; token equality or an explanation with logit gaps.
5. Speed: prefill of 512, 4K, 16K, 32K tokens (the corpus text repeated/extended) on UD-IQ4_XS (cache) and UD-IQ2_XXS; every GPU command through `scripts/gpu_run.sh`.

## 9. Order of work and what the report replaces

Order: GEMM + fragment probe -> hc/GDN/QSA/MoE ops (all F32 first) -> engine path -> tests -> KL gate -> speed -> optimisation by measured profile (candidates: GEMM tiling/pipelining, expert
prefetch ring, WY-chunked scan, WMMA attention, int8 WMMA). All [ESTIMATE] entries above are replaced by measurements in `docs/reports/task_m6.1_report.md`.
