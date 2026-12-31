# The batched prefill

How a prompt is evaluated, as of 2026-12-31. The host side is `src/models/qwen4/engine/prefill.cpp`; the kernels are `prefill_gemm.hip` (matrix products) and `prefill_ops.hip` (everything between them) in `src/models/qwen4/kernels/`, and `prefill_params.h` is what both sides share. The math is in `qwen4exp_model.md`, the numeric reference is `src/models/qwen4/ref/layers.cpp`. Measurements: `docs/reports/task_prefill_speed_report.md`. The design of 2026-12-12 that this replaces: `git show 49844ab:docs/spec/prefill_design.md`.

## 1. What it does

`Engine::prefill` evaluates n tokens behind `n_past()` in chunks of up to `prefill_chunk` tokens (4096). Afterwards the engine is where n calls of `eval()` would have left it, up to rounding:

| state | what a run leaves |
|---|---|
| GDN state S (30 layers) | the state behind the last position, without factors (`Recurrent::rebase`) |
| state of the convolutions, PLE history | the entries behind the last position, in their ring slot |
| keys and values, raw and pooled indexer keys (10 QSA layers, and the MTP block if there is one) | every position; the pooled keys of every complete block of 4 |
| hidden state for the MTP block | the one behind the last position |
| expert cache | has seen the routes of the last 128 tokens |

The caller can also have the logits of a range of positions, the greedy token behind the last one, a hook behind every chunk (checkpoints for prefix reuse), and cancel between two chunks.

## 2. Rules

1. **The result of a token does not depend on how a prompt is cut** into chunks and calls, bit for bit. Otherwise a reply would change when a prefix is reused. So everything that groups tokens does it by absolute position: the scan by 64, the attention by 2, and a run cuts its chunks at multiples of 64 (`PrefillCuts`). It also must not depend on which experts are in the cache. `prefill_split_identity`, `prefill_staging_identity` and `sched_prefill_part_exact` check this.
2. **Only shaders write the scratch memory.** With an expert cache it is borrowed from the cache for the time of the run (`Loan`), and a DMA engine must never write there. Hence kernels for things as simple as `pf_copy_rows`.
3. **No kernel waits for the host or for another kernel.** The host launches a chunk as a whole and only the order of the streams counts. Even the feed (section 5) only looks whether the routes of its layer are known and goes on without them.
4. **A row is 256 bytes longer than its contents** (`row16`, `row32`). The L2 cache has 16 channels that take turns every 256 bytes. With rows a multiple of 4 KB apart, a tile that reads a few columns of 128 rows would get them all from one channel.
5. **Loads far ahead of their use.** A wave that waits for each load from VRAM would mostly wait. The large kernels issue the loads for the next step (products) or the next 6 to 12 fragments (attention, scan) before they compute.
6. **Nothing that a launch writes may lie in rows that it reads for nothing.** Tiles are computed as a whole, also where the chunk ends inside them, and what a workgroup reads behind the end stays in the cache of its shader array. If another workgroup writes there and a third one needs it, that one may see the old contents. So the residual has 64 spare rows.

## 3. A layer

All kernels run one after the other on the stream of the engine. T is the number of tokens in the chunk.

| step | kernels | what they do |
|---|---|---|
| hyper-connection | `pf_hc_<type>_<type>` | everything between two blocks in one launch: the output of the block before is added to the residual, the four streams are normalised and multiplied with the down matrix, the sum with the up matrix, and the streams are mixed into the input of the next block. The first block of a chunk needs `pf_hc_scale` in front of it. Where the residual is wanted right behind a block (at the end, in front of the PLE), `pf_combine` adds the output |
| GDN | `pf_gemm` (q, k, v, output gate), `pf_gdn_conv`, `pf_gdn_prep`, `pf_gdn_scan`, `pf_gdn_out`, `pf_gemm` | see section 4 |
| QSA | five `pf_gemm`, `pf_qsa_prep`, `pf_qsa_pool`, `pf_qsa_score`, `pf_qsa_topk`, `pf_qsa_union`, `pf_qsa_attn`, `pf_gemm` | keys and values go to the KV cache, then every token attends to the 512 best blocks of 4 positions. Two neighbouring tokens (2k, 2k + 1) attend together: they share most of their blocks and so most of the loads. The scores and the top 512 are computed only beyond 2048 positions |
| experts | `pf_gemm_router`, `pf_route`, `pf_sort_count`, `pf_moe_plan`, `pf_sort_scatter`, `pf_moe_gu`, `pf_moe_dn`, `pf_moe_combine`, `pf_shared_gu`, `pf_gemm` | see section 5 |
| PLE, block 1 only | `pf_engram_deq`, two `pf_gemm`, `pf_ple_gate`, `pf_ple_conv`, `pf_ple_hist` | the engram rows come from the mapped file; the host gathers those of the next chunk while the GPU works on this one |

Behind the last layer: the head for the positions whose logits are wanted, and the KV cache of the MTP block (`fill_mtp`).

**The matrix product** (`pf_gemm_<type>`) cuts the result into tiles of 128 tokens and 128 rows of the matrix (`_s`: 64 tokens, when there are few tiles). A tile goes through the columns 64 at a time: weights are unpacked to F16 into LDS, the activations are copied beside them, and the WMMA units multiply. While one step computes, the data of the next one arrives.

**The hyper-connection** reads and writes the residual, 134 MB for 4096 tokens, more than anything else in a layer. Its workgroups take parts of three kinds from a counter: the first product for 64 tokens of one stream (`in`), the sum of the four streams (`low`), and the second product with the mix for 128 tokens (`out`). `out` runs 40 parts behind `in`: near enough to find the residual in the Infinity Cache, far enough not to wait for it.

## 4. The recurrence of the GDN layers

Per token, the state decays, S = exp(g) S, and is corrected, S += beta (v - S k) k^T; the output is S q. That chain cannot be cut by tokens, but 64 of them together are matrix products: with S0 the state in front of them, the corrections solve a triangular system of 64 x 64 that is the same for all 128 columns of a value head. `pf_gdn_prep` inverts it in blocks of 16, `pf_gdn_scan` applies it. The derivation is in the comment above `pf_gdn_prep`.

- A part of the work is 32 of the 128 columns of one of the 32 heads: 128 parts. Each is one long chain, so all of them run at the same time, and what they read is known in advance: the operands are one stream of fragments, 12 ahead of their use.
- Loads return in order within a compute unit. On the one where the feed runs (section 5), every load waits for its reads over PCIe, and there a part took twice as long. So 160 workgroups start, the parts are handed out by a counter, and those that find themselves on the feed's compute unit (`Tables::home`) leave.

## 5. The experts

- **Tiles.** The 8 T pairs of token and expert are sorted by expert and cut into tiles of up to 128 pairs of one expert. `pf_moe_plan` writes the list, the experts in the cache first.
- **The feed.** The experts that are not in the cache, about half of them, come over PCIe. `pf_feed` is one workgroup on a stream of its own, with the highest priority. It works two layers ahead and copies whole experts into a staging memory with two halves, for the layers with even and with odd numbers. Until the routes of its layer are known it brings the experts that the cache would load next, afterwards those with the most pairs. If the staging memory is full, the rest are read from the host's memory directly.
- **The order in a layer:** tiles whose experts are in the cache, then the shared expert, then the tiles that need the feed. Prompts of thousands of tokens never wait for the feed. A follow-up of a few hundred tokens does: the bus is its limit.
- **The outputs of the experts** for 1024 tokens are 32 MB in F16. A chunk of 4096 tokens computes them for a quarter of the columns at a time, so that they stay in the Infinity Cache until `pf_moe_combine` adds them up.

## 6. Precision

| quantity | format |
|---|---|
| residual, GDN state, routes and their weights | F32 |
| activations in front of a product, weights | F16 (weights unpacked per tile); BF16 for matrices in BF16 (router, indexer, PLE) |
| sums in a product | F32 |
| output of an expert, q, k, v and output of the GDN layers | F16 |
| keys and values | int8 with a scale per row and head, as in decode; F16 with `--kv-int8 0` |

The hardware does not round the sums of a WMMA instruction exactly: a large offset of one sign in one operand costs accuracy on the card, though not in the emulator. The attention multiplies int8 values as 1152 + q; for the values it therefore alternates the sign of the offset.

## 7. Checks

- **Kernels** against a computation in double precision or the CPU reference: `ctest -R gpu_prefill`. They also run in the emulator (`docs/RUNBOOK_tests.md`).
- **The whole**: the KL gate, `maavo-run --prefill batched --kl-base bench/results/m2.3/ref-f32/base.kld`, 40 seconds on the card. Run it after every change here and before you quote a speed. A change of 2026-12-31 passed its kernel tests and sent tokens to the wrong experts, because one launch lacked an argument; launches are checked since then (`gpu::Kernel`), but only this gate saw it.
- **Speed**: `scripts/bench/prefill_ab.py`, a paired A/B of two builds. `rocprofv3 --kernel-trace` shows where the time goes and costs next to nothing.

## 8. Where the time goes

A trace of 8192 tokens on 2026-12-31, the regular model with the settings for monitors. Milliseconds per chunk of 4096 tokens, mean of the two chunks:

| | ms |
|---|---|
| product for q, k, v and the gate of the GDN layers (Q5_K) | 127.8 |
| the other dense products | 106.2 |
| experts: gate and up | 134.6 |
| experts: down | 70.7 |
| experts: router, plan, sums, shared expert | 34.8 |
| hyper-connections | 85.4 |
| attention without its products | 65.2 |
| GDN without its products | 37.6 |
| embedding, PLE, copies | 4.0 |
| sum of the kernels | 666.4 |
| from the start to the end of a chunk | 694.3 |

The feed ran for 414.9 ms of that beside them.

**The power limit sets the clock.** The card draws its 212 W during the whole prefill and runs at 2129 MHz (median) instead of 2430 MHz and more, so work that is saved counts even where it did not hold anything up: it is energy that the rest can use. Compare two variants of a kernel on a warm card, with each of them running for seconds. The products need 22.6 TFLOP per 4096 tokens. A loop of nothing but WMMAs would take 361 to 379 ms for that at the power limit.
