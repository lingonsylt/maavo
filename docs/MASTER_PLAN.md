# Qwen4 design decisions and experiment log

Historical record through December 2026. Section numbers match the original reports. For current guidance see [status](../STATUS.md).
- ***\[VERIFIED\]***: checked against a primary source (listed at the end).
- ***\[MEASURED\]***: measured on the reference system; the result file is cited.
- ***\[ESTIMATE\]***: derived by reasoning; must be replaced by measurement.
- ***\[DECISION\]***: architectural choice; change only with written rationale.
- ***\[OPEN\]***: not yet known.

## 2. Mission

Build a custom, bare-metal inference engine for one GPU, the **AMD Radeon RX 7800 XT (16 GB, gfx1101)**, running **Qwen4-35B-A3B**. The goal is the **highest possible single-stream text-generation speed** on the Linux reference system, with a context window of **at least 128K tokens**, and no optimization skipped.

The way there is to remove abstraction layers:
- no Python in the runtime;
- no general-purpose tensor framework;
- no vendor BLAS in the hot path;
- our own data formats, kernels written for this GPU and this model, and driver-level work wherever it measurably pays (D2).

Anything custom is allowed when it is faster. Compatibility with other models or GPUs is **not** a goal.

**Platforms \[DECISION 2026-12-11\].**
- Development and tuning target the **reference system (CachyOS Linux)** only.
- The platform layer (D11) keeps a Windows port possible.
- Windows support must never cost Linux speed. If it would, Linux wins and the Windows port takes its own path.

**Primary model:** Qwen4-35B-A3B in Unsloth's quantized GGUFs.
- UD-IQ4_XS is the default quality tier.
- UD-IQ3_XXS is the tighter-memory tier.
- UD-IQ2_XXS is the all-in-VRAM kernel test vehicle.

Uncensored or abliterated variants of the same architecture are supported but never the default (D13).

### Goals, in priority order

1. **Correctness.**
   - Output matches llama.cpp on the same GGUF within defined tolerances.
   - Lossy formats of our own (D14) are a separately validated configuration, never the parity path.
2. **Single-request decode speed** on the primary model at 128K context available, with speculative decoding.
3. **Prefill speed**, including prefix reuse. Agentic and coding use resends long, growing prompts.
4. **Context of at least 128K** in the default configuration.
5. **Optional multi-request concurrency** (target 4, one shared context pool). Must cost nothing when off.
6. **Same-architecture variants:** abliterated and fine-tuned Qwen4-35B-A3B files, dispatched by their per-tensor quant types.
7. **Vision input** as an optional module (D12). It must not slow text generation or take VRAM from text-only use.

**Cross-cutting rule: text speed is protected.** No feature (concurrency, vision, server, compatibility code, a Windows port) may lower text-only decode or prefill speed, or take VRAM from the expert cache, while that feature is unused. Each such feature gets an A/B regression check (section 11).

### Speed targets \[DECISION\]

The bar is the **best measured competitor on the reference system**: Strata or tuned llama.cpp, whichever is faster in each metric (section 5).
- The plain-decode bandwidth ceiling is about 229 tok/s at depth 0 (section 4.3).
- **M0 baselines** (2026-12-11, `docs/reports/m0.1_baselines.md`; UD-IQ4_XS, 128K context available):
  - Decode: Strata with MTP spec 3: 92.6 to 125.0 tok/s on short prompts, 79.3 at 32K. Best llama.cpp: Vulkan 64.18 (depth 0), HIP 51.96 (32K) and 47.89 (128K).
  - Prefill: Strata 1,411 / 1,550 / 1,574 tok/s at 4K / 16K / 32K. llama.cpp HIP reaches 1,800 at pp2048 (ubatch 2048).
- **Targets \[DECISION 2026-12-11\]** (same prompts, same machine, UD-IQ4_XS, 128K available):

  | Metric | Target | Basis |
  | --- | --- | --- |
  | Decode with speculation, short chat/code/math | at least 180 tok/s median over the Strata prompt set | 1.5x Strata's about 117 median |
  | Decode at 32K | at least 120 tok/s | 1.5x 79.3 |
  | Plain decode (no speculation) at depth 0 | at least 100 tok/s | about 45% of the 229 tok/s ceiling, 1.5x llama.cpp's best |
  | Prefill at 16K and 32K | at least 3,100 tok/s | 2x Strata |

  Stretch: whatever the roofline analysis of M3 to M6 shows is reachable.

## 3. Hardware targets

| Item | Linux benchmark system |
| --- | --- |
| GPU | RX 7800 XT, Navi 32, gfx1101, 60 CUs (30 WGPs), 16 GB GDDR6 (17,163,091,968 B), max engine clock 2124 MHz, PCI id 1002:747e \[MEASURED\]; about 624 GB/s, 64 MB Infinity Cache \[VERIFIED vendor spec\] |
| GPU power | cap 212 W default (max 244, min 190); performance level "auto" \[MEASURED\] |
| GPU link | PCIe 4.0 x16 on every hop to the root port \[MEASURED\] |
| CPU | Ryzen 5 7600X, 6 cores / 12 threads, Zen 4. AVX-512 F/DQ/BW/VL/IFMA/VBMI/VBMI2/VNNI/BITALG/VPOPCNTDQ/BF16; no AVX-VNNI (VEX) \[MEASURED, CPUID\] |
| RAM | 32 GB DDR5 (30.4 GiB visible). Read 59.0 GB/s (2 threads; 55.6 with 1); write about 29 GB/s \[MEASURED\]. Speed and channels unreadable without root |
| Host-to-GPU | pinned: 1.78 MB in 73.1 µs (24.4 GB/s); 256 MiB at 28.4 GB/s; 4 KiB in 10.1 µs \[MEASURED\] |
| Pinned memory | hipHostMalloc and hipHostRegister both succeed up to 20 GiB (the probe's maximum) although memlock is 8 MiB. Pinning 16 GiB takes 1.0 to 1.2 s \[MEASURED\] |
| NVMe | Samsung 990 Pro 2 TB, PCIe 4.0 x4, btrfs (/home). O_DIRECT at queue depth 1: sequential 3.49 GB/s; 4 KiB random 39.7 µs p50 / 50.4 p99; 1.78 MB random 620 µs p50 \[MEASURED\]. Higher queue depths: not measured |
| OS | CachyOS, kernel 7.3.7-2-cachyos. ROCm is user-level only: HIP 7.13 SDK in the uv cache, and the HIP 7.18 runtime from the llama.cpp build \[MEASURED\] |
| Display | The desktop used 378.9 MiB VRAM on the discrete GPU during profiling. |

Measurement source for every \[MEASURED\] entry in this table:
The Linux hardware diagnostic ran in real mode with the model server stopped.

**Display modes \[DECISION\].** The engine computes its VRAM budget at startup from the measured free VRAM, so both "display on dGPU" and headless or iGPU work without configuration. Headless is the tuned and benchmarked mode. Display-on-dGPU only has to work correctly.

## 4. The model

Qwen4-35B-A3B was released 2026-12-04 under Apache 2.0, and llama.cpp supports it from b12969 \[VERIFIED\]. The reference fork on this machine is Unsloth's llama.cpp at build 13042 (`ref/BUILD_INFO.md`). The exact model specification lives in `docs/spec/qwen4exp_model.md` (task M1.0).

### 4.1 Architecture

| Property | Value |
| --- | --- |
| Layers | GGUF `block_count` = 41: 40 main layers = 10 x (3 x \[Gated DeltaNet, then MoE\] + 1 x \[Qwen Sparse Attention, then MoE\]), plus 1 MTP (nextn) layer with its own experts |
| Hidden size, vocab | 2048; 248,320 |
| MoE | 256 experts per layer, 8 routed + 1 shared; expert and shared FFN size 512 |
| Gated DeltaNet | 32 V heads, 16 QK heads, head dim 128; fixed-size state, about 63 MiB per sequence |
| Qwen Sparse Attention | 16 Q heads, 2 KV heads, head dim 256, RoPE on 64 dims; an indexer (4 query heads, 1 key head); attends to a budget of 512 blocks / 2048 tokens |
| Other | gated residual with 4 branches (`hc_*`); a per-layer input embedding of n-gram ("engram") rows (`per_layer_token_embd`, 128 dims per layer input, 8 heads per n-gram); 1,048,576 native context; vision encoder in a separate mmproj GGUF |
| Sampling (vendor) | Thinking: T=1.0, top_p=0.95, top_k=20. Non-thinking: T=0.7, top_p=0.8, top_k=20, presence penalty 1.5 |

Sources: the GGUF metadata \[VERIFIED from file\] and the Unsloth model card.

### 4.2 Real tensor budget, UD-IQ4_XS \[VERIFIED: exact byte counts from the GGUF\]

| Tensor class | Size | Types |
| --- | --- | --- |
| Routed experts (41 x 256) | 18.00 GB (trunk: 17.448 GB, 1.70 MB per expert on average; MTP block: 0.554 GB, Q5_K) | IQ4_XS 11.41, Q4_K 6.04, Q5_K 0.55 |
| `per_layer_token_embd` (engram table, all of shard 2) | 11.52 GB | IQ4_NL |
| Dense weights (GDN qkv/gate 0.52, output head 0.42, ssm_out 0.27, attn_q 0.19, shared experts 0.14, `hc_*` 0.33, routers 0.09 in F32, others) | about 2.15 GB | mostly Q8_0, Q5_K, Q6_K |
| `token_embd` (lookup only) | 0.35 GB | Q5_K |
| Total | 32.03 GB | |

**The engram shard is shared.** Shard 2 is byte-identical across Unsloth's UD quants: same LFS sha256 `419b9385…` for IQ1_M, IQ1_S, IQ2_M and IQ4_XS \[VERIFIED, HF API\]. Each quant therefore costs only its shard 1:

| Quant | Shard 1 |
| --- | --- |
| UD-IQ4_XS | 20.52 GB |
| UD-IQ3_XXS | 17.21 GB |
| UD-IQ2_XXS | 11.88 GB |
| Q8_0 | 38.23 GB, with its own Q8_0 engram shard of 21.76 GB |

The Unsloth repo also ships separate MTP GGUFs and **a DFlash drafter** (`MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf`, 0.43 GB) \[VERIFIED, HF API\].

### 4.3 Bytes per decoded token \[derived from exact file sizes: `docs/spec/qwen4exp_bytes_per_token.md`\]

| Read per token | Size |
| --- | --- |
| Trunk dense weights | 2.113 GB |
| Routed experts (40 layers x 8) | about 0.55 GB |
| Recurrent (GDN) state | 66 MB read + 66 MB written |
| KV + indexer reads | grow with depth: 126 MB at 128K (the indexer scans D/4 block keys) |
| **Total at depth 0 / 32K / 128K** | **2.725 / 2.788 / 2.851 GB** |

At the rated 624 GB/s the all-resident plain-decode ceiling is about **229 tok/s at depth 0 and 219 at 128K**. Revision 2's figure of 390 was wrong.

What this means for the design:
- **About 78% of decode traffic is dense weights**, read for every token. The output head alone (0.42 GB) is 15%.
- So the two biggest levers are bandwidth-efficient dense kernels, and amortising dense reads over several tokens through speculative verify windows. The expert cache is the third.
- **An MTP draft step reads 474.7 MB, 88% of it the output head.** Drafting should use a reduced-vocabulary head: the top-N most frequent tokens, lossless because verification uses the full head (D7).
- Only 10 of 40 layers keep a growing KV cache. KV plus indexer keys at 128K is 3.355 GB at F16, about 1.68 GB at int8.
- QSA attends to the top-512 blocks of 4 tokens plus a tail of up to 3 (at most 2051 cells). The indexer scan still grows with depth, so decode is not perfectly flat (Strata measured 90 → 79 tok/s from 4K to 32K).
- The residual stream is 4 x 2048 = 8192 floats (4 hyper-connection streams).
- PLE / engram rows are injected before block 1, so a lookup overlaps only block 0 unless the token is known earlier (verify windows, prefill).
- llama.cpp has no chunked GDN prefill on RDNA3 (it uses the sequential kernel), so our chunked WMMA prefill is new work and is validated against the sequential recurrence.

### 4.4 Quantization types that must be supported

- **In UD-IQ4_XS:** IQ4_XS, IQ4_NL, Q4_K, Q5_K, Q6_K, Q8_0, BF16, F16, F32.
- **In the other default quants:** IQ3_XXS and IQ2_XXS, plus whatever the shard-1 headers list.
- **For variants:** Atomic's AD files (D13). Everything there must be implemented too.

Dispatch is always on the per-tensor type, never on the file name.

## 5. Reference projects

**Strata (Niko1221/Strata, MIT): the competitor to beat on this exact machine.**
- Its "q4_lite" HIP engine 0.1.76 runs UD-IQ4_XS with:
  - a GPU expert cache and an offline expert-usage profile (`expert-profile-40x256.bin`);
  - a prepared "trunk40" GGUF;
  - MTP speculation (spec 3), int8 KV with 32K resident, and 128K max context;
  - vision on the CPU.
- **Baseline \[MEASURED, `bench/results/m0.1/ud-iq4_xs/strata-spec-on/summary.md`; median of 5; greedy, thinking off\]:**

  | Metric | Result |
  | --- | --- |
  | Decode, short prompts (chat, code, math; 256 generated tokens) | 92.6 to 125.0 tok/s |
  | Decode after 4K / 16K / 32K-token prompts | 89.6 / 86.1 / 79.3 tok/s |
  | Prefill at 4K / 16K / 32K | 1,411 / 1,550 / 1,574 tok/s |
- Its AMD notes and code may be studied closely and reused with attribution.

**llama.cpp (MIT): the correctness reference and the second baseline.**
- `ref/llama.cpp` holds three builds: HIP (gfx1101, user-level SDK), Vulkan, and the original Unsloth HIP build.
- This fork has its own GPU MoE cache (`--moe-cache-mib`).
- Baselines: tuned `--n-cpu-moe` and the MoE-cache configurations, both measured in M0 (`bench/results/m0.1/`).

**Seppia (sfumato-ai/seppia, BUSL-1.1): design reference only; never copy its code.**
- C++20/CUDA, single-stream. It has a 12 and 16 GiB expert-LRU mode, native MTP, DFlash2 and DSpark drafters, and 2-bit KV.
- Self-reported RTX 3090 numbers: 16 GiB mode at 128K, 149 tok/s plain and 471 with DFlash2, with 95 to 98% expert hit rate at 183 to 192 resident slots per layer.
- Rule of thumb: 1 GiB of VRAM is worth about 15 expert slots per layer.

**vLLM concepts:** continuous batching and PagedAttention are the model for optional concurrency (D8). OMP NInfer proves a shared-pool concurrency of 2 on one consumer GPU.

**Atomic Chat uncensored Qwen4 (AD quants):** abliterated, same shapes, its own "AD" recipes, larger than UD at comparable names (AD-IQ4_XS is 35.43 GB). One file is on disk at `~/ai/models/gguf/qwen4-uncensored/`.

## 6. The central design problem: 16 GB cannot hold the weights

### 6.1 VRAM budget at 128K, UD-IQ4_XS, headless \[ESTIMATE until M4 measures it\]

| Item | Size |
| --- | --- |
| Usable VRAM | about 16.6 GB headless; minus 0.4 GB with the display on the dGPU |
| Dense weights | 2.15 GB |
| KV + indexer at 128K, int8 | about 1.68 GB |
| Workspace and prefill scratch | 0.5 GB |
| MTP layer dense weights (its 0.55 GB of experts go through the cache) | 0.04 GB |
| **Left for experts** | **about 11.8 GB of 17.45 GB, i.e. about 68% resident** |

A DFlash drafter (0.43 GB Q8_0) costs about 250 expert slots.

Routing is skewed, so a frequency-seeded cache at 65 to 70% residency should hit well above 90% \[ESTIMATE; Seppia reports 95 to 98% at 71 to 75%\]. At UD-IQ3_XXS, shard 1 holds 17.21 GB in total, so residency approaches 90%.

### 6.2 Cost of a miss \[MEASURED inputs, ESTIMATE combination\]

| Lane | Cost per 1.71 MB expert |
| --- | --- |
| PCIe copy from pinned RAM | 73 µs |
| CPU reading it from DDR5 at 59 GB/s | about 29 µs, before compute |
| NVMe random read | 620 µs at queue depth 1 |

So NVMe never serves the per-token path. The CPU lane can beat the PCIe lane per miss, and the two can run in parallel (D5).

### 6.3 Host RAM tiers \[DECISION\]

- **Experts:** all of them in pinned RAM, about 17.6 GB at IQ4_XS. Pinning works up to at least 20 GiB.
- **Engram table (11.52 GB):** served by mmap and the page cache, so only hot rows stay resident. Each lookup is issued as soon as the token is known, overlapped with the earlier layers, and prefetched for known tokens (prefill, verify windows).
- With 30.4 GiB visible, about 28 GiB available at idle, experts at 17.6 GB and the desktop running, the engram page cache gets about 8 GB. It is measured in M4.
- UD-IQ3_XXS (about 15 GB of experts) relaxes this.

## 7. Architecture decisions

**D1. Language and stack \[DECISION\].**
- C++20 and HIP C++, device code compiled offline for gfx1101 only, single binary, no Python at runtime.
- Python is allowed for offline tooling, tests and analysis.
- The toolchain is the user-level ROCm/HIP SDK. No system install.

**D2. Driver-level work \[DECISION\].** Maximum speed is the goal, so lower-level work is done when it measurably pays.
- **Tier A (baseline):**
  - HIP runtime for memory and launches; all kernels our own.
  - No rocBLAS, hipBLASLt or MIOpen in the hot path. A library may be used as a correctness cross-check.
  - Includes HIP graphs and persistent kernels (D4).
- **Tier B:** the HSA runtime directly: our own code-object loading, AQL packets, dedicated compute and SDMA queues, CU masking.
- **Tier C:** raw KFD/DRM: user-mode queues, doorbells, direct mapping.
- **Adoption rule for B and C:** at least 5% end-to-end gain at equal correctness, or removal of a measured stall that Tier A cannot remove. A tested Tier A fallback is kept, as an explicit logged mode (rule 7, section 10).
- **Candidate wins, in priority order:**
  1. Dispatch overhead. This is largely addressed by D4; Tier B is measured against it.
  2. Miss copies on a separate SDMA queue, overlapped with compute.
  3. Kernels reading rare misses straight from pinned host memory.
  4. Clock and power-profile control during decode (D15).
  5. Direct NVMe-to-GPU transfer (a long shot).

**D3. Our own runtime format \[DECISION, rev 3\].** GGUF is an input format, not the runtime format.
- An offline converter (with our own GGUF v3 parser) writes a **maavo pack**:
  - every tensor repacked into the exact layout its kernel reads (aligned, interleaved for wide loads, scales placed for coalescing);
  - experts contiguous per (layer, expert), ordered hot to cold by measured routing frequency;
  - a header holding the hyperparameters, tokenizer and chat template.
- Loading becomes mmap plus a few large copies.
- The repack is lossless and bit-exact in dequantized values, so llama.cpp parity holds.
- Unknown quant types fail loudly.
- The GGUF reader is also used in tests to compare pack and GGUF.
- Vision weights (mmproj) are packed separately and opened only when used.

**D4. Kernels and the decode execution model \[DECISION, rev 3\].**
- **Kernels:** specialised, shape-fixed kernels for this model:
  - quantized matvec for every type in section 4.4;
  - grouped MoE expert GEMV (decode, verify windows) and GEMM (prefill);
  - Gated DeltaNet recurrent (decode) and chunked WMMA (prefill);
  - Qwen Sparse Attention with the indexer and top-k;
  - gated residual, RMSNorm, router, and sampling on the GPU.
- Each kernel ships with a CPU-reference test and a microbenchmark that reports the fraction of roofline it reaches.
- **Execution model:** a decode step is several hundred small operations within a budget of a few ms. The primary target is a **persistent decode kernel**: one resident launch per step, or across steps, with device-side scheduling of per-layer work and no host round trips. HIP graph replay is the stepping stone and the fallback. The M0 dispatch spike measures plain launches, graph replay and a persistent-kernel stub, and M3 decides from measurements.
- **CPU kernels:** AVX-512 VNNI/BF16 for the 7600X. An AVX2 variant is written only if and when the Windows port needs one.

**M0.2 spike results** \[MEASURED, `docs/reports/task_m0.2_report.md`, 2026-12-11, medians; CPU partly loaded, so host-timed rows are noisy\]:

| Quantity | Result |
| --- | --- |
| Empty-kernel launch | 2.61 µs each, back to back |
| Chain of 400 dependent tiny kernels | 1,175 µs as plain launches; 1,041 µs as a hipGraph replay |
| Persistent kernel, 400 phases (launch included) | 420 µs with 60 WGs (barrier 0.74 µs); cooperative grid sync 0.71 µs per barrier |
| VRAM | read 616 GB/s (98.8% of rated), write 581 GB/s |
| Re-reads of working sets up to 64 MiB (Infinity Cache) | 1.5 to 3.2 TB/s |
| CPU↔GPU flag round trip (host-pinned coherent memory) | 1.72 µs |
| Zero-copy kernel read of one 1.7 MB expert | 63 µs, vs 72.5 µs for an H2D copy |
| H2D copies (SDMA) beside a VRAM-bound kernel | slow the kernel by 8.5% |
| HSA AQL dispatch | no faster than HIP (2.2 to 2.4 µs per packet) |

**Decisions from the spike \[DECISION 2026-12-11\]:**
- **Persistent decode kernel confirmed** as the primary design. Graph replay saves only 11%.
- **Tier B is dropped for dispatch-overhead purposes** (no gain measured). It stays open for CU masking and queue control only.
- **The real decode ceiling uses 616 GB/s:** about 226 tok/s at depth 0.
- **Small hot data stays in the Infinity Cache:** activations, norms, router weights and the reduced draft head fit in 64 MB.

**M3.1 GEMV kernels** \[MEASURED, `docs/reports/task_m3.1_report.md`, cold cache\]:
- **Approach:** int8 activations with dot4. Their error is smaller than llama.cpp's CPU activation quantization.
- **Large dense shapes:** 78 to 95% of 616 GB/s at N=1.
- **MoE layer (3 launches):** 37.5 µs, 59% of roofline.
- **Kernel time per token** (the sum of all GEMVs, excluding GDN, attention and norms): 6.17 ms at N=1, 7.31 at N=2, 10.89 at N=4, 22.62 at N=8. Experts dominate at N of 4 and above because the union of experts grows.
- **Main leaks:**
  - about 1 ms of small GEMVs sitting on the launch floor (fixed by the persistent kernel);
  - MoE at 59%;
  - N=8 issue-bound.

**M2.4 two-term activations** \[MEASURED, `docs/reports/task_m2.4_report.md`\]:
- **Parity:** UD-IQ4_XS KL 0.007618, top-1 98.2071%; UD-IQ2_XXS KL 0.002271, top-1 98.8617%. Both pass the gate.
- **Cost, sum of all GEMVs:**

  | N | Single-term (ms) | Two-term (ms) | Change |
  | --- | --- | --- | --- |
  | 1 | 6.176 | 6.338 | +2.6% |
  | 2 | 7.311 | 7.967 | +9.0% |
  | 4 | 10.844 | 14.542 | +34.1% |
  | 8 | 22.451 | 34.167 | +52.2% |

- **N above 1 needs work:** the multi-token cost lands mostly in the MoE kernels. For the M5 verify windows these must be re-optimized, using WMMA, or f16 activations, or by sharing the hi and lo dot products across tokens.
- **Decode, unoptimized engine:** IQ4_XS 29.3 tok/s, IQ2_XXS 69.4–70.1 tok/s.

**M3.2 persistent decode kernel** \[MEASURED, `docs/reports/task_m3.2_report.md`, UD-IQ2_XXS all resident\]:
- **Kernel:** one cooperative launch per token, 60 WGs × 256 threads, 415 barriers per token, argmax on the device.
  - Greedy output and residual stream are bit-identical to the per-op path.
  - KL 0.002271, top-1 98.862%.
- **Speed:** 88.2 tok/s persistent vs 87.2 per-op (11.33 vs 11.47 ms/token).
  - Bytes roofline: 2,140,579,072 B/token = 3.475 ms = 287.77 tok/s, so both paths reach 30.7%.
  - Launch overhead was not the main cost.
- **Where the 11.16 ms goes:**
  - weight-streaming phases at 2.0–2.7× their ideal time;
  - redundant per-WG RMSNorm plus quantization in the A1 prologues, 1.5 ms;
  - barrier waits, 1.0 ms;
  - head imbalance, 131 µs.
- **\[DECISION 2026-12-12, D4 revised\]** The persistent kernel stays as the vehicle for fusion, prefetch and dataflow. The target is now the bytes roofline, not the per-op baseline. Next is M3.3: streaming efficiency (memory-level parallelism, cross-barrier weight prefetch, distributed A1, fewer and cheaper barriers).

**M3.3 streaming efficiency** \[MEASURED, `docs/reports/task_m3.3_report.md`\]:
- **Speed:** 95.1–95.4 tok/s (5 runs, chat_1), 33% of the roofline. The target of 150 was missed.
- **What helped:** specialized epilogues and rows-per-wave tuning. Cross-barrier prefetch, non-temporal loads and batched quantization did not.
- **Key finding:** the same GEMV tiles reach 85–93% of 616 GB/s in an isolated persistent grid but run about 2× slower in the full kernel, even from L2/MALL.
  - The suspected cause is fixed costs per phase (3–4 µs cold first tile, about 1.7 µs dispatch) times 415 phases of only 10–25 µs ideal each.
  - The instruction cache is a hypothesis: the code object is 181 KB against a 32 KB I-cache.
- **\[DECISION 2026-12-12\]** Fixed per-step costs are amortized by verifying several tokens per pass, so speculation (M5) moves ahead of further N=1 tuning.
  - M3.4 (GPU): fixed-cost diagnosis, distributed A1, router top-8 computed once, head balance, and a persistent kernel for N=1..4 tokens.
  - M5.1 (CPU, in parallel): MTP acceptance study with the reduced-vocabulary draft head.

**M3.4 window kernel** \[MEASURED, `docs/reports/task_m3.4_report.md`\]:
- **API:** `eval_window(1..4 tokens)` and `rollback` (a 5-snapshot GDN/conv/PLE ring, +252 MiB).
  - The N=2..4 logits are bit-identical to sequential N=1 passes.
  - KL is unchanged: 0.002271, top-1 98.8617%.
- **Fixed-cost diagnosis:** the instruction cache accounts for only about 1.5 µs per phase. The remaining 7.4–8.7 µs is cold data plus latency ramp-up.
- **Distributed A1 and top-8 computed once:** these cut the phase total from 10.48 to 9.05 ms.
- **Per-pass time** (median of 12 runs, with the CPU loaded by M5.1):

  | N | ms per pass | tok/s if all accepted | Break-even accepted tokens per pass |
  | --- | --- | --- | --- |
  | 1 | 9.47 | 105.6 | – |
  | 2 | 13.29 | 150.5 | 1.40 |
  | 3 | 18.40 | 163.1 | 1.94 |
  | 4 | 21.05 | 190.0 | 2.22 |

- **N=4 costs 2.22× N=1, against the near-flat per-pass cost the plan assumed.** The dense GEMVs grow with N (two-term dot work) and the MoE grows with the expert union. Making N>1 nearly flat is the next kernel lever: WMMA int8, or dequantizing once and reusing across N.

**M3.5 window GEMVs** \[MEASURED, `docs/reports/task_m3.5_report.md`, CPU loaded by M5.1\]:
- **Per-pass time:** N=1 9.122, N=2 11.916, N=3 16.192, N=4 19.349 ms.
  - Each weight block is now dequantized once per window, and there is a dedicated N=3 kernel. Outputs are still bit-identical.
- **N-scaling, 10.2 ms from N=1 to N=4:**
  - MoE gate/up plus down, about 4.2 ms;
  - GDN step 624 → 1638 µs (state re-read per token);
  - hc down and up, about 0.7 ms each.
- **Next:** M3.6 targets a register-resident GDN step that reads the state once per window, an MoE redesign so each union expert is read once and all its tokens are served from that read, and head balance.

**M3.6** \[MEASURED, `docs/reports/task_m3.6_report.md`\]:
- **Per-pass time:** N=1 8.586, N=2 11.224, N=3 14.651, N=4 17.191 ms. Bit-identical; break-even accepted tokens 1.31 / 1.71 / 2.00.
- **Changes:** expert token mask, register-resident GDN step (N≥2), QSA cell list in LDS.
- **Mean expert union per layer:** 8.0 / 12.9 / 16.9 / 20.3 for N = 1..4.
- **Key finding:** the MoE tile structure moves expert bytes at only 200–300 GB/s even with no compute, so the loads are the problem, not the arithmetic.
- **Build noise floor:** about ±0.2 ms, because register allocation shifts across the whole kernel.

**\[DECISION 2026-12-12\] M3.7: cross-phase load pipelining with a hand-written barrier.**
- **Cause:** prefetch failed in M3.3 because the compiler's release/acquire fences wait on every outstanding load (vmcnt).
- **New barrier:**
  - Release waits only on stores (`s_waitcnt_vscnt`), then the atomic arrive.
  - Waiters poll with scalar loads (glc, counted in lgkmcnt), so vector weight loads stay in flight.
  - Acquire invalidates only GL0/GL1 for activation data. Weights are immutable.
- **Effect:** each WG issues its next-phase weight loads before arriving, so streaming overlaps the barrier and the phase ramp. This is the analog of instruction-pipelined megakernels.
- **Also in M3.7:** restructure MoE loads so expert bytes stream at full bandwidth, and use producer/consumer counters where a full barrier is not needed.

**M3.7** \[MEASURED, `docs/reports/task_m3.7_report.md`\]:
- **Barrier:** the hand-written barrier is exact and shows no vmcnt wait on the barrier path (ISA checked for N=1).
- **Per-pass time:** N=1 8.399, N=2 11.036, N=3 14.349, N=4 17.058 ms. That is −0.15 to −0.30 ms, about the size of the noise floor.
- **Negative results:**
  - Cross-phase touch prefetch, deeper gate/up rings (they spill at the 256-VGPR cap) and flood prefetch were all slower.
  - The MoE gate/up row pattern streams at about 580 GB/s by itself. The 13 µs phase is dominated by fixed per-phase costs and the cold DRAM ramp.
- **\[DECISION 2026-12-12\]** N=1 kernel tuning has reached diminishing returns.
  - Next is M5.2 (speculative decoding).
  - Kernel work resumes later with structural changes: splitting the monolith for register pressure, moving table init and dispatch off the critical path, idle-WG touches.

**M4.1 expert cache** \[MEASURED 2026-12-12, `docs/reports/task_m4.1_report.md`, rerun `bench/results/m4.1/planner_*`\]:
- **Design:** pinned host store, a VRAM slot arena (230 slots × 41 layers = 12,535 MiB, 89.8% of experts resident), a device table, an LFU-decay policy thread, and a zero-copy miss lane in the kernel.
  - Slot refills use shader copies. SDMA refills gave wrong tokens and page faults, then wedged the GPU (MES hang). Recovery used `amdgpu_gpu_recover`.
- **UD-IQ4_XS parity:** KL 0.007618, top-1 98.2071%, hit rate 99.668% at 200 slots.
- **UD-IQ3_XXS, 12 prompts × 3 runs, 256 tokens, thinking on:**
  - plain 103.65–104.50 tok/s;
  - speculative (adaptive k, V=32768) 123.68–169.68, median over the 12 prompts 135.09 (chat 125–134, code 136–142, math 157–170, multilingual 124–137);
  - trunk hit rate 99.952–99.997%;
  - exactness OK; all 12 ctests pass.
- **UD-IQ4_XS speed (M4.1b, `docs/reports/task_m4.1b_report.md`, Q5_K hc-up path added; 189 slots per layer, 12 prompts × 3 runs, 256 tokens):**
  - plain 102.88–105.06 tok/s (target ≥100: **met**);
  - speculative (adaptive k) 116.79–153.33, median over the 12 prompts 132.705 (chat 126.65–134.12, code 129.56–133.55, math 146.98–153.33, multilingual 116.79–136.86);
  - trunk hit rate 99.164–99.891%, 0.348–2.674 misses per token, 0.8–5.8 MiB PCIe per pass;
  - exactness OK.
  - **Against Strata:** about 1.13× its median of about 117. The target of ≥180 is **not met**.
  - One cold-run outlier of 78 ms per token is not investigated.
- **Coherence review** (`docs/reports/review_m4.1_cache.md`):
  - The epoch logic is sound.
  - Table pointers are not written atomically: `cache_set_entry` does a b128 plus a b64 store at 8-byte alignment. Torn pointers are the leading suspect for the SDMA failures.
  - `seed()` and bind still use DMA.
  - There is no range check on table pointers, so one bad pointer means a GPU fault and an MES hang.
  - **\[DECISION\]** M4.1c follows M4.1b: 64-bit atomic pointer stores and loads, shader-only seed and bind, a debug table audit with range-check counters, a poison flag for the policy thread, and the A/B test that confirms the root cause.

**M5.1 MTP acceptance** \[MEASURED on the CPU reference, greedy, `docs/reports/task_m5.1_report.md`\]:
- **Correctness:** the MTP path matches llama.cpp's `graph_mtp`. Input h_{t-1} gives 79.8% draft-1 agreement vs 65.9% for h_t. `truncate_mtp` rollback is bit-exact.
- **E[accepted+1], IQ2_XXS, full head** (2148 positions per type):

  | Type | k=1 | k=2 | k=3 | k=4 |
  | --- | --- | --- | --- | --- |
  | Chat | 1.77 | 2.32 | 2.69 | 2.95 |
  | Code | 1.81 | 2.43 | 2.90 | 3.26 |
  | Math | 1.93 | 2.78 | 3.53 | 4.20 |
  | Multilingual | 1.82 | 2.46 | 2.94 | 3.30 |

- **IQ4_XS** (fewer prompts): k=1 about 1.85–1.95, k=4 only 2.5–2.9. The difference follows each file's MTP and head weights, cause unknown, so IQ4_XS is the conservative case. Open item: run llama.cpp MTP on IQ4_XS.
- **Reduced-vocabulary draft head:** V=8192 costs 11.5 MB/step on IQ2_XXS (Q5_K) vs 349.6 MB for the full head. At k=4, V=32768 loses 4–8% of E. V ≤ 8192 rows are the trustworthy ones, because only about 6.4K–8K distinct tokens were seen.
- **Estimate, IQ2_XXS chat, M3.6 per-pass times, draft cost excluded:**
  - k=1: 1.77 / 11.224 ms = 158 tok/s;
  - k=2: 2.32 / 14.651 = 158;
  - k=3: 2.69 / 17.191 = 156.
  - Draft steps (the MTP block, about 57 MB, plus the reduced head) add cost on top.
  - Reaching ≥180 needs flatter passes (M3.7) and a cheap draft kernel.
- **\[DECISION 2026-12-12\]** M5.2, after M3.7 lands: a GPU MTP draft kernel (persistent style, V=8192 head, own KV), a speculative loop over `eval_window` and `rollback`, and adaptive k per measured acceptance. Greedy first, exact sampling later.

**M5.2 GPU MTP speculation** \[MEASURED, `docs/reports/task_m5.2_report.md`, UD-IQ2_XXS, thinking on, 256 tokens\]:
- **Exactness:** output equals plain greedy token for token on 12 prompts (ctest `gpu_spec`). The GPU draft reproduces the CPU acceptance within 0.005.
- **Plain decode:** 118.0–118.4 tok/s.
- **Adaptive-k speedup** (adaptive k is never below plain on any prompt):

  | Draft head | Chat | Code | Multilingual | Math |
  | --- | --- | --- | --- | --- |
  | V=8192 | +13.8% | +14.5% | +12.5% | +38.2% |
  | V=32768 | +19.6% | +21.5% | +22.0% | +49.5% |

- **Limit:** the verify pass (N=2 11.06 ms vs N=1 8.40). A draft step costs about 0.25 ms per token step; a draft call is 0.4–1.8 ms.
- **\[DECISION 2026-12-12\]** The default draft head is V=32768. It beat the full head in every cell.
- **\[DECISION 2026-12-12\]** The all-resident path is proven, and the speed targets are defined on UD-IQ4_XS, so M4.1 (expert cache) is next.
  - Flattening the verify pass returns as kernel work after M4.1.
  - Design: `docs/reports/design_flat_verify.md`.
    - The MoE accounts for about 53% of the N=1→2 growth, the hc chain about 21%, dense GEMVs about 25%.
    - About 0.9 ms of in-kernel excess has no attributed cause yet.
    - Queued M3.8, after M4.1b and M4.1c: an attribution harness, then exact changes (balanced row partition, the GQ phase fused into the gate/up epilogue, a dense pipelining probe at N≤2).
    - Targets: N=2 ≤ 10.3 ms, N=3 ≤ 13.2, N=4 ≤ 15.8, N=1 ≤ 8.45. M3.9 (structural) follows once attribution exists.

**D5. Memory manager and miss handling \[DECISION, rev 3\].**
- One VRAM arena allocated at start; no allocator calls in the decode loop.
- A per-layer GPU expert slot cache with a device-side lookup table, so a hit needs no CPU round trip. It is seeded from a static usage profile measured offline and then adapted dynamically (LFU/LRU, tuned in M4).
- **M2.3 routing study** \[MEASURED on the F32 reference, 42K-token corpus, teacher-forced in token order; `docs/reports/task_m2.3_report.md`\]:

  | Policy, 180 slots per layer | Hit rate | Misses per token |
  | --- | --- | --- |
  | LFU with decay (half-life about 125 tokens) | 99.38% | 1.99 |
  | LRU | 99.34% | 2.12 |
  | Static oracle profile | 97.70% | 7.37 |
  | Static held-out profile | 92.10% | 25.3 |

  - Expert usage is strongly domain-dependent (code and prose ranks are uncorrelated), and recency matters most. The previous token's experts already cover 54% of the next token's.
  - Next-layer prediction from the end of layer L contains 82.3% / 91.7% / 94.5% of the true experts at top-8 / 12 / 16, and catches 63% / 80% / 87% of the misses.
  - Estimated stall per token (layer timing assumed, CPU compute estimated): 125 µs PCIe only; 59 µs with the CPU lane; 41 µs with the CPU lane and top-16 prefetch.
- **\[DECISION 2026-12-11\] Cache policy:**
  - Use the dynamic LFU-with-decay policy (LRU is the equivalent fallback), held in a device-side table. The static usage profile only seeds the initial residency.
  - Prefetch from the end of layer L with top-16.
  - Misses are split between the PCIe lane and the CPU lane.
  - At 65 to 70% residency the expert cache costs only about 1 to 2% of a token. **The dense path and speculation are the real battle.**
- **Expert prediction and prefetch:** apply layer L+1's router to layer L's residual (and to verify-window tokens) to predict next-layer experts, so their copies start one layer early. M2 measures the accuracy offline on the CPU reference.
- **Miss lanes \[rev 3, corrected by M0.2\]:** a PCIe copy and a zero-copy read share one about 28 GB/s link, so together they form **one PCIe lane**. There are two independent lanes:
  - **PCIe lane.**
    - A zero-copy read is used for one-off misses: 63 µs, no slot eviction.
    - An SDMA copy into a cache slot is used for experts worth keeping: 72.5 µs.
    - Which one, per expert, is the cache policy's decision.
  - **CPU lane.** The CPU computes the expert with AVX-512 from DDR5 (59 GB/s) and returns a 2048-element vector through a coherent flag handshake (1.72 µs round trip).
  - The split between the lanes is tuned by measurement.
- Prefill may use a different residency policy from decode.
- Tier budgets are computed at startup from the measured free VRAM and RAM.

**D6. KV, state and prefix caching \[DECISION, rev 3\].**
- Paged KV from day one, int8 first; lower-bit KV is a later experiment gated by quality.
- GDN state is kept per sequence in a slot table.
- **Prefix caching is required (M7):** paged KV blocks are shared by prefix hash, and GDN-state checkpoints (about 63 MB each) are stored at chunk boundaries, so a resent prompt resumes from the longest cached prefix.
- Checkpoints may spill to pinned RAM.

**D7. Speculative decoding \[DECISION, rev 3\].** Dense weights dominate decode traffic, so verify windows are the largest single multiplier.
- The decode loop is designed around verify windows from the first fast kernel.
- **M5: native MTP** (block 40, already in the file), with exact rejection sampling and GDN-state rollback.
- **M8: DFlash** (the drafter in Unsloth's MTP folder, and RadixArk's DFlash2).
- The default drafter is whichever gives the highest net tok/s per task type (chat, code, math).
- The target forward pass must expose the hidden features drafters need, at zero cost when no drafter is active.
- **Reduced-vocabulary draft head:** an MTP draft step reads 474.7 MB, 88% of it the full output head. Drafts use a head restricted to the most frequent tokens (size tuned by acceptance rate). This is lossless because verification always uses the full head.

**D8. Scheduler and concurrency \[DECISION\].** A scheduler interface with a C=1 fast path that has zero batching overhead. C>1 (target 4, one shared KV pool) is a flagged mode, benchmarked against C=1, and must never lower C=1 speed.

**D9. Server \[DECISION\].**
- A built-in HTTP server with OpenAI `/v1/chat/completions` and Anthropic `/v1/messages`.
- Streaming, thinking and effort control, an API key option, prefix-cache-aware.
- Written after the core is correct. Image content parts are accepted when vision is enabled.

**D10. Engineering hygiene \[DECISION\].**
- CMake and a local test script.
- `doctor` records the machine profile.
- Deterministic seeds.
- Every benchmark is stored with the commit, the machine profile, the driver and HIP versions, the power cap, the clocks and the exact command.

**D11. Platform layer \[DECISION, rev 3\].**
- OS-specific code lives only behind `src/platform/` (Linux implemented; a Windows implementation exists for `doctor`).
- Shared code carries no `#ifdef` for the OS.
- Linux-only driver-level work (Tier B/C, D15) sits behind the same interface. A Windows port then gets the Tier A paths.
- There is no Windows parity gate per milestone.

**D12. Vision \[DECISION\].**
- An optional module, built late (M11).
- Encoder weights are loaded on the first image, run in the prefill scratch arena, and temporarily evict expert slots if needed.
- Image tokens enter the paged KV.
- Acceptance includes the text-only A/B check: within 1% and the same VRAM budget.

**D13. Model defaults \[DECISION\].**
- The default is the Unsloth UD quants, selected explicitly in config.
- Abliterated variants run when their file is passed explicitly. They are never the default and never auto-selected.

**D14. Custom quantization \[DECISION, rev 3: research track, gated\].**
- Experts (and possibly dense weights) may be requantized offline into formats designed for fast RDNA3 dequantization and for our VRAM budget, possibly with mixed precision by expert hotness.
- Gate: KL divergence against a high-precision reference (Q8_0 or BF16) that is no worse than the UD quant it replaces, at equal or smaller size. Mean KL, top-1 agreement and the p99 KL tail are reported.
- It is never the default without an explicit decision recorded here.

**D15. Host settings that need root \[DECISION, rev 3\].**
- Candidates: the GPU performance level and power profile in sysfs, clock floors during decode, and raising memlock if ever needed.
- Require a measured gain before proposing an optional administrative change.
- The engine reads the settings and logs them, and works without them.
- Baselines are measured at stock settings.

## 8. Licensing rules for agents

- Seppia (BUSL-1.1): read documentation and benchmarks for ideas. **Do not copy code.**
- Strata (MIT), llama.cpp and ggml (MIT): may be studied and reused with attribution and the license notice preserved.
  - GGUF layouts and quant formats are the specification we implement.
  - Ported lookup tables carry an MIT attribution header.
- Model weights keep their own licenses (Apache 2.0).

## 9. Roadmap and exit criteria

Each milestone ends with a written report in `docs/reports/`, not a claim of completion.

| # | Milestone | Exit criteria |
| --- | --- | --- |
| M0 | **Baselines and facts** | 1. `doctor` measured (done 2026-12-11).<br>2. Strata baseline (done).<br>3. Tuned llama.cpp HIP and Vulkan baselines and reference logits on UD-IQ4_XS, then UD-IQ3_XXS.<br>4. Dispatch spike: launch overhead, graph replay, persistent-kernel stub, HSA/AQL dispatch.<br>5. Expert-routing statistics.<br>6. Numeric targets set. |
| M1 | **Spec, loader, converter, tokenizer** | 1. Exact model spec (`docs/spec/`).<br>2. GGUF parser lists every tensor of every target file.<br>3. maavo pack converter with a lossless round-trip test.<br>4. Tokenizer and chat template identical to llama.cpp on the corpus. |
| M2 | **Correct forward pass** | 1. CPU reference (all quant types, F32 math).<br>2. Simple GPU path.<br>3. Per-layer outputs and final logits match llama.cpp: top-1 agreement and mean KL on the parity corpus.<br>4. Router-prediction accuracy study. |
| M3 | **Fast decode, all resident (UD-IQ2_XXS)** | 1. Optimized kernels with a roofline report.<br>2. Persistent kernel vs graphs decided by measurement.<br>3. Tier B go/no-go for decode. |
| M4 | **Expert cache and miss lanes (UD-IQ3_XXS, UD-IQ4_XS)** | 1. Tiered store and device-side slot cache.<br>2. Prediction and prefetch.<br>3. The three miss lanes.<br>4. Hit rates, miss costs and RAM budget measured. |
| M5 | **MTP speculation** | 1. Verify windows, exact rejection sampling, GDN rollback.<br>2. Exactness tests.<br>3. Acceptance rate and net speedup per task type. |
| M6 | **Fast prefill** | 1. Chunked GDN and attention on WMMA, grouped expert GEMM.<br>2. 4K to 128K throughput measured.<br>3. Tier B/C go/no-go for prefill and the miss path. |
| M7 | **128K context and prefix caching** | 1. Paged int8 KV and the sparse-attention indexer.<br>2. Needle tests at 32K, 64K and 128K.<br>3. Decode-vs-depth curve.<br>4. Prefix-cache hit path with GDN checkpoints, measured on a multi-turn agentic replay. |
| M8 | **DFlash drafters** | Head-to-head against MTP per task type; the default is the best net tok/s. |
| M9 | **Server** | 1. OpenAI and Anthropic endpoints, streaming, thinking control.<br>2. Works end to end with a real coding agent (the pi harness). |
| M10 | **Optional concurrency** | C=4 on a shared pool at 128K total; C=1 unchanged when off. |
| M11 | **Vision** | Encoder parity against llama.cpp; the text-only A/B check passes. |
| M12 | **Variants and custom quant** | 1. AD and other abliterated files pass the M2 suite (speed table against equal-size UD files).<br>2. D14 results. |
| M13 | **Web dashboard** (2026-12-22) | 1. Live numbers, request history, log import.<br>2. Controls: start, stop, restart, mode, model menu, cancel.<br>3. Graphs.<br>4. A/B: no text-speed loss with the dashboard off, running, or open in a browser. |

**Sequencing and parallel work.**
- M3 and M4 hold most of the risk. Prefill kernels (M6) may start in parallel once M2 is correct.
## 11. Validation and benchmarking protocol

- **Parity \[DECISION 2026-12-11, revised after M2.1\]:**
  - Corpus: the fixed corpus in `bench/corpus/` (prose, code, multilingual), 10 chunks of 4096.
  - Measures: top-1 match and mean, p99 and max KL.
  - **The model is numerically sensitive** (`docs/reports/task_m2.1_report.md`). llama.cpp's own CPU and HIP backends disagree by mean KL 0.070 (top-1 95.10%), and near-tied routing amplifies small rounding differences.
  - **The oracle is our F32 CPU reference** (`maavo-ref`). Against the llama.cpp CPU base it gets KL 0.0444 and top-1 95.22%: closer than llama.cpp HIP gets to the same base, so the reference meets the rule.
  - **Engine gate:** against `maavo-ref` logits, the engine must have mean KL no larger than llama.cpp HIP's (llama.cpp HIP scored against the F32 base, the same direction the engine is scored in: mean KL 0.021615, top-1 96.590%, measured 2026-12-12, `bench/results/m2.2/llamahip_vs_f32/`), plus per-kernel tests against the reference ops.
  - **M2.2 result (2026-12-12, `docs/reports/task_m2.2_report.md`):**
    - UD-IQ2_XXS with VRAM experts: KL 0.010689, top-1 96.7953%. Passes.
    - UD-IQ4_XS with host-pinned experts: KL 0.027220, top-1 96.2335%. Fails.
    - The cause is the int8-per-32 activation format from M3.1. The CPU reference with that format emulated gives 0.027164.
    - A two-term int8 activation (hi plus residual, about 15 bits) cut KL on chunks 6–7 from 0.0789 to 0.0164 in CPU emulation.
  - **\[DECISION 2026-12-12\] Activations are two-term int8 (hi + lo residual per 32-block) in every decode GEMV and MoE kernel (task M2.4).**
    - Decode is memory-bound, so the extra dot4 work should be nearly free. M2.4 measures the cost per kernel.
    - The single-term format stays only if a kernel shows a measured loss above 3% and the gate still passes without it.
  - Lossy D14 formats are judged against a Q8_0 or BF16 F32 reference instead.
  - Open: per-layer agreement with llama.cpp was only sampled (3% rms at layer 0, growing to 10–14%). A teacher-forced per-layer comparison is still to do.
- **Speed:**
  - decode at short context and at 32K, 64K and 128K depth;
  - cold prefill at 4K, 16K, 32K and 128K;
  - separate chat, code and math prompt sets;
  - medians of repeated runs at the stock power cap;
  - always with the Strata and best-llama.cpp numbers from the same machine profile beside ours.
- **Resource use:** peak VRAM, peak and resident RAM, PCIe traffic per token, expert-cache hit rate per layer.
- **Long context:** needle-in-haystack at several depths, plus a multi-turn agentic replay (with prefix caching).
- **Regression A/B:** text-only decode and prefill with each optional feature off or compiled out, against built in.
- **Drafters:** plain against MTP against DFlash, per task type.

## 12. Risks and open items

**Risks**
1. **Dense weights dominate.** Even at 100% expert hit rate, plain decode is bounded at about 229 tok/s. Mitigation: kernel efficiency and speculation (D4, D7).
2. **ROCm on gfx1101 is user-level only on this machine.** Driver or toolchain drift on a rolling distro. Mitigation: pin the SDK version in `ref/BUILD_INFO.md` and in our build; keep Tier A fallbacks.
3. **GDN-state rollback in speculation is intricate.** Mitigation: verify-window design from M3 on.
4. **Qwen4 is a week old.** llama.cpp and the files are still changing. Mitigation: pin file hashes and the reference llama.cpp build.
5. **Reference-project numbers are self-reported** (except Strata, which we measure).
6. **The 30.4 GiB of host RAM is shared** by the pinned experts, the engram page cache and the desktop. Mitigation: per-machine budgets, IQ3_XXS.
7. **Persistent kernels on RDNA3** (forward-progress and occupancy assumptions, preemption by the display compositor when the display is on the dGPU). Mitigation: measure in the M0 spike; headless is the tuned mode.

**Open**
1. Exact model math: `docs/spec/qwen4exp_model.md` (M1.0, done 2026-12-11). Its section 8 open list carries over: the parity-logit backend and flags, whether the QSA self-exclusion and the 248044 n-gram reset match HF, the end-of-generation token set, and the default for thinking.
2. RAM speed and channel count: needs `sudo dmidecode -t memory` (an administrative step, low priority).
3. NVMe throughput at queue depth above 1: not measured.

## 13. Sources

- Seppia: github.com/sfumato-ai/seppia (README, DESIGN.md).
- Strata: github.com/Niko1221/Strata, docs/AMD_HIP.md; the local install under ~/.local/share/strata.
- Qwen4-35B-A3B GGUFs and sizes: huggingface.co/unsloth/Qwen4-35B-A3B-GGUF (HF API tree listing with LFS hashes, 2026-12-11).
- Atomic Chat: huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF.
- DFlash: arXiv:2602.06036; RadixArk/Qwen4-35B-A3B-Dflash2.
- llama.cpp: Unsloth fork build 13042, commit 68f578885 (`ref/BUILD_INFO.md`).
- Measurements came from the hardware diagnostic and benchmark runs summarized in the reports.

## 14. Revision log

- **Revision 3 (2026-12-11)**
  - Real tensor budget; first measurements; Strata named as the competitor.
  - Linux-first; cross-compatibility dropped.
  - New or changed decisions: D3, D4, D5, D6, D7, D11, D14, D15.
  - Roadmap reordered.
- **2026-12-12:** M2.2 done (first GPU forward). Gate re-measured like-for-like; two-term int8 activations decided (section 11), task M2.4.
- **2026-12-12:** M2.4 done. Both models pass the parity gate with two-term activations, so M2 is complete. M3.2 (persistent decode kernel) started.
- **2026-12-12:** M3.2 done (persistent kernel works; 88.2 tok/s, 30.7% of the bytes roofline). D4 revised, M3.3 started.
- **2026-12-12:** M3.3 done (95.3 tok/s). Speculation moved ahead; M3.4 and M5.1 started.
- **2026-12-12:** M3.4 done (window kernel, N=1 at 105.6 tok/s). Waiting for M5.1 acceptance rates.
- **2026-12-12:** M3.5 done (N=4 19.35 ms per pass). M3.6 started.
- **2026-12-12:** M3.6 done (N=1 8.586 ms, N=4 17.191 ms). M3.7 (load pipelining across barriers) started.
- **2026-12-12:** M5.1 done (MTP acceptance). M5.2 queued after M3.7.
- **2026-12-12:** M3.7 done (N=1 8.399 ms). M5.2 started.
- **2026-12-12:** M5.2 done (exact MTP speculation, +20–50%). Draft V=32768 is the default. M4.1 started.
- **2026-12-12:** M4.1 done except the IQ4_XS speed run. IQ3_XXS: plain 104 tok/s, speculative median 135 tok/s. M4.1b started.
- **2026-12-12:** M4.1b done. UD-IQ4_XS: plain 103–105 tok/s, speculative median 132.7 tok/s. M4.1c (cache hardening) started; M3.8 next.
- **2026-12-12:** M4.1c done (`docs/reports/task_m4.1c_report.md`): atomic b64 table pointers, shader-only seed and bind, range check plus audit, poison flag and pass guard. 12/12 ctests; speed unchanged (plain −0.21%, spec +0.54%). The DMA A/B could not separate the two candidate fixes. Static one-time DMA uploads (dense arena, parameter blocks) are accepted because they finish before any kernel runs. M3.8 started.
- **2026-12-12:** M6.1 (batched prefill) and M9.1 (server, CPU only) run in parallel with M3.8. GPU use is serialized through `scripts/gpu_run.sh` (flock); timing batches hold the lock for the whole batch.
- **2026-12-12:** M9.1 done on the CPU (`docs/reports/task_m9.1_report.md`, runbook `docs/RUNBOOK_server.md`). OpenAI and Anthropic endpoints with streaming, tools and thinking; 21 tests; ASan, UBSan and TSan clean. Not run on the real engine yet. Sampling is greedy only (400 otherwise). The server holds a copy of the speculative loop with fixed k. M5.3 started: sampling plus a streaming `generate_spec`.
- **2026-12-12:** M3.8 done (`docs/reports/task_m3.8_report.md`). No change kept; per-pass N=1..4 is 8.462 / 11.165 / 14.260 / 16.899 ms.
  - Attribution: MoE gate/up plus down is 24–28% of the pass, and gate/up is compute and latency bound (cache-resident time is 88–92% of cold).
  - Dense classes grow with N inside the tile code, not because of the monolith.
  - **\[DECISION\]** The value of a flat verify pass is about 2× (for example, IQ2_XXS at N=4 with E≈2.9 would reach about 340 tok/s if the pass stayed at N=1 cost). M3.9 is a WMMA int8 experiment for the MoE and dense tiles at N=2..8 in the isolated `phase_bench` harness, with a decision rule fixed in advance, then integration.
  - M8.1 runs in parallel: a CPU-only acceptance study of the DFlash drafter, since block drafting needs a flat verify pass to pay off.
- **2026-12-13:** M3.9 done with a negative result (`docs/reports/task_m3.9_report.md`).
  - The WMMA int8 tiles are bit-exact (68/68 configs) but slower in isolation: MoE gate/up N=1→4 is 13.6→59.1 µs for dot4 vs 32.4→98.4 for WMMA, and qkvz 33.9→67.2 vs 73.2→95.0.
  - The cause is 256 VGPRs with spills, plus no LDS left for staging (31472 of 32768 B used).
  - The code stays behind `M39_WMMA=0`.
  - **\[DECISION\]** Verify-pass flattening is shelved: M3.8 and M3.9 both came out negative. Effort moves to prefill (M6.1), sampling (M5.3) and the server end to end. Flattening returns only with a new idea, such as a different VGPR and LDS budget once the monolith is split.
- **2026-12-13:** M5.3 done (`docs/reports/task_m5.3_report.md`).
  - **Exactness:** sampled speculation matches plain sampling statistically (1000 seeded runs × 2 settings, worst z +2.15 vs a limit of 3.5; the negative control is rejected at z 17.6). Greedy is unchanged. The GPU sampler draw costs about 0.5 ms.
  - **UD-IQ4_XS at T=0:** adaptive spec median 133.865 tok/s; plain 103.32 (−1.2%, cause unknown).
  - **UD-IQ4_XS at T=0.7, top_p 0.95:** plain 95.3, adaptive spec 123.7 (1.298×), pooled acceptance 0.728.
  - The server takes sampling parameters and uses the shared loop with `--spec-adaptive`.
  - **\[DECISION\]** When a request has no sampling parameters, the server will use the model's recommended thinking-mode settings (from the GGUF or model card) instead of greedy. This goes into the server end-to-end task (M9.2), which runs after M6.1 lands `Engine::prefill`.
- **2026-12-13:** M6.1 done (`docs/reports/task_m6.1_report.md`).
  - **Batched prefill, median tok/s:**

    | Length | UD-IQ4_XS cache | UD-IQ2_XXS VRAM | Strata |
    | --- | --- | --- | --- |
    | 512 | 2,291 | 2,301 | – |
    | 4K | 2,836 | 2,695 | 1,411 |
    | 16K | 2,614 | 2,492 | 1,550 |
    | 32K | 2,484 | 2,375 | 1,574 |

    That is 1.6–2.0× Strata; the target of 3,100 is **not met**.
  - **KL gate:** 0.012169 / 97.52%. Pass.
  - **Greedy continuation:** differs from teacher-forced prefill on 2/9 (IQ4_XS) and 3/9 (IQ2_XXS) prompts, always at generated token ≥26. Likely F16 vs int8 activations plus near-ties; not isolated.
  - **Where the time goes at 32K:** MoE 24%, QSA attention 12%, GDN scan 12%, GDN gemms 12%, QSA score/top-k 10%.
  - **Default:** off, because scratch plus staging take 638 MiB from the expert cache.
  - **\[DECISION\]** Batched prefill becomes the default. Its scratch is reused or overlaid where possible, and the decode hit-rate cost of the remaining VRAM is measured.
  - M6.2 next: chunked GDN scan, attention gather/score rework, a final-state comparison against teacher-forced. M9.2 runs in parallel: server end to end.
- **2026-12-13:** M9.2 done (`docs/reports/task_m9.2_report.md`). maavo-server runs end to end on UD-IQ4_XS: cache, adaptive spec, batched prefill.
  - **Sampling defaults** come from the GGUF `general.sampling.*` keys: temp 1.0, top_k 20, top_p 0.95.
  - **API coverage:** OpenAI, Anthropic, tools, thinking and multi-turn all work. pi works against maavo on port 8081; the Strata entry is untouched.
  - **Decode** in the server: about 85–113 tok/s.
  - **Long prompt** (15,558 tokens): 7,355 ms warm (2,115 tok/s) vs 23,499 ms cold.
  - **Short prompts:** batched prefill has a fixed cost of 0.2–0.3 s. For a 38-token prompt it takes 290 ms batched vs 187 ms teacher-forced.
  - **\[DECISION\]** Fix the fixed cost and the cold first request in M6.2, not with a mode switch by size.
  - Open item: batched prefill cannot be cancelled mid-request.
- **2026-12-13:** M8.1 done (`docs/reports/task_m8.1_report.md`).
  - The drafter file is DFlash2. It accepts fewer tokens than the updated MTP at equal N on every task type (N=4, chat: 2.233 vs 2.689). With the measured verify-pass curve it gives no gain over MTP.
  - **\[DECISION\]** DFlash2 is not built (M8 shelved), unless verify passes become nearly flat in N.
  - **Key side finding:** the UD-IQ4_XS file carries the *older* MTP release (Unsloth `MTP/README.md`, `graft_mtp.py`). This explains M5.1's IQ4_XS depth collapse.
  - M5.4: load the updated standalone MTP for IQ4_XS and re-measure.
- **2026-12-13:** M5.4 done (`docs/reports/task_m5.4_report.md`). The updated MTP (`mtp-Qwen4-35B-A3B-Q4_K.gguf`, `--mtp-file`) restores IQ4_XS deep acceptance (k=4 E: 2.49–2.94 → 3.31–4.18).
  - **GPU, T=0, medians over 12 prompts:** fixed k=2 137.36 tok/s, k=3 134.53 (was 115.38), adaptive 134.06 (+0.16%).
  - The adaptive controller is tuned to the old acceptance curve. On math, k=3 gives 175.35 vs 170.55 adaptive.
  - **\[DECISION\]** maavo-server loads the updated MTP by default when the file is present. M5.5 re-tunes the draft controller using measured per-pass costs and acceptance.
  - Decode is still capped by verify cost: the best median is about 137 tok/s vs the 180 target.
- **2026-12-13:** M6.2 done (`docs/reports/task_m6.2_report.md`).
  - **Default:** batched prefill is on, chunk 2048. Its scratch lives in lent cache slots, so decode loses no slots; decode is −1.03% plain / −0.61% spec, cause unknown.
  - **Prefill tok/s, 4K/16K/32K/64K/128K:** 2,769.5 / 2,663.3 / 2,624.7 / 2,169.1 / 2,031.1. That is 1.7–2.0× Strata; the target of 3,100 is **not met**.
  - **KL gate:** 0.012478 / 97.5721%. Pass.
  - **Late greedy divergences** are explained as near ties (top-1/top-2 gaps of 0.0011–0.114).
  - **Fixes:** the fixed cost on a 38-token prompt drops 178.5 → 152.9 ms. The cold first request (engram table page-in) drops about 13.0 → 6.5 s at 16K. Prefill cancellation exists in the engine, but the server does not wire it yet.
  - **Open:** the `pf_hc_norm` regression (about 40 ms at 16K); the range check now spans the whole arena; the chunked GDN scan is not worth it (estimated about 60 ms at 16K).
  - **Next:**
    - M5.5: re-tune the draft controller, the server's default MTP file and cancel wiring, and revert `pf_hc_norm`.
    - M7.1: decode at depth (target ≥120 tok/s at 32K, never measured), 128K, and prefix caching across turns for agentic use.
- **2026-12-13:** M5.5 done (`docs/reports/task_m5.5_report.md`).
  - **Draft controller** (UD-IQ4_XS, updated MTP, medians over 12 prompts):
    - T=0: adaptive 137.08 tok/s vs best fixed k=2 at 137.09; mean 139.91 vs 138.72;
    - T=0.7: adaptive 125.56 vs k=2 at 125.75.
    - On math it still loses to k=3 (math_1: 169.84 vs 172.59).
  - **Server defaults:** spec adaptive on, updated MTP file used when present (logged, `--no-mtp-file`), prefill cancel wired.
  - **`pf_hc_norm`:** recovers only 17 of the ~40 ms.
  - **Open:** `gpu_prefill` is broken by M7.1's `pf_qsa_attn` signature change. M7.1 was told to fix it.
  - **Status vs targets (UD-IQ4_XS):**
    - plain decode about 103 tok/s (≥100, met);
    - spec decode median about 137 (≥180, not met; Strata about 117);
    - prefill 2,663 / 2,625 at 16K/32K (≥3,100, not met; Strata 1,550 / 1,574);
    - decode at 32K not yet measured (M7.1).
- **2026-12-13:** M7.1 done (`docs/reports/task_m7.1_report.md`).
  - **Context:** 128K works. KV and indexer are allocated for max_ctx up front: 142 expert slots per layer at 128K vs 189–201 short.
  - **Decode at depth, spec adaptive:**
    - radix-select top-k plus a barrier-free indexer score loop;
    - 32K: 95.1 → 106.0 tok/s; 113.3 with a 33K max_ctx (more slots). The target of 120 is **not met**.
    - 128K: 72.1 → 96.6.
  - **int8 KV:** +21 slots at 128K, 102.0 tok/s there. Needles pass 9/9 with both int8 and F16. KL parity is inconclusive: a 15-bit control gives the same KL, so the metric's noise floor is too high. Default off.
  - **Prefix cache:** 63.1 MiB per checkpoint, in the engine and the server. Outputs are identical with and without reuse; TTFT 1.4–4.7× lower; server turn-5 prefill 5,229 → 1,518 ms.
  - All 18 ctests pass.
  - **\[DECISION\]** M7.2 (medium):
    - KV, indexer and raw-index storage grow with the actual context and return slots to the expert cache, so short and medium contexts don't pay for 128K.
    - idxraw becomes a ring buffer (about 369 MB at 128K).
    - int8 KV is on automatically when the allocated context exceeds 64K, explicit and logged, justified by needle equivalence.
- **2026-12-13:** M7.2 done (`docs/reports/task_m7.2_report.md`).
  - **Growable KV:** KV, indexer, idxraw and pooled keys live in HIP VMM ranges backed by 2 MiB chunks. Memory comes from free VRAM first, then from the top slot rows of the expert cache, which are retired. `kv_ensure()` is the range check before every launch, and the cache arena is slot-major.
  - **Slots per layer in one ctx-131344 config:** 189 at 4K, 181–182 at 32K, 161–162 at 128K. M7.1 had 142 flat.
  - **int8 KV:** automatic above 64K and logged; `--kv-int8 {-1,0,1}` forces it.
  - **Exactness:** identical to M7.1 at L=4096 and L=20000, across growth steps. All 18 ctests pass. Prefix cache 5/5 identical. Needles: F16 9/9; int8 8/9, and the miss was found when re-run with a 512-token answer budget.
  - **Spec adaptive (F16 / int8):** 4K 110.9 / 109.4; 32K 108.3 / 106.8; 128K 96.3 / 101.7.
    - 32K is unchanged vs M7.1, so **120 is not met**.
    - M7.1's 113.3 was a single high-acceptance run (2.277 committed per round, vs 1.7–1.9 here).
    - Prefill tok/s in these logs varied up to 2× and is not quotable.
  - **idxraw ring not built:** about 5 slots of benefit against rollback and checkpoint complexity. Shelved.
  - **Open hazard:** freshly mapped VMM memory gave a GPU "Page not present" fault when several engines ran in one process. Worked around with a 30 ms `VmmRegion::settle()` after each batch of maps; the cause is not established. Candidate proper fix: grow ahead with headroom, so a pass never touches chunks mapped during that pass. Retired slots are never returned, even after a reset.
  - **Next:** headless full-target benchmark (display moved off the dGPU). Then the 32K decode gap: acceptance variance and per-pass attention cost at depth.
- **2026-12-13 16:37:** headless full-target run (`scripts/bench/headless_full.sh`, `bench/results/headless/run1/`, build_m72, UD-IQ4_XS).
  - **Headless confirmed:** all card1 connectors are disconnected and dGPU VRAM use is 175 MiB at idle. Headless does not measurably speed up decode: plain is −1.2% vs the m62 run that had a display attached.
  - **Decode, 12 prompts × 3 runs, median of the per-prompt medians:**
    - ctx 4096: plain 101.72, spec adaptive 136.08 (2.264 tokens per round);
    - ctx 131344: plain 101.80, spec adaptive 134.25.
    - Exact on every prompt. The m62 baseline was plain 103.01, spec 132.71.
  - **Prefill (3 runs, median):** 4K 2,771.7; 16K 2,658.9; 32K 2,617.7 tok/s.
  - **Depth, ctx 131344, 3 runs:**
    - 4K: plain 87.07 / 86.09, spec 109.22 / 110.36 (int8-auto / F16);
    - 32K: plain 84.01 / 83.12, spec 105.91 / 107.82.
  - **Finding:** most of the depth cost is already there at 4K: plain drops from ~101.7 on short prompts to ~87 at 4K, and only to ~84 at 32K. M7.1's profile shows the QSA attention phase flat at ~1.86 ms per token from 4K to 128K. `qsa_attn_head` runs one WG per (head, token), so 16 of 60 WGs at N=1, each walking up to 2,051 cells serially. That moves about 42 MB per token over 10 layers, roughly 0.07 ms at bandwidth, so the phase is latency-bound by ~25×. The same pattern is in `decode_mtp.hip`.
  - **\[DECISION\]** M7.3: split-K (flash-decoding) QSA attention in the window and MTP kernels. The 8 heads of a GQA group share K/V loads, cells are split across all WGs, and a merge step follows. Target: attention phase ≤0.3 ms per token at depth; 32K spec ≥120. Not bit-exact by construction (summation order), so it must pass the parity gate (KL) and the needles.
  - **\[DECISION\]** M7.4 in parallel: replace the 30 ms VMM settle with grow-ahead headroom (chunks are mapped at least one pass before use), give retired slots back after a reset, and check the Prefiller's memset on VMM memory.
- **2026-12-14:** Test duration became the main bottleneck.
  - **Measured:** full ctest takes 21 min, and gpu_spec (609 s) plus gpu_spec_sampling (372 s) are 78% of it. Final batches take 40–60 min, with 128K prefills of 60–100 s each. A single GPU lock means parallel agents queue: M7.4 waited about 2 h behind M7.3.
  - **\[DECISION\]** Tiered testing rule added to AGENTS.md: narrow tests while iterating, full suite once at the end, lock holds of at most ~15 min. At most one GPU-heavy agent at a time; a second agent does CPU-only work.
  - **\[DECISION\]** M7.5 (after M7.3/M7.4): test and benchmark acceleration.
    - Find out why the spec tests are slow (engine open per subtest?) and share engines across subtests.
    - ctest labels `quick` (≤3 min) and `full`.
    - A quick-bench script (3 prompts, plain and spec adaptive, plus 32K depth, ≤5 min).
    - Save and restore prefilled depth state to skip the 13–100 s prefills in decode-at-depth benchmarks.
- **2026-12-14:** M7.4 done (`docs/reports/task_m7.4_report.md`).
  - **Settle removed:** the 30 ms settle is gone. KV grows ahead with `kv_grow_margin` (2048 positions), and new chunks are zeroed by a later call. The prefill zeroes per chunk through a hook.
  - **Slots return on reset:** `Engine::reset()` shrinks KV and unretires slot rows (192 → 177 → 191 in the test), bit-identical to a fresh engine.
  - **Checks:** M7.1 exactness holds, 18/18 ctest, spec_ ×5 and the multi-engine test ×5 clean. Server replay is identical with and without reuse.
  - **Fault not reproduced** even with settle at 0 on the M7.2 code, so its cause is still unknown. The M7.2 fault runs had the display on the dGPU.
  - **Concurrency hazard:** one "grid barrier timed out" happened while another agent's binary used the GPU. Persistent cooperative kernels must never share the GPU, which is one more reason for one GPU agent at a time.
  - **Not tested:** a first prefill chunk beyond 8192 positions (map and zero in the same call), and KV shrink without a reset.
  - The combined tree (M7.3 + M7.4) compiles but has not been run yet.
- **2026-12-14:** M7.4b (fix for the reset/unretire crash) is **not fixed** and the cause is not established (report §8).
  - It reproduces in `cache_vmm_regrow_cycles`, gated behind `MAAVO_VMM_REGROW=1`.
  - A pattern probe found 8 MiB chunks that were not usable right after `hipMemMap`, 24–36 MiB of a 737 MiB map. A readiness retry in `VmmRegion::map_to` catches 3–6 late chunks per cycle, but the bad token still occurs.
  - **Conclusion:** M7.2's page fault and this corruption are probably the same thing. Runtime churn of physical memory between VA ranges (unmap and release arena chunks, create and map KV chunks, and the reverse on reset) is unreliable on this driver: lazy page-table/TLB updates, and writes from shader copies lost on chunks that aren't ready yet.
  - **\[DECISION\]** M7.4c: static aliasing, with no runtime map/unmap.
    - At open, every physical chunk is created and mapped once.
    - The KV VA range for all of max_ctx is mapped too: the first part to dedicated chunks, the rest to the same physical handles as the arena's top slot rows, aliased in the order KV grows.
    - Retire and unretire become purely logical: drain, demote table entries, range-check records, zero by shader before the hand-over. The driver is never called at runtime.
    - The readiness probe and the late-map paths go away.
- **2026-12-14:** M7.3 done, partly accepted (`docs/reports/task_m7.3_report.md`).
  - **Design:** split-K QSA attention. A unit is (token, KV group, chunk), with S ≤ 30 chunks and an online-softmax merge after an in-phase barrier. A hybrid gate keeps the per-head path below 256 cells. The plan depends only on position (no barrier mismatch), and `nsel` uses a coherent scalar load.
  - **Attention per token:** 1844 → 420 µs F16, 1800 → 376 µs int8, flat across depth. The 0.3 ms target is not met.
  - **Decode at depth:** int8 32K spec 106.7 → 114.09. F16 4K plain 86.5 → 94.9.
  - **Correctness:** parity within the noise floor, speculative decoding exact, needles fine on rerun.
  - **Open:**
    - short-prompt spec −2.5% (decode_window_n4 spills 160 vs 87; two untried ideas in report item 5);
    - F16 32K not measured because of the engine bug;
    - debug switches M73_DBGREC / M73_DIAG / MAAVO_M73_DBG compiled out (keep for now).
  - **Still short of 120 at 32K:** after this the remaining gap is per-pass cost outside attention, plus acceptance.
- **2026-12-14:** M7.4c done and accepted (`docs/reports/task_m7.4c_report.md`).
  - **Static aliasing:** every physical chunk is created and mapped once at open. The KV VA range for all of max_ctx aliases the arena's top slot rows, which now use 2 MiB chunks. Retire, unretire, grow and reset are logical only, with zero runtime driver calls.
  - **Checks:**
    - regrow test 10/10 (now in ctest);
    - spec_ 5/5;
    - M7.3 crash repro: 14 runs, 0 crashes;
    - exact at L=4096 and L=20000;
    - full ctest 18/18 on the combined M7.3 v16 + M7.4c tree;
    - cache audit: 20,424 audits, 0 mismatches.
  - **Slots** are unchanged from M7.2. Decode is within noise of headless run1, apart from M7.3's known short-prompt spec loss.
  - **New hazard:** KV beyond `kv_pos` is mapped, aliasing live expert slots, so a stray KV access corrupts silently instead of faulting. A cheap debug guard is still to do.
  - **Not tested:** the capacity-limited path, needles, server, forced int8 at small ctx.
  - **Next:** commit the backlog per area, run the combined headless benchmark (run2), then M7.5 (test speed).
- **2026-12-14:** headless run2 on the combined tree (build_m74c = M7.3 v16 + M7.4c; `bench/results/headless/run2/`).
  - **Short decode, 12 prompts, all exact:**
    - ctx 4096: plain 101.16, spec 132.45 (run1: 101.72 / 136.08);
    - ctx 131344: plain 101.13, spec 128.98.
  - **Prefill 4K / 32K:** 2,769.8 / 2,621.9. The 16K median of 2,291.6 is skewed by one 13.4 s run; min 2,622.3. Swap peaked at 11.7 GB during the run because of other load on the host, so treat prefill here as noisy.
  - **Depth, ctx 131344 (int8-auto / F16):**
    - 4K: plain 98.49 / 95.90, spec 118.16 / 117.78;
    - 32K: plain 94.68 / 94.61, spec 113.90 / 117.15 (run1: 84.0 / 83.1 and 105.9 / 107.8).
  - **Result:** depth decode improved about 10 tok/s plain at 32K. The 120 spec target at 32K is still not met (best: F16 117.15). Short spec is −2.7%, M7.3 open item 5.
- **2026-12-14:** M7.5 done and accepted (`docs/reports/task_m7.5_report.md`, commit c5a5ebc).
  - **Engine open:** 90–108 s → 16–31 s. `hipHostMalloc` of the pinned store was the cost; fixed by pinning first and dropping competing page-cache pages.
  - **Tests:** pooled test engines. Full ctest 817 s (was 21–29 min); `ctest -L quick` 112.7 s.
  - **Quick bench:** `scripts/bench/quick.sh` takes about 2 min. Its 32K spec number is noisy (102.3 vs 115.7 in two runs).
  - **State files:** `--save-state/--load-state` are exact.
  - **Coverage reduced:** specsmp n 1000 → 500, MTP vocab 8192 in that test. Follow-up: the full tier should test the production vocab 32768.
  - **Open:** sharing the pinned store between live engines hung in amdgpu_amdkfd_gpuvm_map_memory_to_gpu, so it is off (opt-in `MAAVO_STORE_SHARE`). Not pursued.
  - **Iteration workflow from now on:** `ctest -L quick` plus `quick.sh` while iterating; full ctest plus `headless_full.sh` once per accepted milestone.
  - **\[DECISION\]** M7.6: verify-kernel register pressure. Static VGPR spills are n1 55, n2 249, n3 236, n4 159 (75–87 before split-K).
    - (a) Host-selected N≥2 variants without split-K code when every token in the window is below M73_THR, which recovers the −2.7% short spec.
    - (b) Attribute and cut the 218–249 spills of n2/n3, present since before M7.3: live state across the layer loop, per-phase register peaks.
    - Measured with quick.sh, exact.
- **2026-12-14:** M7.6 accepted, part (a) only (commit f54e94a).
  - **Headless run3** (build_m76, `bench/results/headless/run3/`, swap peak 4.5 GB):
    - ctx 4096: plain 102.22, spec 134.19 (2.302 tokens/round), all 12 exact;
    - ctx 131344: plain 102.41, spec 131.60;
    - prefill 4K / 16K / 32K: 2,768.0 / 2,661.7 / 2,617.8;
    - depth 32K, int8 / F16: plain 94.34 / 94.04, spec 111.84 / 116.92.
  - **Short spec is +1.3% vs run2** but still below run1's 136.08. Adaptive spec has ±2–3% run-to-run acceptance variance, so this is within noise.
  - **Part (b):** cutting the n2/n3 spills (index arithmetic hoisted out of the layer loop) made it slower, 6–9% at N=3, cause unknown (I-cache?). Shelved.
  - **\[DECISION\]** Next: M6.3 prefill to ≥3,100 tok/s at 16K and 32K. M6.2's breakdown at 16K (6,152 ms, needs 5,285):
    - MoE gate/up + down 1,419 ms at about 23 TFLOP/s, against 42 for the dense GEMMs;
    - QSA attention 786 ms, bandwidth-bound on logical K/V traffic with no reuse across the queries of a chunk;
    - GDN scan 773 ms;
    - hc phases 1,004 ms, including the `pf_hc_norm` regression of about 40 ms;
    - GDN input GEMM 652 ms.

    Levers: MoE grouped-GEMM efficiency, K/V block reuse in QSA prefill attention (tile by selected block, flash-style), revert or retune pf_hc_norm. Gate: the KL parity gate on the batched path.
- **2026-12-14/15:** M6.3 accepted (`docs/reports/task_m6.3_report.md`, commit 45f0437). The default prefill chunk is now 4096 (commit 773553d); its 904 MiB scratch is lent from the expert cache only during prefill(), so decode keeps every slot.
  - **Changes:** MoE grouped GEMM with 128-row tiles, SwiGLU in the epilogue and F16 down output in MALL-sized column passes; GDN scan bank-conflict fix; paired-token QSA prefill attention over the union of selected blocks; combine fused with the next RMS norm.
  - **Prefix cache:** the paired attention makes a run that starts at an odd position round differently. Odd-ending runs evaluate their last token alone and checkpoint one token earlier, and "continue" resumes only from an even position (otherwise the nearest checkpoint is replayed). Open: a cheaper odd-continue path (single-token lead-in) if chat TTFT shows the replay cost.
  - **Headless run4** (build_m63, chunk 4096, `bench/results/headless/run4/`), against run3:
    - ctx 4096, medians over 12 prompts: plain 102.48 (102.22), spec adaptive 135.05 (134.19); no errors;
    - ctx 131344: plain 102.45 (102.41), spec 130.21 (131.60);
    - prefill 4K / 16K / 32K: 3,312.2 / 3,189.8 / 3,136.6 (2,768.0 / 2,661.7 / 2,617.8). **Target ≥3,100 at 16K and 32K: met.**
    - depth 32K, auto / F16: plain 93.33 / 94.21 (94.34 / 94.04), spec 110.82 / 113.11 (111.84 / 116.92). The spec differences follow committed tokens per round (1.747 vs 1.962, 2.179 vs 2.297): the paired prefill changes the last bits of the context, so the depth prompt's continuation and its acceptance change. Not a kernel regression.
  - **Status vs targets:** plain ≥100 met; prefill ≥3,100 met; spec short 135 vs ≥180 not met; spec at 32K 113 vs ≥120 not met; attention 0.42 ms vs 0.3 not met (M7.3: attention per layer is about 31 µs even at 128 cells, so it is fixed cost, not cell count).
  - **\[DECISION\]** Next: M7.7, the depth cost of a spec round. At the depth prompt a round costs 18.33 ms at 4K and 19.27 ms at 32K (F16, run4: 2.143 and 2.179 committed per round). Attribute the difference across the indexer score and top-k, attention, expert-cache misses (0.031 vs 1.216 per token-evaluation, 189 vs 182 slots) and anything else, then cut the largest items. Measured in ms per pass at fixed k, not in tok/s, because acceptance varies between builds. Short-prompt spec (135 vs 180) stays open; verify flattening is still shelved for lack of a new idea.
- **2026-12-15:** M7.7 done, target not met (`docs/reports/task_m7.7_report.md`, commit 4373edd).
  - **Attribution, F16, 4K → 32K:** +0.23 to +0.32 ms per pass. Top-k +190 to +210 µs; indexer scores +57 µs (N=1) to +179 µs (N=4); attention 0 to +16 µs; about 3.1 distinct expert misses per pass at 32K vs 0.03 at 4K (about 0.2 ms). Losing slots (178 vs 188) costs nothing measurable.
  - **Kernel changes:** a compact top-k (`M77_TOPK`) and a one-sweep score loop (`M77_SCORE`) cut their phases (top-k about 290 → 180 µs per pass) but the saving reappears in the MoE phases; pass time N=1 worse, N=4 0.6 ms better. Both default off and are not yet checked for bit-identity. The engine now refuses max_ctx above 135168 (the bitmap capacity; supported maximum 131344).
  - **Final build:** depth 4K / 32K plain 97.95 / 94.21, spec 117.73 / 113.31. The depth prompt reaches only about 118 even at 4K, so the 32K spec target is the same problem as short spec: the verify pass costs too much.
  - **\[DECISION\]** Next: M7.8, per-phase fixed costs off the critical path. M3.7 measured per-phase fixed costs inside the MoE phase of about 1.4 µs union/dispatch, 1.6 µs IQ table init and 0.5 µs `stage_x`, plus barrier skew and the DRAM ramp, across about 577 phases per pass; the N=1 pass is 9.75 ms against a 4.4 ms bytes roofline. Census them on the current IQ4_XS kernel, then hoist what can be hoisted (tables once per kernel, union once per layer, precomputed dispatch). Bit-exact; keep only changes worth ≥0.3 ms per pass at N=1 or N=3.
- **2026-12-15:** M7.8 accepted (`docs/reports/task_m7.8_report.md`, commit 82a372f). Bit-exact (logit hashes, KL 0.012322 / 97.5769 %).
  - **Changes:** the A0 prep-streams quantization is split over several workgroups per (token, stream) (`M78_A0SPLIT`); the GQ and DN phases reuse the expert union that GU keeps in LDS (`M78_UNION=3`).
  - **Per pass, interleaved A/B (`--prof` builds), 4K:** N=1 10.282 → 9.896, N=2 13.934 → 13.411, N=3 17.248 → 16.701, N=4 19.721 → 18.782 ms; 32K similar (−0.40 to −0.90 ms).
  - **Census:** barrier release 0.49 µs per phase (about 286 µs per pass); A0 prep streams 7–8 µs per phase before the split; stage_x 1.3–1.55 µs; union build GU 3.3 / GQ 1.8 / DN 1.4 µs; no LDS table init on this model.
  - **Open:** hc up runs 64 tiles on 60 WGs (about 2 µs per phase); stage_x and the descriptor plan are still on the critical path; the GU union build is not hoisted.
  - **\[DECISION\]** Headless run5 on build_m78. Next: M7.9, the M7.8 open items, same rules: bit-exact, keep only changes worth ≥0.2 ms per pass at N=1 or N=3 in an interleaved A/B.
- **2026-12-15:** M7.9 done, nothing kept (`docs/reports/task_m7.9_report.md`, commit a51694f). Union built by the router phase, gate/up prologue fusion, a two-matrix shared gate/up job, pointer snapshots, an hc-up tile touch and pipelined dense loops were all below the 0.2 ms bar or slower (A/B noise about ±0.1 ms). hc up cannot go to 60 tiles bit-exactly (one tile = one 32-channel quant block). Producer/consumer counters do not help: every consumer of the candidate pairs needs all producers. Open: the GDN step is the largest per-phase imbalance (13–20 µs per phase); one pass of a discarded variant stalled about 1.4 s in gate/up, cause unknown.
- **2026-12-15:** headless run5 on build_m78 (M7.8 kernel).
  - A first attempt aborted once with "grid barrier timed out" (ctx 4096, code_2) and gave bad depth numbers. It is kept as `bench/results/headless/run5_bad/`. The M7.9 scripts were queued under the GPU lock, so the cause is **unknown**. A 4-pass decode stress run on build_m78 follows.
  - **Clean rerun** (`bench/results/headless/run5/`), against run4:
    - ctx 4096, medians over 12 prompts: plain **106.81** (102.48), spec adaptive **137.24** (135.05);
    - ctx 131344: plain 106.94 (102.45), spec 135.17 (130.21);
    - prefill 4K / 16K / 32K: 3,321.9 / 3,192.4 / 3,138.0;
    - depth 32K, auto / F16: plain 96.91 / 97.55 (93.33 / 94.21), spec 119.45 / 115.67 at 2.257 / 2.090 committed per round;
    - depth 4K, auto / F16: spec 115.88 / 120.37.
  - **Stress:** 4 passes of the 12-prompt decode set on build_m78 (`bench/results/m4.1/stress78_*`), all exit 0, no barrier timeout. The run5_bad abort did not reproduce; it stays an open item (watch for "grid barrier timed out" in every later run).
  - **Status vs targets:** plain ≥100 met (106.8); prefill ≥3,100 met; spec short 137 vs ≥180 not met; spec at 32K 115.7–119.5 vs ≥120 not met (acceptance-dependent).
  - **\[DECISION\]** Next: M7.10, the GDN step imbalance (13–20 µs per phase, the largest in the M7.8 census; about 30 GDN layers per pass). Same rules as M7.9: bit-exact, ≥0.2 ms per pass at N=1 or N=3 in an interleaved A/B.
- **2026-12-15:** M7.10 done, nothing kept (`docs/reports/task_m7.10_report.md`, commit 4b0850b).
  - **GDN step:** WGs 0..31 run one head each (16.5–17 µs at N=1, 26.9 µs at N=3) while WGs 32..59 idle. It is a latency chain: about 5–7 µs load and block sums, 11 µs update and 4.7 µs quantisation at N=3. Hoisted loads, the register-resident path at N=1 and pipelined chains were not faster. Delaying the step by 5 µs costs +0.23 ms per pass at N=1 and +0.37 to +0.48 ms at N=3, so it is on the critical path, but no cheaper form was found.
  - **Grid barrier timeout:** it aborted once more, at 09:47. Right before it, the kernel logged a page allocation failure in the engine process during zram swap reclaim, with 17.5 GB shmem in use. Together with run5_bad, the 44 ms pass and M7.9's 1.4 s stall, the suspected cause is host memory pressure: the driver suspends the process queues while it evicts or swaps buffers, and the barrier timer keeps running. Not proven.
  - **Fix (commit dbb9ed7):** all grid barrier timeouts raised from 3 s to 30 s (window, MTP, persistent and sampler kernels). A pause now costs time instead of aborting; a hung grid is still caught.
  - **Rule:** no builds or other memory-heavy work on this machine while a timing run holds the GPU lock.
  - **\[DECISION\]** Per-phase micro-tuning has hit diminishing returns (M7.9 and M7.10 kept nothing). Next: M7.11, host-memory robustness:
    - break down the engine's host RAM (22.7 GB peak in headless runs, 17.5 GB of it the pinned store);
    - cut what is not needed after open;
    - add a free-memory check to gpu_run.sh and the bench scripts;
    - add the KV-overrun debug guard left open by M7.4c.
- **2026-12-15:** M7.11 accepted (`docs/reports/task_m7.11_report.md`, commit 7935f05).
  - **Host RAM:** dense weights now upload through a 32 MiB pinned staging buffer. A hipMemcpy from the mapped file had pinned 2 GB of file pages for good. Mapped pages are also released as they are copied. File-backed RSS: open peak 6.3 → 2.2 GB, after open 4.5 GB → 240 MiB. Open is 6–8 s faster. The pinned expert store (17,072 MiB) is unchanged.
  - **Speed:** decode is unchanged within noise. KL is exact; ctest full 18/18.
  - **Memory checks:** `scripts/memcheck.sh` runs from gpu_run.sh, quick.sh and headless_full.sh, and the engine also warns at open. Both warn when MemAvailable is below the pinned store + 5 GiB, and never refuse. The report used 6 GiB; the threshold was lowered so the idle machine (22.7–23.1 GiB available) does not warn every run. The engine's existing refusal below pinned + 4 GiB is unchanged.
  - **KV overrun guard (closes the M7.4c open item):** host asserts on every KV growth and launch path. A device check in `MAAVO_KV_GUARD=1` builds; the default code objects are byte-identical to before. Test `cache_vmm_kvguard`. The device check does not cover `decode_persistent.hip`, `ops.hip` or the prefill score kernels.
  - **\[DECISION\]** Next: M7.12, idle-workgroup prefetch. In the GDN step, 28 of 60 WGs idle for 17–27 µs per phase, about 30 times per pass; other phases with idle WGs are listed in the M7.8 census. Those idle WGs warm L2/MALL with the weights of the next phase(s) (ssm_out, the next qkvz). M3.7's prefetch failed because the issuing WGs were on the critical path; idle WGs are not. Bit-exact; keep only ≥0.2 ms per pass at N=1 or N=3.
- **2026-12-15:** M7.12 done, nothing kept (`docs/reports/task_m7.12_report.md`, commit c1227c5).
  - **Ceiling:** if every phase after an idle-WG phase started fully hot, a pass would save 1.88 ms at N=1 and 1.72 ms at N=3. This is an upper bound; it includes L0/L1.
  - **Result:** prefetch by idle WGs does speed up the receiving phase (ssm_out 22.7 → 13.8–18 µs). But the busy WGs share a WGP with a prefetching WG and slow down by 1.4–3 µs, so every variant was equal to or slower than HEAD over the whole pass.
  - **Noise:** one quick.sh pair showed a 5% plain gap at 32K between identical kernels. Depth quick numbers are noisy.
- **\[DECISION 2026-12-15\]** Decode per-phase micro-tuning is closed. M7.9, M7.10 and M7.12 kept nothing; M7.8 was the last gain.
  - The remaining decode levers are structural: splitting the monolith (register and LDS budget per phase class), a different WG/WGP mapping, or a new verify design.
  - First: M7.13, restore the production-vocab (32768) and n=1000 coverage of the sampled-speculation test in the `full` ctest tier (cut in M7.5), Haiku.
- **2026-12-15:** M7.13 accepted (`docs/reports/task_m7.13_report.md`). The full ctest tier runs `specsmp` at production settings again: n=1000, vocab 32768 (360.9 s; worst z +2.15 / +1.80, negative control +17.58). Quick keeps 500 / 8192. The full chunk `gpu_(spec|cache|spec_sampling)` now takes 820.82 s.
- **2026-12-15:** [Performance audit](PERF_AUDIT_2026-12-15.md) priorities
  1. production instrumentation (engram faults, unexplained request time);
  2. a GPU window for thread trace, a trace of the gaps between kernels, and the D15 clocks;
  3. the bit-exact B fusions;
  4. structural decode/verify redesign (n2/n3 spill 243–256 VGPRs).
- **2026-12-15:** Performance and correctness criteria
  - Optimize everything toward the ceiling. A bigger context is better, but not at the cost of speed.
  - Concurrency (M10) must serve 2–4 concurrent agents with little loss of context or speed. If the standard mechanisms cannot do that, invent one that can.
  - **Kernel acceptance.** A change may alter rounding if all of these conditions hold.
    - it is deterministic (identical output run to run);
    - it passes the KL gate;
    - speculation stays exact against plain decode of the same build;
    - the needles still pass;
    - a paired, interleaved A/B shows a gain whose 95% confidence interval excludes zero.

    The fixed 0.2–0.3 ms bar is dropped, so small gains count when the statistics show them.
  - **\[DECISION\] Draft weights** (MTP block, draft head) may use custom quantization, judged on acceptance and net tok/s only (HANDOFF open decision 2). Verification uses the unchanged target model, so the output is unaffected.
- **2026-12-16 02:00: M10.0 accepted** (`docs/design/m10_concurrency.md`, design only). Its throughput figures are model estimates built from measured inputs and still need measuring.
  - **\[DECISION\] Sessions come first.** Today two agents taking turns re-prefill 30–58K tokens at every switch, 9.6–18.5 s each at benchmark speed. M10.2 adds a session table, exact park and unpark of each session to pinned host RAM (about 38 ms for 58K), and request routing by prefix. No kernel change is needed, and it is the largest practical win. It starts after M9.3 lands, because both touch `src/server` and the engine host code.
  - **\[DECISION\] Batched decode as one shared pass.** Tokens from up to 4 sessions run in one window pass (M10.3). Each session's output stays bit-identical to running it alone, and the C=1 code objects stay ISA-identical.
    - Model estimates at 32K: C=2 with one draft token each, 79.5–85.6 tok/s per agent and 159–171 aggregate; C=4 without drafting, 43.9–48.2 per agent and 176–193 aggregate.
    - N ≤ 8 token groups (M10.5) are built only if M10.1 measures them below break-even.
  - **Prefill never shares a pass with decode.** It runs in chunks between decode passes under a bounded wait, shortest job first, with 1024-token chunks while anyone decodes (M10.4).
  - **Memory:**
    - the primary session keeps today's contiguous KV;
    - other sessions use paged KV taken from expert-slot rows;
    - parked sessions move to a fixed 4 GiB pinned budget, then NVMe;
    - a sparse-attention KV block cache (M10.7) is gated on M10.1's measurement of block-selection churn.
  - **Order:** M10.1 (measurements and multi-agent replay) → M10.2 → M10.3 → M10.4 → M10.5–M10.8.
- **2026-12-16 06:55: M7.15 accepted** (`docs/reports/task_m7.15_report.md`, CPU study).
  - **Safety:** lossless head screening is provably safe. Over 7,536 positions and 11 sketch designs, no bound failed and no true top-1 or top-20 row was screened out.
  - **Gain:** small. Only the 4-bit split-plane sketch prunes usefully.
    - Greedy: about 220 µs per pass at N=1, 2.2% of the pass.
    - Top-20 sampling (production): about 111 µs at N=1 and 67 µs at N=3, assuming head time scales with bytes read.
  - **Router:** a bf16 screen of the F32 routers leaves about 10.9 of 256 candidates for an exact top-8. That is about 38 MB less per token, an estimated 66 µs.
  - **\[DECISION\]** Both are low priority, queued after audit items A, B and E. They are built only as part of a head/router redesign, if it comes cheaply there.
- **2026-12-16 09:10: M7.14 accepted.** Profile: `docs/reports/task_m7.14a_profile.md`. Design: `docs/design/m7.14_decode_redesign.md`. Prototype diff, flags default off: `docs/reports/task_m7.14_proto.patch`. Tools: `scripts/bench/ab.py`, the standard paired A/B; `scripts/bench/m714_*`.
  - **Findings:**
    - **Instruction issue is not the bottleneck:** issue stalls are 0.4–7.6% in every phase.
    - **The monolith costs each phase class its register allocation and schedule.** The same phase compiled solo is faster: MoE down −17.70 µs per layer at N=3, qkvz −7.90 / −5.95 µs at N=1 / N=3. Spill traffic is not the cause (scratch is ≤ 0.1% of cycles).
    - **The dense GEMV loop does not overlap latency with compute at N≥2.** At N=3, qkvz moves the same bytes 1.53× slower than at N=1. A pipelined loop in a solo kernel fixes most of it (ssm_out at N=3: 46.32 → 26.88 µs).
    - **The GDN conv epilogue** is a store→load chain through global memory. Keeping it in registers is bit-identical and gives −0.29 ms at N=3 (that batch was invalid by load).
    - **Barrier time:** phases with fewer work units than WGs sit 53–63% of their cycles in the grid barrier (GDN step: 32 heads on 60 WGs; hc down: 33 WGs; router: 32).
    - **GDN snapshots:** the GDN step writes a full 2 MB state snapshot per window token, 120 MB per N=3 pass.
    - **Host gaps:** the GPU idles only 2.1–2.8% of a spec round between kernels. The exception is the first decode after a new prompt: 1.3–1.4 ms idle per token, in host code.
    - **A/B noise floor** (A vs A): about ±0.03–0.06 ms.
  - **\[DECISION\] Order:**
    - **M7.16** (exact): the conv epilogue in registers, the router + top-8 merge, and the GQ fold into the gate/up epilogue.
    - **M7.17:** per-class kernels for the speculative windows (N≥2). These are the pipelined dense loop at 90 WGs and solo MoE kernels; plain N=1 keeps the monolith. First comes the cheap check of the design's D6 section: are the per-class register budgets reachable inside the monolith with non-inlined device functions? Estimated −1.3 to −2.0 ms at N=3.
    - **Then:** the GDN row split (KL gate), GDN records instead of snapshots, the prep / hc-down epilogue fusion (KL gate), device-side round chaining, and the host idle after a new prompt.
  - **Ceiling:** summed, the upper bound is about −1.2 ms at N=1 and −3.5 to −4.4 ms at N=3 (16.69 → about 12.3–13.2 ms). The items overlap, so each step is accepted only on its own real-pass A/B.
- **2026-12-16 09:20: M9.3 accepted** (`docs/reports/task_m9.3_report.md`). Full ctest 19/19.
  - **Per-request time accounting.** A `[req N] timing` line now accounts for the whole request, with page faults per phase. The 2–5 s outside time seen in production did not reproduce in about 15 replayed sessions; the new line will show its source if it happens again.
  - **Engram prefetch.** Engine open evicts the model page cache, so every server start began with a cold engram table, and decode fetched rows one fault at a time. `MADV_WILLNEED` row prefetch is now the default. Cold session: gather 3.3 s → 0.48 s, major faults 578K → 15K, decode +8.4% (session 1) and +3.1% (session 2).
  - **`MADV_RANDOM` is worse under MGLRU** (random-advised pages are reclaimed first), so the advice stays normal. The pread path and the prestage helper also lost. (The prestage result came from a cold table at a load near 4. Repeated on 2026-12-23 under the load rule: below 0.05 ms per round, still rejected.)
  - **Short turns are about 2× faster.** Chunks under 128 tokens used to read every non-resident expert over PCIe. The new `prefill_stage_min` defaults to 48: a 98-token turn went 769 → 296 ms, 56-token turns about 570 → 290 ms. Staged output is identical to the unstaged path (new test).
  - **`--hip-sched` option added;** its A/B is inconclusive under load, so the default is unset.
  - **Agent-replay benchmark** added: `scripts/bench/agent_replay*`, 16 turns growing from 23.7K to 86.1K tokens.
  - **Windows:** stubs in `windows_platform.cpp` (forced by `platform.h`) report "unavailable". They were not compiled here; Windows validation is pending.
  - **Open:**
    - the quiet-machine reruns listed in report section 9 (HIP schedule flag, staging threshold below 55 tokens);
    - the odd-position lone-last chunk, about 66–70 ms per odd turn;
    - engine open evicting the engram shard's page cache (keeping it warm across server restarts would remove most cold faults).
- **2026-12-16 10:15: M6.4 accepted** (`docs/reports/task_m6.4_report.md`). Prefill is 8–9% faster.
  - **Paired ABBA A/B, CIs exclude zero:**

    | Case | Before | After |
    | --- | --- | --- |
    | 4K | 3,348.7 | 3,670.2 tok/s |
    | 16K | 3,189.9 | 3,485.3 |
    | 32K | 3,145.8 | 3,432.1 |
    | Incremental 8K on a 49K prefix (the agent case) | 2,974.2 | 3,234.4 |

  - **Changes:**
    - fused hc up-projection + mix (−193 ms at 16K; the only non-bit-identical change);
    - pipelined GDN scan (−138 ms);
    - deferred dequant in the MoE GEMMs (−53 ms);
    - vectorised F32 sgemm (−32 ms);
    - empty-column skip in split-K down (−11.5 ms).

    `MAAVO_PF_M64=0` restores M6.3.
  - **Correctness:** KL 0.011790 / 97.5818% (M6.3: 0.012322 / 97.5769%). Needles 6/6 at 32K and 64K. Prefix replay identical. Full ctest 18/18. The validation run used the merged tree with M9.3 through `ctest -L quick` (7/7), gpu_prefill and gpu_backend: all pass.
  - **Ceiling:** at 16K the phases sum to 4,651 ms against a hardware floor of 1,619 ms, so prefill runs at about 35% of what the GPU allows. Remaining gaps: QSA attention tiling, chunked GDN in place of the per-token scan, hc down, and GEMM main-loop latency. **\[DECISION\]** M6.5 continues prefill on these gaps after the next usage reset.
- **2026-12-16 10:30: M7.16 done, nothing kept** (`docs/reports/task_m7.16_report.md`, `task_m7.16_attempt.patch`). All three steps are bit-exact (identical hashes, spec exact), but every batch ran at load above 3 (3.72–7.77), so none is valid under the rule. The signs held in every round. Paired ms per pass at 4K:
  - **D1, conv epilogue in registers:** +0.089 at N=1 (CI entirely slow), −0.107 / −0.301 / −0.226 at N=2/3/4.
  - **D4a, router + top-8 merge:** +0.329 at N=2, +0.813 at N=3. Every WG running the top-8 serially per token costs more than the barrier it removes; this is an estimate, not measured.
  - **D4b, GQ folded into gate/up:** slower at every N (+0.34 to +2.04).
  - **\[DECISION\]**
    - D1 is enabled only in the N≥2 kernel variants (the spec windows), which leaves N=1 unchanged. It goes into M7.17, whose per-class kernels are N≥2-only anyway, with a valid-load A/B.
    - D4a and D4b are rejected in this form.
- **2026-12-16 11:55: quiet-machine batch** (load 2.4–3.6; build_release = b9ea4ef).
  - **D15, clocks and power profile.** `quick.sh`, 2 interleaved rounds per setting (`bench/results/quick/d15_*_10*`):

    | Setting | Plain short | Spec short | Prefill 16K / 32K | Depth 32K, plain / spec |
    | --- | --- | --- | --- | --- |
    | auto + BOOTUP_DEFAULT (stock) | 106.41 / 106.06 | 140.19 / 141.77 | 3,332 / 3,282 | 95.1 / 121.8 and 94.7 / 123.3 |
    | perf level high | 98.05 / 98.52 | 131.2 / 130.3 | 3,092–3,160 / 3,075 | 88.4 / 109.1 and 82.4 / 110.7 |
    | manual + COMPUTE profile | 98.50 / 98.44 | 130.8 / 129.8 | 3,162 / 3,074–3,080 | 89.0 / 110.0 and 83.8 / 109.0 |

    **\[DECISION\]** Stock settings are fastest, by about 8% in decode, so D15 is closed with no root setting. The A/B script restored auto and BOOTUP_DEFAULT.
  - **HIP device schedule flag** (M9.3 rerun, `bench/results/m9.3/sched2`, 3 reps × 4 settings, greedy and sampled). Decode time for 6 prompts:

    | Setting | ms per rep |
    | --- | --- |
    | default | 12,118–12,243 |
    | spin | 12,216–12,282 |
    | yield | 12,201–12,299 |
    | blocking | 11,982–12,267 |

    No setting differs beyond the spread. **\[DECISION\]** The default stays unset.
- **2026-12-16 13:30: M10.2 accepted** (`docs/reports/task_m10.2_report.md`). maavo-server now keeps up to N sessions. The live session runs in the engine; the others are parked byte-exactly in a pinned host pool and unparked on their next request. Routing goes by the session whose whole previous prompt the request repeats, or by an `X-Maavo-Session` header. A new agent that shares the system prompt starts from the matching checkpoint.
  - **Exactness:** state after park → other work → unpark is byte-identical. Two interleaved agents give the same tokens as each running alone (new test `backend_session_park_exact`). Under HEAD, an agent's output depended on the interleaving, because re-prefill rounds differently from decode; with sessions it no longer does.
  - **Two-agent replay** (10 turns each, prompts 23.7K → 62K): switch TTFT 8.33 → 1.90 s sampled and 8.17 → 1.52 s greedy. New tokens per switch fall from about 24K to about 4K. Unpark of 58,761 tokens takes 37.7 ms (897 MiB at 27.5 GB/s).
  - **C=1 paired A/B:** decode −0.23 tok/s, CI [−3.66, +3.21], no regression shown; it ran partly at load above 3. Full ctest 18/18.
  - **\[DECISION\] Production enables sessions:** `scripts/serve.sh` adds `--sessions 4`. The engine default stays off. The park pool keeps its default of growing on demand in 256 MiB blocks up to a 4096 MiB budget. Growth costs 0.3–1.4 s at the switch that needs it and nothing while one agent works alone. Allocating the pool at startup costs 7.7 s and leaves only 5.8–6.7 GB of MemAvailable.
  - **Open, for M10.4:**
    - LRU evicts exactly the agent that runs next under round-robin. With a 1 GiB pool and 3 agents there were 9 evictions and one failed park.
    - An evicted session restarts from a full prefill, because its checkpoints need its own KV. This is logged.
    - Incremental park is not built.
- **2026-12-16 13:35: M6.5 accepted** (`docs/reports/task_m6.5_report.md`). Prefill is about 5% faster on top of M6.4.
  - **Paired A/B against M6.4:**

    | Case | Before | After | CI |
    | --- | --- | --- | --- |
    | 16K | 3,465.7 tok/s | 3,658.6 tok/s | −5.2% |
    | 8K on a 49K prefix | 3,214.0 | 3,394.3 | −5.3% |
    | 4K | 3,625.7 | 3,800.0 | −4.6% |
    | 32K | 3,408.5 | 3,596.0 | not valid: one outlier run; the other pairs show about −500 ms |

  - **Modes kept** (`MAAVO_PF_M65=0` turns all off):
    - hc down tile order (−117 ms at 16K, bit-identical);
    - a barrier-free per-wave QSA attention kernel (−107 ms);
    - GDN scan with 4 lanes per row (−18 ms).
  - **Correctness:** KL 0.011806 / 97.6746%. Needles 6/6. Prefix replay identical. Deterministic. The quick-tier, gpu_prefill and gpu_backend tests pass on the merged tree.
  - **4K first-token flip:** the token after the 4K prompt changed (0 → 26) only with both new modes together. That points to a near-tie, accepted under the keep rule.
  - **Ceiling:** 16K is now at about 37% of the floor. Remaining, largest first: GEMM main loop (46–50% of peak), chunked WMMA GDN (362 ms against a 43 ms floor), QSA attention, hc down.
- **2026-12-16 14:25: M10.2b accepted** (`docs/reports/task_m10.2b_report.md`). Session follow-ups to M10.2.
  - **Eviction policy** `--evict-policy predict|lru`, default predict. It evicts the session whose predicted next request (last arrival plus its mean gap) is furthest away, and it may drop the session being parked. With 3 agents and a 1 GiB pool on purpose: evictions 9 → 5 and unparks 3 → 5. Switch TTFT is not clearly better (5.7 s against 5.5–5.9 s), because the pool still thrashes.
  - **Incremental park**, default; `--park-full` restores M10.2. Unpark links the live sequence to its image. Park then copies only the rows written since the lowest rewritten position, plus the fixed GDN, PLE and MTP state. At 59K the park drops from 38 to 10 ms (902 → 140 MiB); at 30K from 21.9 to 9.2 ms. Switch TTFT is unchanged, 1.67–1.71 s. Unpark is still a full copy.
  - **Exactness:** after unpark → extend or rewrite → incremental park → unpark, the state is byte-identical (`backend_session_park_exact`, now in the quick tier). The interleaved greedy and sampled runs match their non-parked references. The merged tree on top of M6.5 passes the quick tier and the backend tests.
  - **Warm engram shard:** built as `--keep-engram-cache`. **\[DECISION\]** The default stays M7.5, which drops the shard at open. The kernel reclaimed 5–6 of the 6.4 GB anyway while pinning the store, open took 0.6–1.0 s longer, and no prefill gain was measured.
  - **Still open, for M10.4:** an evicted session re-prefills in full; segment compaction after 8 segments is covered by logic only, not by a test.
- **2026-12-16 14:21: M6.5 32K A/B rerun** (`bench/results/m6.5/quiet_m65_32k.log`, build_release at HEAD, one lock hold). 32K prefill: 3,409.6 → 3,596.8 tok/s. B − A = −499.49 ms (−5.201%), 95% CI [−514.80, −484.18], 3 pairs. Load average was 1.89 at the start and 6.78 at the end, mostly from the batch itself (M7.14a, section 8) plus one agent's builds. The CI is tight. M6.5's gain is now confirmed at all four sizes.
- **2026-12-16 15:05: M9.4 closed, no fix** (`docs/reports/task_m9.4_report.md`). M7.14a's figure of 1.3–1.4 ms idle per token in the first decode after a new prompt did not reproduce.
  - **Host steps:** stamps around every step of the window pass show 0–5 µs each, except the engram gather. That covers the cache mutex, the route report and the launch.
  - **First run after a prefill:**
    - The gather costs about +135–150 µs per token: 11–14 minor faults on engram rows of tokens not seen before.
    - The kernel itself is 2.5% slower in that run, because of expert-cache state after the prefill.
    - The GPU gap is 417 µs over the first 8 tokens and 294 µs after them, against 144 µs in a repeat run.
  - **Production replay** (1 agent, 8 turns): decode is 8.7–9.6 ms per token in every turn. The first 8 rounds cost about 5–15 ms per turn in total.
  - **Cause of the M7.14a figure:** most likely trace overhead plus load (3.9–4.5 then). Not proven.
  - **Kept:** `MAAVO_M94_TRACE=1` (per-pass host stamps, off by default) and the `scripts/bench/m94_*` tools.
  - **Remaining:** the plain-decode gather, 130–220 µs per pass (1–1.5%). It goes with D5, device-side round chaining, together with hiding the gather behind the GPU. Pre-populating the 11.5 GB engram mapping is rejected, because it competes with the pinned store for RAM.
- **2026-12-16 15:20: Quiet-machine reruns** (`bench/results/quiet1216/`, build_release at `1aa5c42`, one lock hold, load average 1.45–3.73 at the run starts).
  - **M9.3 staging threshold** (`stagemin3`: 12 turns, tool results of 1–40 tokens, two rounds of 128 / 16 / 32 / 48). The question cannot be measured this way, and it no longer matters:
    - Every follow-up turn still adds 56–131 new tokens, because the previous answer is part of the new prompt. A turn never goes below 48.
    - 16, 32 and 48 give the same prefill time: 2,943.8–2,947.2 ms over turns 1–11.
    - 128 is slower: 3,557–3,690 ms. A 120–131-token turn then runs at 392–722 ms instead of about 254 ms.
    - **\[DECISION\]** `prefill_stage_min` stays 48. Closed.
  - **Short turns:** a 130-token turn on a 24K prefix takes about 254 ms (about 512 tok/s), almost all of it `pf_head_ms`. 130 tokens × 8 routed experts touch about 98% of the 256 experts per layer, so the turn reads nearly all expert bytes, including the misses over PCIe. Recorded for M10.4 and the expert-cache work; not a task yet.
  - **M10.2 C=1** (`c1`, one agent, 16 turns, `--sessions 1` against `--sessions 4`, order ABBA, 2 pairs):
    - all turns: decode −0.80 tok/s, 95% CI [−2.14, +0.54];
    - turns 1–15: −0.20, CI [−3.23, +2.84];
    - prefill: CI includes zero.

    No regression shown. Closed.
  - **Found: sampled outputs are not reproducible.** Two runs with the same build, flags and seeds (h1 against h2) first differ at turn 5; s1 against s2 at turn 3. Gen counts match until then. A timing-dependent path is likely, for example the expert-cache state choosing a different MoE code path with different rounding, or the draft controller. This conflicts with the keep rule's "deterministic", so it is task M9.5.
- **2026-12-16 15:55: M9.5 accepted** (`docs/reports/task_m9.5_report.md`).
  - **Cause:** sampled server output varies between runs because of the adaptive draft controller, not the engine. The controller reads the measured draft and verify times, so k differs between runs (the k sequences first differ at round 268). A sampled speculative output depends on k: the distribution stays exact, but the realisation changes.
  - **Ruled out:** sampled `--no-spec` runs are bit-identical (a logits hash of every sampled row is equal in both runs, with and without the prefix cache). That rules out the expert cache, the MoE paths, batched prefill, checkpoints and reduction order.
  - **Reproducible:** greedy runs, and fixed k=3 runs, are reproducible.
  - **Kept:**
    - `--spec-sampled-k N`, opt-in: sampled requests use a fixed draft length; greedy requests keep the adaptive controller;
    - `MAAVO_M95_HASH=1` debug output;
    - the replay options `--temperature`, `NOSPEC`, `NOPREFIX`, `SPECARGS`, `REPLAY_ARGS`.
  - **\[DECISION\]** `scripts/serve.sh` keeps adaptive k, because speed matters more there than reproducing a sampled run. Replay A/Bs that compare sampled outputs should pass `--spec-sampled-k`. Next (M9.5b): a controller whose input is deterministic (acceptance history plus a per-N, per-depth cost table instead of the clock), kept only if tok/s does not drop.
  - **Open, M9.5b:** greedy adaptive spec and greedy `--no-spec` agree for turns 0–4 and differ at turn 5 of one replay (". " against " in"). That conflicts with "speculation stays exact against plain decode" unless the window passes for N=1..4 give bit-identical logits per token. Next: dump the top-2 logits at that token for both paths, and check whether each N gives identical rows.
- **2026-12-16 18:35: M9.5b accepted** (`docs/reports/task_m9.5b_report.md`).
  - **Greedy spec ≠ plain was a host bug, not the kernels.** Every row before the divergence is bit-identical between spec and plain (956 rows, including N=2..4 windows at 23K–39K depth; with prefix reuse off, 1,452 of 1,452 rows).
  - **The bug:** a speculative request that ends mid-window left n_past one position ahead of plain decode, and the MTP cache lagged n_past. So the next turn's `continue` was declined, and the end-of-turn checkpoint was declined too (`end_ckpt=0`). Every turn under spec (the production default) re-prefilled its previous output, plus the tokens after an older checkpoint, with batched prefill. Those prefill-computed KV rows flipped a near-tie.
  - **Fix:** `settle()` in `engine::decode` rolls back to plain's end position and runs one MTP catch-up on every exit from the spec loop. Spec and plain are then identical over 8 turns: 1,497 rows, zero hash differences, the same restore sequence, and `end_ckpt=1` every turn.
  - **Expected:** a lower TTFT per agent turn, since the previous output is no longer re-prefilled. Not measured yet; measure it with a replay A/B on a quiet machine.
  - New quick-tier test `quick_spec_end_state`; it fails without the fix. The quick tier and backend tests pass on the merged tree.
  - **Static-cost controller** `--spec-static-cost`, opt-in. A static per-N cost table of measured medians; no depth term was needed, because the slopes from 1.8K to 53K are within noise. Sampled output becomes reproducible: 3 runs × 2 seeds identical. A/B against the clock controller: −0.48 tok/s, CI [−5.85, +4.90] over 20 pairs, every batch at load above 3, so not valid.
  - **\[DECISION\]** It stays opt-in until a quiet-machine A/B. If that shows no loss, it becomes the default: reproducible sampled output at no cost.
- **2026-12-16 19:40: M10.1 accepted, items 2–6** (`docs/reports/task_m10.1_report.md`). Item 1, the N=5..8 phase_bench prototype and paged `kv_addr`, waits for M7.17.
  - **Item 2, expert union on real traffic** (4 agents, 120 requests). Cross-session unions match the design: 14.89 / 26.33 at C=2 / 4, against 15.02 / 27.09. Misses per token grow only 1.23× from C=1 to C=4 at 162 slots, where the design assumed 2.7×, so the §2.8 miss stall is about half. Caveat: the replay agents share a system prompt and a repository, so this is optimistic.
  - **Item 3, acceptance at T=1.0 / top_k 20 / top_p 0.95:** 1.7685 / 2.2897 / 2.5912 tokens per round at k = 1 / 2 / 3. The C=1 model reference drops to 120.9 tok/s (T0: 126.7).
  - **Item 4, QSA block churn:** 170–195 of 512 selected blocks change per token per layer; the design assumed 17.9. An LRU block cache misses 34 / 65 per token per layer at 32K / 58K with 2048 blocks, and 5.8 / 17.1 with 4096 blocks. 2 KiB zero-copy reads reach 28.3 GB/s.
  - **Item 5, D2H:** 27.4 GB/s (from the M10.2b parks); no new measurement needed.
  - **Item 6, chunk cost:** a chunk of 128 tokens or fewer costs a flat 209 / 219 / 229 ms at 16K / 32K / 58K. That is about every expert read once, with the misses over PCIe, plus 5.6–6.0 ms of unlend. The design's linear fit holds within 3% from 1024 tokens up; 4096-token chunks are about 8% faster than the design (M6.5).
  - **Model:** §2.6 per-session numbers move by at most 5%; C=2 k=1 is 80.6–85.4 tok/s per session.
  - **\[DECISION\] M10.3** proceeds unchanged and starts after M7.17, since both edit `window_common.h`.
  - **\[DECISION\] M10.4** uses the measured chunk table instead of the linear fit, with c = 1024 as the default chunk while anyone decodes. With the floor, a small append of fewer than about 62–105 tokens should ride in decode passes, if the N budget has room; the design's crossover was 39.
  - **\[DECISION\] M10.7, the QSA KV block cache, is shelved.** Its gate (at most 20 misses per token per layer) holds only with 4096 blocks, which leaves 159.3 slots at C=4 × 58K, short of the 160 target, and the churn is 10× the assumption. Revisit only if M10.6 (idxraw host-only, prefix page sharing) frees VRAM.
  - **New candidate, M9.6: hybrid CPU+GPU expert compute for short chunks and misses.** The 209–229 ms short-chunk floor is PCIe-bound (expert misses at about 28 GB/s). The host's DDR5 reads the pinned store faster than PCIe does. If the CPU (Zen 4, AVX-512) computes the missed experts' rows for the few tokens that route to each, while the GPU computes the cached ones, both bandwidths add up. The same applies to decode misses. Study first: CPU IQ4_XS expert GEMV throughput for 1–8 tokens per expert on this machine, with and without the GPU busy, and the floor it would give.
- **2026-12-16 20:20: M7.17 reported; D6 rejected** (`docs/reports/task_m7.17_report.md`; the full attempt is in `task_m7.17_full.patch`).
  - **`__noinline__` phase classes in the monolith:** real pass +1.711 ms at N=3 and +2.296 ms at N=4. It recovers part of MoE down (−10.7 µs per layer) but slows the classes that stay inlined (qkvz +17.7 µs per layer).
  - **Per-class kernels:** a kernel boundary costs about 19 µs on the GPU, not the design's 2–3 µs. MoE down as its own kernel is +2.9 ms per pass at N=3, cause unknown. Only the qsa o split gains (−0.26 ms at N=3, 4K), and it is slower at short context.
  - **Proposed keep:** D1 in a separate code object, `decode_window_spec.co`, for N=2..4. `decode_window.co` stays ISA-identical to HEAD (per-kernel disassembly hash, 8 of 8). Logit hashes are identical at N=1..4; the exactness tests, the `exact` column and the needles pass; full ctest 19/19.
  - **A/B against the HEAD kernels**, 6 rounds, INVALID by load (max 4.58): N=1 −0.011 ms (same code); N=2 −1.193 ms, CI [−3.849, +1.463], one outlier (−0.160 ms without it; an earlier batch gave −0.112 ms, CI [−0.162, −0.063]); N=3 −0.373 ms, CI [−0.581, −0.165]; N=4 −0.240 ms, CI [−0.277, −0.202]. End-to-end spec decode was 140.55 → 144.62 tok/s on short prompts and 123.455 → 125.98 at 4K, with no CI.
  - **\[DECISION\]** Keep only D1 in the spec code object. The no-inline variant (`M717_NOINL`) and the split machinery (`MAAVO_SPEC_SPLIT`, segments, class kernels) are removed before the commit (task M7.17b), so M10.3 starts from a lean `window_common.h`. The keep A/B is rerun on a quiet machine after M7.17b.
  - **Open:** why a kernel boundary costs 19 µs (a rocprofv3 trace is the next step; it matters for any future multi-kernel design), and why MoE down is slower as its own kernel.
- **2026-12-16 20:30: M9.6 study accepted** (`docs/reports/task_m9.6_report.md`). **\[DECISION\]** No CPU expert lane, for decode or for short chunks.
  - **CPU expert GEMV**, AVX-512 VNNI, on real experts: 57.6 / 44.0 / 26.1 / 14.4 GB/s at 1 / 2 / 4 / 8 tokens per expert on 6 threads. DDR5 streaming peaks at 58.3 GB/s.
  - **Decode:** a CPU miss saves at most 0.35–0.9% of a token, and it keeps six cores busy.
  - **Short chunks:** a CPU lane adds 10–22 ms per chunk, it cannot be bit-exact against f16 WMMA, and it cannot overlap the previous layer.
  - **The short-chunk floor comes from staging.** For chunks of 48 tokens or more, `prefetch()` stages every non-resident expert of a layer one layer ahead, before the router runs: 81 per layer, 3,240 per chunk, about 195 ms over PCIe. Corpus routing suggests a 64-token chunk touches only 2–10 of the 81; that is estimated, and no engine counter exists yet.
  - **Measured at 64 / 128 / 256 tokens:**

    | Setup | 64 | 128 | 256 |
    | --- | --- | --- | --- |
    | Staged | 209.1 ms | 209.7 ms | 218.3 ms |
    | Zero-copy | 300.4 ms | 341.5 ms | 440.8 ms |
    | All experts in VRAM (IQ2_XXS) | 70.3 ms | 88.0 ms | 124.9 ms |

    While staging copies run, the unrelated main-stream kernels are 2.2–3.5× slower. A likely cause is that the copies run as blit kernels on the CUs (`__amd_rocclr_copyBuffer` in the M7.14a trace); not verified.
  - **Next, M6.6a: route-aware staging.**
    - First, an off-by-default counter of touched non-resident experts per layer.
    - Then copy only the routed missing experts after the router, overlapped with the resident-expert GEMM.
    - Check whether the copies use SDMA or blit kernels.

    Estimated floor: 70–138 ms instead of 209–229 ms per short chunk.
- **2026-12-16 20:50: M7.17b accepted** (`docs/reports/task_m7.17b_report.md`).
  - **Kept:** D1 (the register-resident GDN conv epilogue) in `decode_window_spec.co`, which holds the N=2..4 kernels and is used for N≥2; `MAAVO_NO_SPEC_KERNELS=1` restores the old kernels for A/B.
  - **Removed:** the no-inline check and all split machinery (switches, segments, class kernels, `PIPE` parameters).
  - **ISA:** `decode_window.co` is identical to HEAD, 8 of 8 kernels. The spec kernels are the M7.17 final build's minus the dormant segment code (hash-identical to the full patch at `-DM717_SPLIT=0`).
  - **Tests:** logit hashes at N=1..4 are identical across runs and against the old kernels. The exactness tests pass; the quick tier passes on the merged tree.
  - **Speed:** evidence so far is M7.17's A/B (INVALID by load): N=3 −0.373 ms, CI [−0.581, −0.165]; N=4 −0.240 ms, CI [−0.277, −0.202]. The reruns `ab.py ... A=default+MAAVO_NO_SPEC_KERNELS=1 B=default` on the first quiet machine. If it shows no gain, the spec object is reverted.
- **2026-12-17 01:45: M6.6a accepted** (`docs/reports/task_m6.6a_report.md`). Route-aware expert staging for prefill chunks, on by default (`MAAVO_PF_RSTAGE=0` restores the old path).
  - **Built:** after each layer's sort, `pf_stage_plan` lists the routed non-resident experts on the device, and a shader gather copies exactly those (`pf_stage_gather_n`) while the non-staged gate/up tiles and the shared expert run. The host never synchronises. Logits are bit-identical to the old path; a new cache test covers 2048- and 48-token chunks, overflow experts and both split variants.
  - **Touched experts per layer (of 86–98 non-resident):** prose 1.8–6.8 at 64–512 tokens; code text 26–42; real agent turns in maavo-server 44–72.
  - **Copy engine:** staging was never SDMA or a ROCclr blit; it is our own shader (cache rule: only shaders write slots). DMA staging removes the 2.2–3.5× slowdown of other kernels but loses where the copy is the critical path; after route-aware staging DMA gives nothing, so the shader copy stays.
  - **Speed, prose at 32K, paired A/B (load 2.04 → 2.76):** 64 tokens 214.1 → 55.1 ms (−74.4%), 128: 215.0 → 72.0, 256: 218.5 → 103.8, 1024: 358.2 → 302.9 (−15.4%), 4096: 1166.3 → 1138.3 (−2.3%); all CIs exclude zero. Code text at 64 tokens: 220.4 → 109.0 ms.
  - **Server replay (16 greedy turns, 29–38K prefixes):** prefill 4,851 → 4,750 ms total (−6.7 ms per turn). Real turns route to most missing experts, so the gain there is small; the server also has fewer resident slots (188 at 131K, 24 per layer lent to the 4096-token scratch).
  - **Tests on the merged tree:** quick 7/7, `prefill` 20/20, `cache_` 8/8. The `cache_` filter must run from the repo root (relative `config/` path); from the build dir 6 of 8 fail on the missing draft vocabulary file, not on code.
- **2026-12-17 01:50: M7.18 study accepted** (`docs/reports/task_m7.18_report.md`). The cost of a kernel boundary on one stream; GPU-clock microbenchmarks, interleaved, load 2.1–4.1 (relative numbers).
  - **Plain dependent launch: 2.2 µs** on the GPU, for every HIP launch API and for hipGraph. The design's 2–3 µs was right.
  - **Cooperative launch: 11.7–11.9 µs** (+9.5 µs). HIP sends cooperative kernels to a second hardware queue with barrier-AND handoffs; no knob changes it, and graph capture makes it 16.3 µs. `maavo-long` always launches cooperatively, and the M7.17 segments were cooperative, so part of M7.17's 19 µs was this. The engine's default (`persistent_coop = false`) is the plain launch. **Correction 2026-12-24:** production does not use it, `scripts/serve.sh` passes `--coop`. For the window kernel the plain launch was 0.82 (headless) and 0.92 ms per round slower.
  - **Direct AQL with acquire none / release agent: 1.32 µs.** It needs a ROCr queue in the platform layer, a raw code object and explicit invalidates; about 0.9 µs over a plain launch, so not worth it now.
  - **Executed code size adds to the gap:** 64 KB 6.4 µs, 256 KB 22.9 µs, 1 MB 62.7–79.1 µs (mechanism not attributed). The window code object is 1.2 MB, a likely part of the rest of the 19 µs.
  - **Side finding:** 256-thread kernels without scratch place WGs on only 18 of 30 WGPs at first; with scratch all 30 are used. M7.17's class kernels had no scratch, a possible cause of their MoE-down +70 µs per layer (not confirmed).
  - **\[DECISION\]** No engine change. Benchmarks through `maavo-long` pay the cooperative cost per launch and production does not; numbers stay comparable within a tool. Any future multi-kernel design uses plain launches and kernels with balanced WG placement, and is screened with `MAAVO_SPEC_SEG_COOP=0` first. The faulty grid-barrier co-residency test (report 3.7) is fixed before plain launches of a persistent grid are relied on anywhere new.
- **2026-12-17 02:05: M10.6a accepted** (`docs/reports/task_m10.6a_report.md`). NVMe tier for parked sessions, on by default.
  - **What it does:** a session the park pool must evict (or a live session that cannot be parked) is written to a per-run spill file (O_DIRECT, 16 MiB hashed chunks, header with build/model/layout fingerprints, the next turn's prefix checkpoint). A request that continues it takes route `spill-restore`; reads overlap the park of the live session. Restored state is byte-identical to never evicting.
  - **Measured:** a 58K-token image restores in 147–151 ms (target ≤ 300 ms). M10.2b-style replay, 3 agents, `--park-mib 1024`: 0 sessions dropped (5 evicted + 3 dropped without the tier); switch TTFT mean 1.670 s against 4.738 s with the tier off, in one batch. Load was 3.2–4.0, so these are indicative, not a valid A/B.
  - **Failure handling:** disk full (`fallocate` first), I/O errors, corrupted chunks and stale files all fall back to a logged re-prefill, with counters (`spill_n`, `spill_fail_n`, `spill_restore_n`, ...). Spill directory default `$XDG_CACHE_HOME/maavo/park` (else `~/.cache/maavo/park`), tmpfs refused, NOCOW set on btrfs.
  - **Fix while merging:** Linux `platform::make_directories` was not recursive in practice: the walk dropped each `/`, so `/a/b/c` created `/a`, `/ab`, .... The spill test was being skipped ("cannot create the spill directory"), and production's default `~/.cache/maavo/park` would have failed the same way when `~/.cache/maavo` did not exist. Fixed, with a new CPU test `platform_make_directories_nested`. After the fix `backend_session_spill_exact` runs and passes; quick tier 7/7, `backend_` 4/4.
  - **Open:** the victim's spill write (80–186 ms) is synchronous on the switching request and could move off the TTFT path; Windows is a stub.
- **2026-12-17 02:25: M10.3 accepted** (`docs/reports/task_m10.3_report.md`). Multi-session window kernel: one pass evaluates up to 4 sessions' tokens, N ≤ 4 in all (`decode_window_ms1..4`, separate `decode_window_ms.co`). Session 0 is the live sequence (flat KV, the engine's rings); 1..S are resident secondaries (paged KV, own rings), with per-session rollback.
  - **Exact:** 46/46 rows (F16) and 69/69 rows (int8, depths 4K–33K) bit-identical to each session's own `eval_window` passes; 32/32 sampled draws equal. `decode_window.co` (8/8) and `decode_window_spec.co` (6/6) are ISA-identical to HEAD.
  - **Pass times (ms, batch 2, load 2.20 → 3.29), 4K / 32K:** W1 10.030 / 10.655, W4 18.776 / 20.138, M4 18.128 / 19.173, C2k1 21.786 / 22.471, C4k0 23.001 / 24.775. Above the §2.6 bands: the measured cross-session union excess is larger than M10.1's (ΔU 5.46–5.48 at C=2 k=1, 9.64–9.97 at C=4 k=0), and the pass pays more expert misses at 154 slots.
  - **What it buys anyway:** four agents decoding at once get 4 tokens per 23.0 ms at 4K, against 4 × 10.03 = 40.1 ms when served one after another (about 1.74× aggregate). C=2 k=1 is 4 tokens per 21.8 ms. M4 (the ms object, one session, N=4) is 0.65 / 0.97 ms faster than W4, with half the misses.
  - **Merge note:** M10.3 and M10.6a both appended code at the same places in `engine.cpp`, `long/main.cpp` and the quick filter; resolved as keep-both. Quick tier 7/7 (with `window_ms_exact_quick` and `backend_session_spill_exact`), `window_` 7/7.
  - **\[DECISION\]** Accept the measured union and miss numbers as the §2.6 model (the M10.1 replay was the optimistic bound it said it was).
  - **Not built, next (M10.4 scope):** wiring `eval_ms` into the server scheduler, a single-launch batched sampler over pass rows, batched MTP and `spec_verify` of secondaries' rows. Until then speculation serves only the live sequence.
- **2026-12-17 02:40: M6.6b merged opt-in** (`docs/reports/task_m6.6b_report.md`). Chunked WY/UT GDN prefill scan on WMMA (`pf_gdn_c1` + `pf_gdn_c2`, 64-position sub-chunks aligned to absolute positions, F16 operands, F32 accumulation and state), behind `MAAVO_PF_GDNC=1`; the default stays the M6.5 scan.
  - **Speed:** one 4096-token chunk of one layer 0.969 ms against 2.917 ms. GDN scan phase 16K 361.7 → 126.5 ms, 32K 720.5 → 252.5 ms, 8K@49K 179.1 → 63.0 ms. Wall, paired: 4K −53.82 ms, CI [−55.68, −51.96] (valid); 16K −213.61, 32K −422.78, 8K@49K −104.61 ms (load above 3, invalid).
  - **Quality:** KL gate pass (0.012239 / 97.6063%), needles 6/6, deterministic (two 16K dumps bit-identical).
  - **Why not default:** results are bit-identical across call cuts only at multiples of 64 positions. A prefix-cache resume or `continue` at any other position rounds differently from one cold prefill: the server prefix replay gives 1 of 5 turns identical (5 of 5 with the M6.5 scan) and `prefill_split_identity` fails with it on. The 2026-12-15 keep rule no longer needs bit-exactness, but it does need identical output run to run. In the server, where a prefill call starts depends on routing: continue, checkpoint restore, unpark, spill restore or full re-prefill after an eviction. That routing depends on other agents' timing. With chunked GDN a session's output would then depend on what other sessions did, so it fails the determinism condition in practice. Kept opt-in until M6.6c restores cut-invariance.
  - **Merge:** one conflict with M6.6a (the prefill mode note), resolved; `prefill` 21/21 with the default path.
  - **Next, M6.6c (design, \[ESTIMATE\]): aligned rollback.** Make every chunked call start at a multiple of 64: keep the GDN + conv state at a = floor64(n_past), and let each prefill call re-run positions a..n_past−1 (at most 63 tokens) together with the new tokens. Decode then snapshots the recurrent state (about 63 MB, a device copy) each time it crosses a multiple of 64, and prefix checkpoints store that snapshot. Cut-invariance then holds by construction, including after decode. Cost: on average 32 re-run tokens per call, about 8.7 ms at 3,659 tok/s, against a saving of about 13.8 µs per new token, so break-even near 630 new tokens per call. Long first prompts gain 0.2–0.4 s; short agent turns (150–650 tokens) about break even. Only worth it together with M10.4's chunking; queued behind M10.4.
- **2026-12-17 02:05: M7.17b keep A/B rerun (`bench/results/quiet1217/m717b_ab.*`): D1 spec object kept.** `ab.py`, 6 rounds ABBA, build_release at d00b47d, A = `MAAVO_NO_SPEC_KERNELS=1`, B = default, 4K. B − A per pass: N=1 −0.033 ms [−0.106, +0.041] (same code); N=2 −0.151 [−0.211, −0.091]; N=3 −0.349 [−0.407, −0.292]; N=4 −0.323 [−0.366, −0.279]; 0 of 6 rounds with d > 0 at N=2..4.
  - Load was 2.31 at the start and peaked at 3.93, so the tool marks the batch INVALID. No other job ran: the start load is the desktop (compositor and browser, about one core), and the rise is the batch's own host threads. The result matches M7.17's earlier batch (N=3 −0.373, N=4 −0.240).
  - **\[DECISION\]** M7.17b is kept. **\[RULE refinement\]** The load limit is meant to exclude competing jobs. A batch whose start load is below 3 with no other agent or build running counts even if its own threads push the 1-minute average above 3; the report must say so and show the start load.
- **2026-12-17 02:20: M9.5b static-cost controller A/B (`bench/results/quiet1217/m95b_short`).** 5 seeds, paired and order-alternated, short agent replay (12 turns), T=1.0, build_release at d00b47d; start load 2.91, the desktop the only other load. B (`--spec-static-cost`) − A (clock-driven): −1.57 tok/s (−1.35%), 95% CI [−4.78, +1.63]; per seed A 116.45 / 116.32 / 117.83 / 115.54 / 115.28 against B 115.89 / 115.78 / 112.44 / 112.80 / 116.64.
  - **\[DECISION\]** No gain shown, and 4 of 5 seeds lean toward A. The clock-driven controller stays the default. `--spec-static-cost` stays opt-in, for A/Bs that compare sampled outputs.
- **2026-12-17 03:30: M10.6b, write-back cleaning of spill images: not merged** (`docs/reports/task_m10.6b_report.md`; code in `task_m10.6b_attempt.patch`, exact, tested).
  - **Result:** the spill write leaves the switch path, but switch TTFT does not drop: +0.014 s, CI [−0.099, +0.127].
    - With a 1 GiB pool the victim is usually the live session, which cannot be cleaned ahead of time.
    - Preferring clean victims trades writes for restores: 153 ms against 11 ms unparks.
  - **Decode during background cleans:** −25.6 tok/s, CI [−48.1, −3.0], at 58K. The model file and the spill share one NVMe, and kyber ignores idle I/O priority.
  - **\[DECISION\]** Not merged. **\[RULE\]** Background disk work during decode needs a rate cap and its own decode A/B.
  - **Found, follow-up M10.6c:** greedy replay outputs differ between runs of one build (11 of 33 replies identical). A likely cause is timing-dependent eviction: a dropped session re-prefills, and prefill-computed KV differs from decode-computed KV (the same mechanism as M9.5b). Check whether any path besides a full re-prefill differs. If only re-prefill, document that sessions are exact unless dropped.
- **2026-12-17 04:50: M10.4 merged opt-in; production keeps time-slicing** (`docs/reports/task_m10.4_report.md`).
  - **Built:** `--concurrent N` (2..4, default off) puts the scheduler (`src/server/scheduler.{h,cpp}`) in front of the engine:
    - shared decode passes, with no speculation in them;
    - a batched sampler (one launch, per-row settings);
    - prefill interleave: shortest prompt first with aging, a 1 s bounded wait, 1024-token pieces, a 50/50 time share;
    - session move-out and move-in without a state change, and mid-pass cancel;
    - piecewise prefill equal to one call;
    - counters in `/health`.
  - **Exactness:** every session's output is bit-identical to serving it alone. The GPU tests cover 2 and 4 agents, joins, greedy, seeded sampled, a pool too small for all decoders, and cancels. Production replays at C=1/2/4 gave identical replies. On the merged tree: quick tier, backend 4/4, spec 8/8, smp 6/6, sched 4/4; full ctest 20/20 on the test build.
  - **Acceptance fails:**

    | Case | Result |
    | --- | --- |
    | C=2 aggregate | 0.69× time-sliced (gate 1.2×) |
    | C=2 TTFT | 1.40× (passes) |
    | C=4 | 0.60× aggregate, 1.48–1.72× TTFT |
    | C=1 with the flag on | −10.8 tok/s, CI [−19.3, −2.3] |

    All timings were at load 2.1–4.9, so they are indicative.
  - **Causes:**
    - The secondaries' page pool and rings are a fixed VRAM reserve taken from the expert cache: 188 → 153 slots per layer. That costs about 31% of prefill and 6.5% of decode. The scheduler path itself costs nothing measurable: 1.0018× against the same reserve.
    - Agent turns are prefill-dominated, so decodes rarely overlap: 1.2–1.4 sessions per pass on average. A two-session pass without a draft is no faster per token than solo speculation.
    - With the reserve held equal, the result is 0.90× time-sliced at C=2 and 0.80× at C=4.
    - The estimate with one-draft speculation in shared passes and no carve-out is about 1.17×, still under the gate.
  - **\[DECISION\]** `--concurrent` stays off; `scripts/serve.sh` is unchanged. For this agent workload the concurrency wins are sessions (M10.2), incremental park (M10.2b) and the spill tier (M10.6a): no re-prefill on a switch, about 1.6 s switch TTFT. Further batched-decode work (C=2 k=1, expert-cache page lending, M10.5 N≤8, small appends in decode passes) is shelved until a workload with overlapping decodes appears. Prefill speed is the lever for agents, so the queue moves to prefill: M6.6c (aligned GDN cuts, so the chunked GDN scan of M6.6b can become the default), then the prefill GEMM main loop.
- **2026-12-17 06:15: M6.6c accepted; the chunked GDN prefill scan (M6.6b) is now the default** (`docs/reports/task_m6.6c_report.md`; `MAAVO_PF_GDNC=0` restores the old scan).
  - **Invariant:** GDN sub-chunks are 64 positions at absolute multiples of 64. Every prefill chunk end and every checkpoint is a multiple of 64. The unaligned end of a prefill run is never a resume point. A later `prefill()` that starts exactly there rolls back to the last aligned checkpoint and re-runs at most 63 tokens.
  - **No extra tail chunk:** the last chunk records the aligned state in passing, into a spare ring slot (`S_mid` in `pf_gdn_c2`, plus `pf_gdn_convstate`). The tail-chunk split survives only as the fallback when there is no spare slot. That fallback costs about 30 ms per call, and production never takes it.
  - **Evidence:**
    - `prefill_split_identity` passes;
    - cuts at 1–339 through restore and through a direct second call give 0 differing logits;
    - prefix replay 5 of 5 identical;
    - KL 0.012239 / 97.6063%; needles 6/6; deterministic;
    - full ctest 18/18 on the test build; quick tier, prefill 22/22, backend 4/4 and sched 4/4 on the merged tree.
  - **Limits, flagged rather than silent:** with the prefix cache off, or after a park of a prefill-only state, a resume at an unaligned end continues in place with different rounding (`resume_inexact`). The server runs with the cache on. Non-final scheduler pieces now end on multiples of 64.
  - **Quiet A/B** (`bench/results/m6.6c/quiet_*`, build_release, start load 2.65, no other job):

    | Case | B − A | 95% CI |
    | --- | --- | --- |
    | 16K | −208.69 ms (−4.76%) | [−211.64, −205.73] |
    | 128 tokens at 32K | −1.10 ms | [−1.30, −0.89] |
    | 300 tokens at 32K | −4.51 ms | [−6.37, −2.66] |
    | 320 tokens at 32K | −3.85 ms | [−4.02, −3.69] |
    | 500 tokens at 32K | −6.53 ms | [−6.81, −6.25] |
    | 512 tokens at 32K | −5.46 ms | [−7.31, −3.61] |

    Unaligned and aligned lengths gain alike.
- **2026-12-17 13:05: M6.7 accepted: prefill 8–9% faster** (`docs/reports/task_m6.7_report.md`). New WMMA GEMM main loop:
  - no barrier wait on every global load (that wait was 25–27% of cycles);
  - next-tile prefetch while the current tile computes;
  - empty row groups skip their WMMAs;
  - a cheaper Q4_K/Q5_K dequantiser;
  - the MoE kernels at full occupancy without spills.
  - Switches `MAAVO_PF_G2D/G2G/G2N/G2H` (on) and `G2X` (off). `MAAVO_PF_M67=0` restores M6.6c.
  - Bit-identical: unit tests, a 16K end-to-end run against M6.6c, KL 0.012239 / 97.6063% (unchanged), needles 6/6, prefix replay 5/5, spec hashes; full ctest 20/20. The quick tier and prefill 22/22 pass on the merged tree.
  - **Quiet A/B** (`bench/results/m6.7/quiet_*`, start load 2.75–2.89, no other job):

    | Case | B − A | 95% CI |
    | --- | --- | --- |
    | 4K | −90.34 ms (−9.1%) | [−92.49, −88.19] |
    | 16K | −346.38 ms (−8.3%) | [−352.32, −340.44] |
    | 300 tokens at 32K | −10.52 ms (−8.7%) | [−12.32, −8.72] |

  - Known: `G2D` also switches dense Q6_K GEMMs, which are slower on the new loop. This model has none.
- **2026-12-17 14:40: Independent review** (`docs/reports/review_astra_2026-12-17.md`). A review confirmed C1, C3 and the M9.6/M9.5b corrections against the code and logs, and they hold. The other findings are the reviewer's code deductions and are not yet reproduced.
  - **C1, the M10.6c lead (verified):** in `m10.6b/replay_v2`, request 30 (s3, LCP 55417) has `route=unpark restore_kept=55417` in head1 and `route=spill restore_kept=55246` in head2. Both restores succeeded, with no failed restore and no eviction.
    - Cause: the server sets the session anchor to `min(n_prompt, n_past)` (`engine_backend.cpp:671`). `spill_write` keeps only checkpoints at or below the anchor, which drops the end-of-decode checkpoint that RAM park keeps. Disk restores therefore re-prefill the generated tail, and prefill arithmetic differs from decode arithmetic (the M9.5b mechanism).
    - M10.6c's hypothesis (only full re-prefill after a drop differs) is wrong.
    - The 11-of-33 count also included clock-seeded tool-call IDs in the equality test. Use the M9.5 comparison convention and log token hashes.
  - **C2:** nested eviction during unpark or spill restore can erase the session being restored, which leaves a dangling reference.
  - **C3 (verified):** in `spill_write`, a throwing `MAAVO_HIP` after the writer threads start unwinds joinable `std::thread`s, which calls `std::terminate`.
  - **C4 and I3 (opt-in `--concurrent` only):** these are scheduler lifetime, admission and page-exhaustion bugs.
  - **I1:** M6.6c's unaligned-tail marker is engine-local and is not saved in park or spill images. The plan's claim that this case is flagged is wrong for a prefill-only turn parked at an even, non-grid end. Cancellation at the first poll also leaves `n_past` rewound.
  - **I2:** spec decoding stops one window early at the context limit, where plain decoding would emit another token.
  - **I4:** on an exception, prefill can unlend expert slots before the gather on the copy stream finishes.
  - **Record corrections:**
    - M9.6: a CPU/PCIe split *saves* 10–22 ms per chunk against a PCIe-only fetch. It does not add them (report §3.1).
    - M9.5b: the batch started at load 3.38, not 2.91 (`m95b_ab.log:2`). The 2.91 was a later sample, so the batch fails even the refined rule, and the static-cost result is exploratory.
    - M10.3: C2k1 is one verify pass over replayed tokens, not four delivered tokens.
    - `run`'s paired CI prints "excludes 0" for a single pair. It must refuse a verdict without degrees of freedom.
  - **Follow-up work**
    1. **M10.6c:** spill-path checkpoint policy and spill hardening (C1, C2, C3, I1), with an exact-route test matrix that asserts equal kept positions, first-logit hashes and generated IDs across live, park, direct spill and pool spill.
    2. **M6.11:** I2, I4, the cancellation-at-first-poll contract and `run` CI verdicts.
    3. Resume M6.8.
    4. Before `--concurrent` is ever on by default: C4 and I3.

    M10.3b (batched MTP for secondaries) stays shelved until production traces show sustained simultaneous decodes.
  - **\[RULE\]** Every timing arm saves the executable and code-object hashes with it, and `ab.py` logs every load sample. The verdict is based on the start load plus a check for competing jobs.
- **2026-12-17 20:35: M10.6c accepted: every session restore path continues bit-identically** (`docs/reports/task_m10.6c_report.md`).
  - **C1:** spill images keep the same newest checkpoints as RAM park (`--park-ckpts`, minimum 2, default 3), including the settled end-of-decode checkpoint. The prompt-length anchor no longer filters them. Live continuations trim the live checkpoint set to the same count (`Engine::limit_session_checkpoints`), so live, park and spill have the same resume candidates. New forks still search all live checkpoints. `--park-spill-ckpts` must equal `--park-ckpts`. The spill format is now version 2, so version 1 files are refused.
  - **C2:** the restore target is protected through every eviction tier, nested disk reclamation included. When nothing else can be reclaimed, the spill is refused, counted and tagged. **C3:** a scope guard joins the writer threads and drains the stream on every exit, and an injected producer fault returns an error and removes the partial file.
  - **I1:** park and spill images carry the M6.6c dirty-tail state. `pf_resume_inexact` is in the server telemetry. Cancellation at the first poll returns before the rewind.
  - **Tests (agent):** a GPU matrix of live / RAM / direct spill / pool spill × decode and prefill-only ends at odd and even positions × extension and rewrite passed 32/32, checking kept position, a full first-logits hash and 4 greedy IDs. The C2 and C3 fault injections pass. Full ctest 20/20. Determinism, prefix replay 5/5 and the N=1/N=4 spec hashes are unchanged, and the four decode-window code objects are byte-identical.
  - **Cost:** the third checkpoint costs 132382720 extra bytes per spill image, written and read (measured on a 1286-token source).
  - **Replay** (`bench/results/m10.6c/replay_planner2`, IQ4_XS, 3 agents × 11 turns, greedy):
    - Runs: RAM with a 4096 MiB pool (30 unparks) against disk with a 1024 MiB pool (18 spill restores, 12 unparks), with 0 drops and 0 inexact resumes.
    - **33 of 33 turns identical**, including prompt and generated token hashes. Before M10.6c, two runs of one build matched on 11 of 33 by the old comparator, or 31 of 33 with tool-call IDs excluded.
    - Quick ctest 7/7 on the merged build.
  - **Fix:** the replay script's disk arm used a 256 MiB pool, which is smaller than one image (400–500 MiB). Every switch then dropped the session with "park failed", and nothing was spilled (`replay_planner`, 4 of 33 identical, all re-prefills). It now uses a 1024 MiB pool.
  - **Found, for M6.11:** a live session whose park image is larger than the whole park pool is dropped (`park_error="park pool budget..."`, then `dropped=...(park failed)`) instead of being spilled directly from VRAM. Production's 4096 MiB pool makes this rare, but it is a silent loss of exactness under a small `--park-mib`.
  - **\[DECISION\]** Accepted. Sessions are now exact across RAM and disk restores. Only a reported drop (capacity or I/O failure) re-prefills.
- **2026-12-18: M6.11 accepted** (see `docs/reports/task_m6.11_report.md`, evidence in `bench/results/m6.11/`).
  - Oversized live images spill directly before pool eviction, including forks. Spec decode handles the final pending token at the context limit (I2). Prefill drains both streams on abort before returning lent slots (I4). M10.6c already covered the first cancellation poll.
  - Paired verdicts require at least two pairs. The timing drivers record artifact hashes and ab.py records load and competing processes.
  - Reviewed 20 distinct passing CTest entries, all four build manifests and 5/5 prefix replay turns. Validation repeated backend_session_spill_exact successfully and checked six CPU driver tests. No timing claim.
- **2026-12-18: M6.8 accepted** (see `docs/reports/task_m6.8_report.md`, `bench/results/m6.8/integrated/`). Restored the paused non-GEMM work on top of M6.7 and M6.11. Keep pipelined QSA pair attention, fused routing, stable bucket sort and fused GDN convolution/normalization on by default. `MAAVO_PF_M68=0` disables the group.
  - Paired in-process A/B, M6.7 on throughout. Mean prefill time fell 5.596% at 4096, 6.502% at 16384, 6.564% at 32768, 6.530% for 8192 at 49152 and 2.601% for 300 at 32768. All five intervals exclude zero. Start loads 2.88, 1.96, 2.97, 2.95 and 2.95 respectively. Later load exceeded 3 without observed competitors.
  - CTest 20/20, prefix 5/5, needles 6/6. Byte-identical F16 and int8 16K dumps, short prompt and determinism checks. Concurrent scheduling stays opt-in pending C4 and I3.
- **2026-12-18: M6.9 experiment.** Target the QSA top-512 compaction cost at long context (M6.8 report). Pack the strict and tie counts into one scan and preserve the original index order. Require exact selected IDs under ties and a paired engine gain before adoption.
- **2026-12-18: M6.9 accepted** (`docs/reports/task_m6.9_report.md`, `bench/results/m6.9/`). Use packed QSA selection by default. `MAAVO_PF_PACKED_TOPK=0` retains the separate scans. Paired total prefill time fell 1.715% for 8192 at 49152, 0.220% at 4096, 0.368% at 16384 and 0.605% at 32768. The 300-token append at 32768 was unresolved. CTest 20/20, prefix 5/5, identical 16K dumps and continuation.
- **2026-12-18:** M10.4b addressed C4 and I3. Concurrent scheduling remained opt-in.
- **2026-12-18: M6.10 experiment.** Reduce repeated indexer query conversion and LDS reads by reusing each WMMA query fragment across two key tiles. Require identical scores, including partial tiles, and a paired long-context prefill win.
- **2026-12-18: M6.10 accepted** (`docs/reports/task_m6.10_report.md`, `bench/results/m6.10/`). Keep two key tiles per wave on the WMMA indexer path. `MAAVO_PF_SCORE2=0` selects the previous implementation. Paired total prefill fell 2.400% for 8192 at 49152, 0.529% for 16384 and 0.929% for 32768. The 4096 and 300-at-32768 cases were unresolved. Exact scores, identical 16K dumps and tokens, prefix replay 5/5, full integrated CTest 20/20.
- **2026-12-18: M10.4b accepted** (`docs/reports/task_m10.4b_report.md`). Defer completion publication until the scheduling step ends, fail outstanding jobs without retrying finalization, reserve pages across all rows, respect logical context limits and catch up before hidden log exhaustion. Scheduler GPU tests 6/6, multi-session window parity and full integrated CTest 20/20. Concurrent scheduling stays opt-in. The correctness work does not change the workload evidence for the M10.4 default.
- **2026-12-18: M6.12 experiment.** Reduce QSA pair-attention LDS traffic. Keep only a paired engine win with identical attention outputs in both KV formats.
- **2026-12-18: M6.12 rejected** (see `docs/reports/task_m6.12_report.md`). Packed V writes, paired score chunks and a softmax fast path increased paired prefill time. Reading masked V from row zero failed exactness. Kept the original M6.8 pair kernel.
- **2026-12-18: M9.7 accepted** (see `docs/reports/task_m9.7_report.md`). Sampled speculation skips history staging with penalties off and stages only the required suffix otherwise. [MEASURED] Paired host staging improved at 41288 and 131072 tokens. Default server replay matched output but did not resolve a throughput difference. All 20 CTest entries passed.
- **2026-12-18: M9.8 accepted** (see `docs/reports/task_m9.8_report.md`). Count long-window penalties with a histogram and occupied-ID bitmap. [MEASURED] At 41288 prompt tokens, presence penalty 0.1 and full history, four paired server comparisons gave B − A -0.966025641025642 ms per post-first token, 95% t interval [-1.685402422594659, -0.24664885945662485]. All 16 replay records matched across builds for their session. The default sampling path bypasses this work.
- **2026-12-19: M9.9 accepted** (see `docs/reports/task_m9.9_report.md`). One pinned transfer reads sampler results and barrier status. [MEASURED] At T=0.7, top-k 20 and top-p 0.95, eight paired runs reduced two-draft verification by 17.475 us on average, with a 95% t interval of [15.880503088885535, 19.069496911114467] us saved. Sampler code object identical. Injected abort recovery passed, full CTest 20/20. End-to-end throughput impact unmeasured.
- **2026-12-19: M9.10 accepted** (see `docs/reports/task_m9.10_report.md`). Pack penalty entries for synchronous sampler rows into one pinned upload. [MEASURED] Eight alternating pairs showed faster two-draft verification with penalties in both tested profiles. For T=0.7 with top-k, top-p, min-p and penalties the 95% t interval was [5.578674076319335, 10.171325923680662] µs saved. No gain established without penalties. Server throughput unmeasured. Full CTest 20/20.
- **2026-12-20: M9.11 accepted** (see `docs/reports/task_m9.11_report.md`). Greedy MTP copies only requested token IDs to the host and skips result copies for catch-up. [MEASURED] Separate-process timings were inconclusive. In one loaded IQ4_XS engine, 12 alternating pairs per prompt on chat, code and math saved 0.0833271774980757 ms of draft time per 96-token response on average. Total decode time remained unresolved. All 72 timed responses matched plain greedy. CTest 20/20 after resuming an interrupted run.
- **2026-12-20: M9.12 accepted** (see `docs/reports/task_m9.12_report.md`). Combine control, tokens and available routing feedback into one transfer for window and greedy MTP launches. Sampled MTP preserves per-launch routes and reads final tokens and control together. [MEASURED] On chat, code and math at fixed k=3, the combined path won 64/72 greedy and 68/72 sampled decode pairs. All 288 timed responses matched their references. Typical latency improved, but the paired mean time intervals across prompts included zero in both modes. Full CTest 20/20.
- **2026-12-20: M9.13 accepted** (see `docs/reports/task_m9.13_report.md`). Wave32 prefix and suffix scans replace shared-memory scans in GPU sampling. [MEASURED] Eight alternating pairs, T=0.7, top-k 20 and top-p 0.95 saved 4.187500000000002 µs per synchronous draft step and 4.737500000000001 µs per two-draft verification on average. CPU parity and tied-bin boundaries passed.
- **2026-12-20: M9.14 accepted** (see `docs/reports/task_m9.14_report.md`). Queue the previous draft token's pinned readback before the existing stream wait when penalties are enabled. [MEASURED] Saved 0.561258163717058 ms of draft time per 96-token response across 24 paired indices on chat, code and math. All 144 outputs matched. Mean total decode time remained unresolved.
- **2026-12-20: M9.15 accepted** (see `docs/reports/task_m9.15_report.md`). Scan workgroup masses in vocabulary order and use each group's own draw interval for regular, bonus and residual sampling. [MEASURED] Paired timing improved in 12 of 15 cases relative to M9.14. Greedy drafting with repeat penalty slowed by 0.9124999999999996 µs in isolation. The combined comparison against M9.12 in M9.16 did not resolve a difference for that case.
- **2026-12-20: M9.16 accepted** (see `docs/reports/task_m9.16_report.md`). Reduce eight wave maxima in parallel, preserving the lowest token ID on ties. [MEASURED] Against M9.12, the combined sampler won 70 of 72 sampled decode pairs on chat, code and math at fixed k=3 without penalties. Mean saving per 96-token response was 0.6819186591439853 ms, paired 95% t interval [0.5850859932906628, 0.7787513249973078] ms. All 144 timed responses matched. Prefill and HTTP serving excluded. Full CTest 20/20.
- **2026-12-20: M7.19 accepted** (see `docs/reports/task_m7.19_report.md`). Batch up to five expert down tiles in the speculative N=4 window. Leave N=2 and N=3 unchanged after mixed results. [MEASURED] Six paired 4K comparisons saved 0.28366666666666634 ms per verification pass on average. In the fixed k=3 engine replay with the server's launch mode, pooled throughput rose from 157.13254749794615 to 159.84663055975471 tok/s. All 36 pairs improved and all 72 timed outputs matched. Logits matched byte for byte on 1944 rows at 64, 4096 and 32768 tokens on two grid sizes. Full CTest 20/20. Adaptive and HTTP throughput unmeasured.
- **2026-12-20: M7.20 accepted** (see `docs/reports/task_m7.20_report.md`). Specialize speculative verification by window size and build the routed expert union with wave ballots. [MEASURED] On chat, code and math, eight alternating fresh-process pairs improved pooled adaptive greedy decode from 145.05976748862454 to 150.43881552815364 tok/s and fixed two-draft sampling from 150.78767325196748 to 151.14416523438769 tok/s. All 192 timed outputs matched. At depth 4096 the paired 95% timing intervals favored the new kernel for N=2,3,4. All 1944 logit rows matched byte for byte at 64, 4096 and 32768 tokens on two grid sizes. Full CTest 20/20. HTTP and long-context generation throughput unmeasured.
- **2026-12-21: Display settings and launcher** (`scripts/maavo.sh`, linked as `maavo`; raw data in `bench/results/displaytune/`). [MEASURED] With two monitors on the dGPU and a 5120 MiB reserve, 52 workgroups beat 40 in 4/4 HTTP pairs: short greedy 104.22767542694007 to 113.74936827801622 tok/s, sampled at 23815 tokens 102.64789780632994 to 109.21186728862988 tok/s. No amdgpu faults logged. A 4096 MiB reserve was rejected: 1287 MiB free after ordinary browser growth. 60 workgroups with monitors attached is untested. Greedy text at 23815 tokens differs between 40 and 52 workgroups; the likely cause is the split-K chunk count (M7.3), not isolated. **Finding:** `hipMemGetInfo` does not see VRAM held by other processes, so `--cache-reserve` is not real free VRAM; the launcher adds the usage read from sysfs.
- **2026-12-22: M13 accepted, web dashboard** (`docs/reports/task_m13_report.md`, `docs/RUNBOOK_dashboard.md`). Live numbers, history, controls and graphs work; only the model menu waits for M12. **\[DECISION\]**.
  - A separate program, `maavo-dashboard`, because it must stay up while the engine is stopped. It reuses the server's HTTP layer, links no GPU code, and keeps its history in SQLite. No web framework; the graph library (uPlot, MIT) is in the repo and nothing is loaded from the internet.
  - Reachable from every tailnet device without a login (`tailscale serve`, port 8444), never from the public internet. Numbers only: no prompt or reply text is shown or stored.
  - Everyone on the tailnet may start, stop, restart and cancel; a running request needs a second click. The rules of `scripts/maavo.sh` hold (headless is refused with a monitor connected).
  - Requests are kept for good, GPU and memory samples for 7 days. Replies under 32 tokens stay out of averages.
  - The dashboard starts at boot; the engine does not.
  - Model switching gets a menu of tested setups. UD-IQ4_XS is the only one until M12 makes the abliterated file work.
  - Not in M13: chat, the model API over the tailnet, phone notifications.
  - **A/B (criterion 4), n = 5 rounds:** new build against old: decode +0.06 % (interval includes zero), prefill +0.09 %. Dashboard running or page open: no cost seen, with wide intervals (up to about 2 % on short prompts could hide).
- **2026-12-22: M6.13 accepted, prefill with monitors connected 1.74 times as fast** (`docs/reports/task_m6.13a_report.md` analysis, `docs/reports/task_m6.13b_report.md` change). The staging area held 96 experts per layer; at 112 to 119 cache slots more are missing, and the rest was read over PCIe by the kernels. The two halves are now one buffer of 192, at no VRAM cost.
  - **\[MEASURED\]** 17,881 tokens in desktop mode: 9137.5 to 5245.4 ms (1956.9 to 3408.9 tok/s), interval of the difference −42.9 to −42.3 %. Decode unchanged, replies bit-identical.
  - Next candidates (same report and `task_m9.17a_report.md`): stage chunks under 48 tokens, do not split a suffix that fits in one chunk.
- **2026-12-22: M11.1 accepted, specification and CPU reference of the vision path** (`docs/spec/qwen4exp_vision.md`, `docs/reports/task_m11.1_report.md`). `src/cpu/ref/vision.*` and the tool `maavo-vision`; no GPU code, the engine and the server are unchanged.
  - Parity with llama.cpp on nine generated images: resized pixels identical; with llama.cpp's number formats imitated the image tokens have a cosine of at least 0.999999863964 per image. Against llama.cpp's default (16-bit activations) the lowest cosine per image is 0.999230345610; a 16-bit GPU version is judged against that range.
  - Not verified: the vendor's model was not run, and no image went through a text model. All GPU times in the report are estimates.
  - **\[DECISION\]** Merger activation erf (tanh only for parity runs with llama.cpp); 64 to 2,116 tokens per image; llama.cpp's resampler; aspect ratios above 200:1 are refused; images only as inline data, never fetched from a URL (the server must not make requests into the local network).
  - The rest of M11 (GPU encoder in the borrowed prefill slots, image ids and positions in `Engine::prefill`, an image decoder) comes after the open text-speed work, because of the rule that text speed is protected.
- **2026-12-22: M9.17 accepted, follow-ups start sooner** (`docs/reports/task_m9.17a_report.md` analysis, `task_m9.17b_report.md` change). Chunk ends are counted from the start of the run, so a follow-up is no longer cut where it crosses a multiple of 4096; chunks below 48 tokens copy their missing experts first as well (`prefill_stage_min` 1).
  - **\[MEASURED\]** Desktop, 119 slots: 1,408 new tokens across such a multiple 565.0 to 427.3 ms; follow-ups of 18 to 23 tokens 251.072 to 91.93425 ms (medians). Decode unchanged (interval includes zero), replies identical.
  - **\[RULE\]** Intervals over prompts average the repeats of a prompt first; repeats are not independent samples (found by the review of this entry and M7.21).
  - A follow-up that starts on an odd position can round differently in the last bits than before. Headless not measured.
- **2026-12-22: M7.21 accepted, the draft length uses a fixed cost table** (`docs/reports/task_m7.21a_report.md` analysis, `task_m7.21b_report.md` change). The clock-driven controller timed k=3 once, in the slow first round after prefill, and rarely corrected it. This replaces the M9.5b decision to keep the clock as the default; `--spec-clock-cost` brings it back.
  - **\[MEASURED\]** Desktop: greedy +1.31 % [-0.45, +3.07] over 12 prompts, T=1 +1.30 % [-1.90, +4.50], agent replay +1.49 %. All three intervals include zero: accepted because no test shows a loss and the draft length no longer depends on the clock, not as a proven gain. Headless not measured.
  - Rejected: more refills at once (almost none are dropped while decoding), and refilling the borrowed slots by current score (all three long prompts slower, -3.81 % on average).
  - UD-IQ3_XXS on the desktop: **\[MEASURED\]** 143 instead of 119 slots, decode +7.03 % [+3.66, +10.41], mean below the preset 10 %. Not proposed: the gain is small for a lower quality.
  - Copying missing experts during the hit compute: not built. The expert phases grow by 562.2 us per N=3 pass from 160 to 119 slots, below the preset 2 ms.
- **2026-12-22: M13 model menu built, hidden until a second model is accepted.** `config/setups.tsv` lists the tested models; `scripts/maavo.sh` takes `--model NAME` for start and restart, and the Engine dialog offers the same list when it has two or more. The page can only choose a listed model. Checked in a browser with two invented entries and a script that stands in for `maavo.sh`; a real switch between two models is not tested yet.
  - **Build error found and fixed (0dccded):** the M11.1 commit copied `CMakeLists.txt` from a checkout older than the dashboard and dropped the dashboard target and its test. `cp -p` kept the old file time, so no build folder reconfigured and the full ctest still ran the old target. **Rule: merge the updated `CMakeLists.txt` as a patch, never as a copy, and compare `ctest -N` before and after.**
- **2026-12-22: M11.2 accepted, vision encoder on the GPU, standalone** (`docs/reports/task_m11.2_report.md`). `src/engine/vision_gpu.*`, `src/kernels/hip/vision_ops.hip`, tool `maavo-vision-gpu`. No engine or server path calls it yet.
  - All nine images are closer to the F32 reference than the M11.1 limit. Median time 37.999 ms at 256 tokens, 62.030 ms at 576, 351.536 ms at 2,072; first image with the file not cached 262.790 ms at 256 tokens. The block for 2,116 tokens is 193,158,656 B, given by the caller.
  - Merged into main: `ctest -N` gained only `gpu_vision`, all existing text code objects in `build_release` are byte-identical, and `unit_tests`, `server_api`, `dashboard`, `gpu_vision` and `gpu_quick` pass (`bench/results/m11.2/merge_ctest.log`). The accuracy and time runs were not repeated after the merge.
  - **\[DECISION\]** The encoder's pinned host memory is allocated with the first image, so that text-only sessions pay nothing.
  - **\[DECISION\] M11.3 is split.** M11.3a (started): image input in the server up to the backend interface, CPU only. M11.3b (after M12.1 is merged, because both change `engine.cpp` and `prefill.cpp`): encode in borrowed cache slots, image tokens and their positions in `Engine::prefill`, park and spill.
    - Decoder: stb_image, vendored unmodified, PNG and JPEG only. Transparency on white, EXIF orientation applied, at most 50,000,000 pixels and 16 images per request.
    - Image tokens get negative ids from a hash of the image's content and the token's index, so that the prefix cache tells images apart (M11.1 report, section 5.4).
- **2026-12-22: M11.3a accepted, image input in the server** (`docs/reports/task_m11.3a_report.md`, contract for the engine in its section 5). PNG and JPEG as inline data on `/v1/chat/completions`, `/v1/messages` and `count_tokens`. The real engine still refuses images until M11.3b.
  - The template renderer records where each image goes, so a marker string typed by a user is never taken for an image. 157 text-only requests gave the same answers as before.
  - **stb_image comes from its `dev` branch** (commit `593e3c2`): the release on `master` (v2.34) decoded 54 of 60 progressive JPEG test files wrongly. Move to a release once one contains the fix; `srv_img_progressive_jpeg_is_exact` guards it.
  - **\[MEASURED\]** CPU: a 4032 x 3024 JPEG takes 55.347 ms to decode and 268.554 ms to resize; a 1920 x 1080 PNG 26.981 and 10.193 ms.
  - Merged into main: the seven CPU test groups pass and the GPU code objects are unchanged.
  - For M11.3b: `ConcurrentBackend` has to pass on `supports_images()`, rows are looked up by position and never by id, and a negative id outside the listed images is an error.
- **2026-12-22: M12.1 accepted, the abliterated AD-IQ4_XS file runs in the engine and the server** (`docs/reports/task_m12.1_report.md`). It is the second entry of `config/setups.tsv` (`maavo start --model abliterated`, or the model choice on the dashboard). The regular model stays the default (D13).
  - **\[MEASURED\]** Against the CPU reference on the same file, 10 chunks: mean KLD 0.014032, top-1 97.303 %, inside the gate of the regular file (0.021615, 96.590 %). This says nothing about the quality of the abliterated model itself.
  - Pinned memory 18,192 MiB instead of 17,072; on the desktop 105 expert slots per layer.
  - New file formats run in code objects of their own; any type or mix without a kernel is refused. All 26 earlier code objects are byte-identical in `build_release` before and after the merge, and the A/B with the regular model shows no difference.
  - Merged into main: `ctest -N` gained only `gpu_variant`; `unit_tests`, `gpu_prefill`, `gpu_variant`, `server_api`, `dashboard` and `gpu_quick` pass (`bench/results/m12.1/merge_ctest.log`).
  - Checked with the dashboard and the real engine: regular to abliterated and back, two prompts each. Every restart was ready within 10 s with both files in use shortly before; a start with a cold file was not timed.
  - **\[MEASURED\]** Speed against the regular file, desktop setting, greedy, 11 prompts, 400 tokens, order A B B A in one lock hold (`scripts/bench/m121_models.sh`): decode -7.97 % [-11.98, -3.96], mean 105.758 against 115.105 tok/s. Prefill of 13,343 to 13,348 tokens 3,507.1 and 3,574.6 against 3,661.4 and 3,741.3 tok/s. The two models write different texts, so the draft hit rate differs too. The first pass ended at load 3.18; without it the result is -7.94 % [-11.94, -3.94]. No comparison with a regular file of the same size: none is on the disk.
  - `--concurrent` with UD-IQ3_XXS is now refused; before, it loaded a kernel without a path for that file's experts.
  - Open: headless with real use, contexts beyond 13,348 tokens, an expert profile of its own.
- **2026-12-22: M11.3b accepted, images work in the engine and the server** (`docs/reports/task_m11.3b_report.md`). `--mmproj FILE` turns them on, for the regular and the abliterated file. This completes M11.
  - **Text speed is protected (section 2):** all 31 earlier code objects are byte-identical, after the merge too; 188 slots with and without `--mmproj`; decode -0.029 % [-0.079, +0.021], prefill +0.023 % [-0.036, +0.082], measured before the merge.
  - **Parity:** the attention keys agree with the F32 reference on text after an image (mean cosine 0.99614 or more; 0.82072 to 0.89817 when the image positions are ignored). KL lies between running text and short chat answers without an image. Speculation, park and spill: 7 of 7 texts equal, both files.
  - **\[MEASURED\]** First token, later images: 245.90 ms at 256 tokens, 352.63 ms at 576, 925.70 ms at 2,072. The first image adds about 63 MB of VRAM until the server stops.
  - **Wrong answers seen:** with two signs in one question, "9 TO 17" was misread by both files. For the regular file the F32 reference prefers the same wrong token; for the abliterated file this was not checked. One follow-up about a chart got a sum wrong (regular file, not checked against the reference).
  - A follow-up in the same session gives the same text as a fresh session in 3 of 7 cases; text only on main it is 3 of 8. Known cause (M6.6c, M10.2): decode windows and prefill round differently.
  - Not supported, refused with a message: `--concurrent` together with `--mmproj`, UD-IQ3_XXS, `save_state` and the multi-session window. Spill files are version 3 now; older ones are refused.
  - Merged into main: `ctest -N` gained only `gpu_images`; `unit_tests`, `gpu_prefill`, `gpu_variant`, `gpu_images`, `server_api`, `dashboard` and `gpu_quick` pass (`bench/results/m11.3b/merge/`).
  - **\[DECISION\]** `maavo start` turns images on for both models: `config/setups.tsv` names the vision file, a missing file is reported and the server starts without images. Checked on the desktop with both models, three pictures each: 119 and 105 slots as before.
  - The dashboard shows images and their encoding time per request and leaves that time out of the prefill speed.
- **2026-12-22: M12.2 accepted, D14 is closed: no quantization format of our own** (`docs/reports/task_m12.2_report.md`, a study on paper and on the CPU). This completes M12, and with it every milestone of section 9 is accepted or shelved.
  - **\[EST\]** A format that passes D14's gate makes the experts about 0.924 of today's size at best: decode +1.1 to +4.4 % on the desktop, +0.7 to +2.3 % headless. Free dequantization at the same size: at most +4.9 and +5.2 %.
  - Derived from recorded runs: expert misses cost 14.7 to 22.3 % of a decode round on the desktop and 4.0 % headless. Only smaller experts with a larger error would remove a good part of that.
  - **\[MEASURED\], the smaller file we already have, UD-IQ3_XXS:**
    - Quality against UD-IQ4_XS, 10 chunks on the CPU reference: mean KLD 0.125786, p99 1.921849, top-1 91.8466 %. The gate is 0.021615 and 96.590 %.
    - Speed, desktop, 11 prompts, order A B B A (`scripts/bench/m121_models.sh OUT FILE`): decode +4.52 % [+1.79, +7.26], mean 119.644 against 114.620 tok/s; prefill of about 13.3K tokens 3,889.6 and 3,902.8 against 3,624.7 and 3,739.7 tok/s. The third run ended at load 3.54; without it decode is +4.46 % [+1.73, +7.20].
  - **\[DECISION\]** UD-IQ3_XXS is not offered in the model menu: little speed for a clear loss of quality, and it has no image kernels.
  - Reopen D14 only if the quality gate is relaxed.
- **2026-12-22: M9.18 accepted, clients pick the model `auto`** **\[DECISION\]**. Only one model is loaded at a time, so `/v1/models` lists a single entry, `auto`, that means the loaded one. The real name works too; any other name gets 404 `model_not_found` with both names. Replies name the model that answered; before, the server accepted any name and repeated it, so a reply could claim the wrong model.
  - No switching on a request: it restarts the engine, drops every session, and two clients that want different models would make it restart in turns. If it is ever wanted, it is a separate option, off by default.
  - Checked with the real engine and both models: raw requests, and pi with `auto` (text, a picture, a tool call). `unit_tests` and `server_api` pass; the engine code is unchanged.
- **2026-12-23: M13 follow-up, speeds are kept apart by model and profile** **\[DECISION\]**. The 24-hour average, the medians, the runs, the three speed graphs, the request list and the graphics card graph no longer mix Monitors and Headless.
  - The launcher passes `--profile` to the server, which reports it in `/metrics` and its log; the history has a `profile` column (schema 2, an older dashboard refuses the file). Older requests got theirs from the server log by workgroups: 161 Monitors, 3 Headless, 108 other settings, 157 not known.
  - The 24-hour averages and the medians are a table: models by profiles, with the profiles as columns on a phone and as rows on a wider screen.
  - Engine code unchanged: all 38 code objects in `build_release/hip` are byte-identical. `unit_tests`, `server_api` and `dashboard` pass.
- **2026-12-23: short follow-ups borrow fewer expert slots; optional reuse of preprocessed images** (`docs/reports/pi_short_workspace.md`, `docs/reports/pi_image_reuse.md`). Task: end-to-end latency for Pi.
  - A whole prefill run of one chunk of at most 1,024 tokens uses a smaller scratch layout and borrows only the slot rows it needs. On by default, `MAAVO_PF_SHORT_LEND=0` restores the old behavior.
  - **\[MEASURED\]** Headless, regular model, three pairs, outputs identical: a fixed three-tool Pi task took 1,371.6 to 1,375.7 ms instead of 1,598.6 to 1,635.1 ms, and a four-turn HTTP replay was 3.1% to 3.5% faster. The saving per short request is roughly fixed, so longer replies gain a smaller share. With the monitors settings (no desktop running) the Pi task was 11.4% to 11.7% faster and the replay 2.7% to 3.2%. The abliterated model was not timed.
  - `MAAVO_IMAGE_REUSE=1` keeps decoded and resized images in the server. Off by default: it skipped 14 to 18 ms of CPU work per repeat of one chart, and no whole-session gain was established.
  - All 23 test groups, the reference check, the prefix replay and the needle check (6 of 6) pass. The 38 GPU code objects are unchanged.
  - Rejected after exploratory runs: holding the slot refills after a prefill, and keeping the borrowed rows as permanent scratch (`docs/reports/pi_refill_after_loan.md`). Both help replies of a few rounds only, and real short follow-ups took about 135 rounds (median of 323 logged requests, test traffic included). Next: the verify pass of long replies.
- **2026-12-23: M13.4 accepted, agents control the engine over MCP** **\[DECISION\]**. `maavo-dashboard` serves `http://127.0.0.1:8090/mcp` with `engine_status`, `engine_start` (also switches), `engine_restart` and `engine_stop` (`src/dashboard/mcp.*`, `docs/RUNBOOK_dashboard.md`).
  - It is part of the dashboard because that runs while the engine is off and already keeps two starts apart. The rules of `scripts/maavo.sh` hold.
  - **An engine that was used in the last 10 minutes counts as in use:** an agent between two steps has no running request, and stopping the engine drops its session. Agents may override this with `interrupt: true` when the user asked for it.
  - Local access only. The tailnet address gets 403.
  - Checked with the real engine, headless: start, both models, refusals, restart, stop; pi running on maavo was refused when it tried to stop its own engine. Claude Code 2.1.353 and Codex 0.180.0 connect. Not tried: with monitors connected. Waiting for the GPU lock was only tried with a stand-in for the launcher.
  - Not supported: the stateless protocol revision 2026-07-28. Known: a start that waits for the GPU lock can take it between two parts of another job's test batch.
  - Engine code unchanged; in the server code only the text of HTTP status 202 is new. `dashboard` and `server_api` pass.
- **2026-12-24: faster long replies accepted** (`docs/reports/round_2026-12.md`; tasks V1 to V9, each accepted change with an independent review). Goal — cut the cost of a decode round, above all the verify pass.
  - **\[MEASURED\]** Before and after with the server's default sampling, regular model, load at most 2.30: agent sessions 103.43 to 141.04 tok/s with the monitors settings (ms per token -26.52 % [-29.16, -23.87]) and 120.66 to 162.35 headless (-25.73 % [-27.73, -23.72]); long replies 113.14 to 145.84 and 132.86 to 171.06. The abliterated model, monitors settings: 93.67 to 111.27 in agent sessions; it has no shell or fused kernels.
  - **Accepted:** shell kernels for the windows of 2 to 4 tokens (V6), narrower refills and an admission margin (V3), a confidence gate for drafts (V1), a new draft list with rows for the request's own tokens (V7), sampled rounds as one GPU chain (V2), fused hyper-connection phases (V4, the only one that is not bit-exact).
  - **\[DECISION\]** `scripts/serve_env.sh` switches them on for production; the engine's own defaults stay off. Turn one off with `NAME=0 maavo restart`.
  - **Rejected:** block verification (V9), engram prestage, plain launches of the window, lookup drafts, other gate thresholds. **\[OPEN\]** SDMA refills (hung the GPU once; `bench/sdma_litmus` not run, approval required), 56 or 60 workgroups with monitors (needs somebody at the screen), recurrent-state snapshots (V5, stopped without a result), a 4th draft.
  - **The KL gate only ever tested the batched prefill.** `maavo-run --kl-base` sends every chunk through it. A change of the decode kernels needs `--prefill teacher --kl-window 4` for the old and the new kernels: 0.007287 / 98.1681 % before V4, 0.005586 / 98.4270 % after. The older KL entries in this plan say nothing about decode kernels.
  - Corrections found by the audit (V8): M7.18 and M7.19 assumed plain launches in production. M7.7's final table compares int8 against F16 KV, not two F16 runs, and its -0.6 ms at N=4 is not all from the top-k change.
  - The argmax hash at 32K differs between 52 and 60 workgroups, before and after this work; not traced. The table audit (`MAAVO_CACHE_AUDIT=1`) makes refills finish before the next pass, so it cannot find errors of copies that run beside a pass.
  - Not verified: a run with a screen attached.
