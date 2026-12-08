# Qwen4 design decisions and experiment log

## 2. Mission

Build a custom single-stream inference engine targeting 128K context on the RX 7800 XT.

**Primary model:** Qwen4-35B-A3B, using Unsloth's quantized GGUFs, mainly UD-IQ4\_XS and UD-IQ3\_XXS. These official Unsloth quants are the default configuration; uncensored variants are supported but never the default (D13).

### Goals, in priority order

1. **Correctness.** Output must match a trusted reference (llama.cpp on the same GGUF) within defined tolerances. A fast wrong engine is worth nothing.
2. **Single-request decode speed** on the primary model, at 128K context available.
3. **Prefill speed** (long prompts are the normal case for agentic and coding use).
4. **Context of at least 128K** in the default configuration, without crippling speed.
5. **Optional multi-request concurrency** (target: 4 concurrent requests sharing one context pool). Must be switchable and must cost nothing when off.
6. **Broader model compatibility:** same-architecture variants first (Atomic Chat's uncensored Qwen4 and other abliterated or fine-tuned Qwen4-35B-A3B; supported, never the default), then general GGUF models at lower optimization levels.
7. **Vision input (images in, text out)** as an optional module (D12). Text generation is nearly all of the real use, so this goal ranks last and has a hard condition: it must not slow text generation or take VRAM from text-only use in any way.

**Cross-cutting rules**

- **Text speed is protected.** No feature (concurrency, vision, server, compatibility code) may lower text-only single-stream decode or prefill speed, or take VRAM from the expert cache, while that feature is not in use. Each such feature gets an A/B regression check (section 11).

### Non-goals

Multi-GPU, non-AMD hardware, training, a general framework, matching every llama.cpp feature, beating Seppia's absolute numbers (different GPU), and tuning for platforms other than the two in section 3 (other Linux distributions and CPUs should work through standard interfaces but are not optimized or tested).

## 3. Hardware target

Radeon RX 7800 XT, 16 GB of VRAM.

## 4. The model: what the engine must actually run

Qwen4-35B-A3B was released by Alibaba on 2026-12-04 under Apache 2.0. llama.cpp supports it from build b12969 (2026-12-03). \[VERIFIED\]

| Property | Value |
| --- | --- |
| Parameters | 35B total, about 3B active per token, plus about 20B n-gram embedding table and a 2B MTP layer |
| Layout | 40 layers = 10 x (3 x \[Gated DeltaNet then MoE\] + 1 x \[Qwen Sparse Attention then MoE\]) |
| Hidden size | 2048; token vocabulary 248,320 |
| MoE | 256 experts per layer, 8 routed + 1 shared active, expert intermediate size 512 |
| Gated DeltaNet | 32 V heads, 16 QK heads, head dim 128 |
| Qwen Sparse Attention | 16 Q heads, 2 KV heads, head dim 256, RoPE dim 64, an MQA indexer (4 query heads, 1 shared key head, dim 128), attends to a budget of 512 blocks / 2048 tokens |
| Other | Gated residual with 4 branches (rank 256); n-gram embeddings for bi/trigrams at layer 2 (10M entries); 1 trained MTP layer; vision encoder; 1,048,576 native context |
| Sampling (vendor) | Thinking: T=1.0, top\_p=0.95, top\_k=20. Non-thinking: T=0.7, top\_p=0.8, top\_k=20, presence penalty 1.5. Reasoning effort levels: xhigh, high, low, off |

All \[VERIFIED\] from the Unsloth model card and Atomic Chat's guide.

**Why this matters for the design:**

- **Only 10 of 40 layers keep a growing KV cache.** The 30 Gated DeltaNet layers hold a fixed-size state (about 63 MiB total per sequence, per Atomic Chat's llama.cpp measurements). The attention layers cost about 25 KiB per token, so 128K tokens is roughly 3.4 GB at 16-bit KV and about half that at int8. \[VERIFIED figures, halving is an ESTIMATE\] 128K context is therefore cheap; it is the weights that are expensive.
- **Sparse attention bounds decode attention work.** Each decode step reads at most about 2048 tokens of KV per attention layer plus the indexer scan, so decode speed should stay nearly flat as context grows. \[ESTIMATE from the architecture\]
- **About 32B of the 35B parameters are expert weights** (40 x 256 x 3 x 2048 x 512). Per token only 8 of 256 experts per layer are read. \[ESTIMATE, simple arithmetic\]
- **The n-gram table (about 11 GB in the Unsloth IQ4\_XS file) is a lookup, not compute.** Only the rows for the current tokens are read, so it belongs in host RAM or on NVMe, never in VRAM. \[VERIFIED behaviour in Seppia, llama.cpp and Strata\]

### Quantization files

| File | Total size | Notes |
| --- | --- | --- |
| Unsloth UD-IQ4\_XS | 32 GB | about 20 GB weights + about 11 GB n-gram table |
| Unsloth UD-IQ3\_XXS | 28.7 GB | note: the plan's original text said "XSS", the real name is XXS |
| Unsloth UD-IQ2\_XXS | 23.4 GB | the only listed tier whose weights likely fit 16 GB on their own |
| Unsloth MTP files | Q6\_K 1.8 GB, Q8\_0 2.0 GB | MTP is also embedded in every quant; confirm which |

The weight-only size of UD-IQ3\_XXS is not published as a separate number; expect roughly 17 to 18 GB. \[ESTIMATE, read the real tensor sizes from the GGUF header in M1\]

## 5. Reference projects: verified findings and corrections

The original plan described these from memory. Corrected and extended below.

### Seppia (sfumato-ai/seppia), the main inspiration

- Single-binary **C++20 and CUDA** engine, zero Python. Targets Qwen4-35B-A3B and Inkling-2-Mini (plus drop-in fine-tunes). **NVIDIA only.** \[VERIFIED\]
- **Hardware scope is wider than "3090 and 4090 only":** prebuilt for RTX 3090 (sm\_86), RTX 4090 (sm\_89) and Blackwell sm\_120; the design document says 12 to 32 GB NVIDIA GPUs, and it has an explicit **12 GiB and 16 GiB mode** using a per-expert GPU LRU cache. Its headline numbers are on 24 GiB cards. \[VERIFIED\]
- **It is single-stream.** It is not a concurrency engine. \[VERIFIED, DESIGN.md\]
- **DFlash is not Seppia's invention** (z-lab, arXiv:2602.06036). Seppia ships three drafters: native MTP (reads the MTP layer from the GGUF), DFlash2 (a 754 MB block-diffusion drafter published by RadixArk for Qwen4), and DSpark (for Inkling). It also implements 2-bit "SealKV" KV compression for a 1M context, host-RAM streaming of the n-gram table, structured outputs, and OpenAI and Anthropic API endpoints. \[VERIFIED\]
- **Self-reported benchmarks on UD-IQ4\_XS, RTX 3090, vs llama.cpp (also run by the Seppia authors):** plain decode 156.8 vs 101.8 tok/s; 4K prefill 7,976 vs 2,525 tok/s; native MTP 301.6; DFlash2 about 360 average and 606 on code. RTX 4090 reaches 906 tok/s on code with DFlash2. These confirm the claim that a specialized engine beats llama.cpp, with the caveat that they come from the engine's own authors. \[VERIFIED as reported, not independently reproduced\]
- **Most relevant anchor for us, the 16 GiB mode (RTX 3090 with VRAM artificially capped, 128K context):** about 183 to 192 of 256 experts per layer resident, 95 to 98% cache hit rate, plain decode 149 tok/s, DFlash2 471 tok/s. The 12 GiB row (120 to 129 slots per layer, 83 to 91% hit rate) gives 125 tok/s plain and 281 DFlash2. Seppia's own rule of thumb: each extra GiB of KV costs about 15 cached expert slots per layer. \[VERIFIED as reported\]
- **License:** Business Source License 1.1 (free for personal and sub-$1M use, converts to Apache-2.0 after four years), CLA for contributions. **Treat it as a design reference only. Agents must not copy or closely transcribe its code.** \[VERIFIED\]

### Strata (Niko1221/Strata)

- Open source (**MIT**), 44k+ stars, desktop app plus terminal, OpenAI and Anthropic compatible local API. Focus: running large Qwen-family MoE models on ordinary consumer machines using a GPU expert cache, a CPU expert pool and host-RAM streaming. The "MoE on consumer hardware with less VRAM" description is accurate. \[VERIFIED\]
- **Much broader hardware than Seppia, and it already has an AMD HIP backend that lists the RX 7800 XT (gfx1101) as validated by a community maintainer.** Also NVIDIA RTX 20 to 50, Intel Arc, Apple Silicon and Strix Halo. One community report on a 7800 XT (a different, smaller model and an older engine) shows 898 to 953 tok/s prompt and 38 to 44 tok/s decode; this is **not** comparable to our target and is quoted only as proof that the card works. \[VERIFIED\]
- Its AMD documentation is the best available public source of RDNA3 engineering notes (WMMA prompt attention, gated DeltaNet on matrix cores, expert-miss handling, hipBLASLt tuning, Windows pitfalls). **Because it is MIT, agents may study it closely and reuse ideas and, with attribution, code.**
- Seppia's own comparison shows Strata at 231 tok/s (MTP) vs Seppia 302 on an RTX 3090, i.e. Strata is a strong, broader baseline, not a weak one. \[VERIFIED as reported\]

### vLLM, and what "concurrency without dividing the context" means

vLLM uses **continuous batching** (requests join and leave the running batch every step) and **PagedAttention** (KV cache stored in fixed-size blocks drawn from one shared pool through a block table). A request only consumes blocks for tokens it actually has, so four requests share one pool instead of each reserving a full-size window. \[VERIFIED, standard and cited in Seppia's references\]

- vLLM itself is not an option here: Seppia reports it cannot serve this model on 24 GiB. \[VERIFIED as reported\]
- Another engine, OMP NInfer, already ships "concurrency 2 over one shared 131,072-token pool" on an RTX 3090, so shared-pool concurrency on a single consumer GPU is proven. \[VERIFIED\]
- **Qwen4 is unusually friendly to this:** the per-sequence fixed state is about 63 MiB and the pool only grows for 10 attention layers.
- **Honest tension:** batching 4 requests can touch up to 32 distinct experts per layer per step instead of 8, which hurts expert-cache hit rate and weight-read efficiency, and it competes with speculative decoding. That is why it must be optional.

### llama.cpp

The correctness reference and the speed baseline. Supports Qwen4 from b12969. Build both its HIP and Vulkan backends for M0. \[VERIFIED\]

### Atomic Chat's uncensored Qwen4-35B-A3B (corrections to the original plan)

- It exists: `AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF`, an **abliterated** model (refusal direction removed from the weights, no retraining, same architecture and tensor shapes), published 2026-12-04. Their edit also ships as a 107 MB LoRA. \[VERIFIED\]
- **Its quantizations are not the same as Unsloth's.** Atomic uses its own "AD" (Atomic Dynamic) recipes: Q8\_0, AD-Q6\_K, AD-Q5\_K\_M, AD-Q4\_K\_M, **AD-IQ4\_XS (35.43 GB)**, AD-IQ3\_S (31.09 GB), AD-IQ2\_XS (24.23 GB), AD-IQ2\_XXS (23.14 GB). **There is no IQ3\_XXS.** AD-IQ4\_XS is about 3.4 GB larger than UD-IQ4\_XS (its weights are about 21.2 GB and its n-gram table 13.3 GB). \[VERIFIED\]
- **Consequence: the engine must dispatch on the per-tensor quant type found in the GGUF, never on the file's marketing name or a hard-coded Unsloth recipe.** Compatibility with Atomic's files, and with the roughly 70 other abliterated Qwen4 repositories, then comes almost for free as long as every tensor type that appears is implemented.
- Other publishers worth testing for compatibility: OpenUncensored, synthetic0x (Heretic, 20 quants from 20.67 GB), dealignai. Treat repositories you cannot trace with suspicion; placeholder repos with no weights already exist. \[VERIFIED\]

## 6. The central design problem: 16 GB cannot hold the weights

The original plan implied the model fits. It does not, and this is the single biggest difference from Seppia's headline setup (24 GiB).

**Illustrative VRAM budget at 128K context, UD-IQ4\_XS** \[ESTIMATE, to be replaced by measurement in M5\]:

| Item | Size |
| --- | --- |
| Usable VRAM (16 GB minus desktop and driver) | about 15 GB |
| Non-expert weights (GDN, attention, shared experts, routers, output head) | about 3 GB |
| KV at 128K, int8 | about 1.7 GB |
| Workspace and prefill scratch | 0.5 to 1 GB |
| MTP layer and/or DFlash2 drafter (0.75 GB) | 1 to 2 GB |
| **Left for the expert cache** | **about 7 to 8 GB of about 17 GB of experts, i.e. 45 to 50% of experts resident** |

That is close to Seppia's 12 GiB row (83 to 91% hit rate), not its 16 GiB row, unless KV is compressed harder or the quant is smaller. Each GiB freed buys about 15 more expert slots per layer. Per-miss cost at IQ4\_XS is about 1.7 MB per expert; at 10 to 15% misses (30 to 50 per token) that is roughly 50 to 90 MB per token, or 2 to 4 ms over PCIe. **Miss handling is therefore a first-class subsystem**, not an afterthought.

**Host RAM is equally tight.** All experts pinned in RAM (about 17 GB at IQ4\_XS) plus an 11 to 13 GB n-gram table plus OS and desktop exceeds 32 GB if everything is resident. The weight store must be **tiered**: VRAM (hot) then pinned RAM (warm) then memory-mapped NVMe (cold), with the n-gram table served by mmap/page cache. UD-IQ3\_XXS relaxes both constraints and should be the first quant that must work well.

**Speed expectations (hypotheses, not promises)** \[ESTIMATE\]: active weights per token are about 1.6 GB at IQ4\_XS, so the pure bandwidth ceiling is about 390 tok/s at 624 GB/s. Seppia's plain decode reaches roughly 27% of its roofline on a 3090; the same efficiency here would be about 100 tok/s if fully resident, perhaps 70 to 100 with realistic misses. **Targets are expressed as ratios to llama.cpp measured on this machine** (section 9, M0): plain decode at least 1.5x, prefill at least 2.5x (Seppia's measured ratios on its hardware were 1.5x and 3.2x), with MTP and DFlash2 as multipliers on top. Absolute numbers get set after M0.

### Host-side tiers by platform \[ESTIMATE until M5\]

A 1.7 MB expert over PCIe 4.0 x16 from pinned RAM takes roughly 70 microseconds at the practical 25 GB/s. From a 990 Pro at its rated sequential speed it takes roughly 250 microseconds, and more on a lesser drive. An NVMe miss therefore costs at least 3 to 4 times a RAM miss, and at the 30 to 50 misses per token above (50 to 90 MB per token, so 7 to 13 ms at about 7 GB/s) NVMe cannot serve the per-token path on either machine. Consequences:

- **Expert warm tier in pinned RAM on both machines** for UD-IQ4\_XS (about 17 GB). NVMe holds the files and the n-gram table, not routine expert traffic. UD-IQ3\_XXS leaves more headroom and remains the first quant that must work well.
- **N-gram table (about 11 to 13 GB) via mmap and page cache.** Only the hot rows stay resident in 32 GB. The lookup for a token is needed at layer 2, so it can be issued as soon as the token is known and overlapped with layers 0 and 1, and issued ahead of time wherever tokens are known in advance (prefill, verify windows). A cold row is one random NVMe read, so **latency** matters more than bandwidth and the Windows target's slower drive costs more on cold rows. Measure in M5.
- **Linux reference system (DDR5, 990 Pro, CachyOS):** the most headroom. First target for all tuning.
- **Windows target (DDR4, slower NVMe, Windows 11):** tightest host budget. Pinning 17 GB or more on Windows must be tested in M0 (limits and desktop responsiveness); fallback is to pin only the hottest experts. Slot counts, CPU/GPU miss split and prefetch depth are tuned separately for this machine.

## 7. Architecture decisions

**D1. Language and stack \[DECISION\].** C++20, HIP C++ device code compiled offline to code objects for gfx1101, single binary, no Python at runtime. Python is allowed for offline tooling, test harnesses and benchmark analysis only. Two platform builds come from one codebase: Linux (CachyOS, ROCm) and Windows 11 (HIP SDK), see D11.

**D2. What "bare metal" means here \[DECISION, confirmed 2026-12-08\].** Seppia's "bare metal" means no frameworks and hand-written kernels, not bypassing the driver. The maintainer's rule is stricter: **maximum speed is the goal, so if lower-level driver work gives a significant speedup, it gets done.** We keep Seppia's three tiers, but all three are now live options decided by measurement, not excluded by default:

- **Tier A (baseline, start here):** HIP runtime for memory and launches, all kernels our own. No rocBLAS, hipBLASLt, MIOpen, or other library in the hot path (a library may be used as a correctness cross-check and as a temporary stopgap with a ticket to remove it). Includes HIP graphs and persistent or fused kernels to cut dispatch overhead.
- **Tier B (promoted; feasibility spike in M0, go/no-go in M3 and M4):** drive the HSA runtime directly: own code-object loading, AQL packet dispatch with pre-recorded command replay, dedicated compute and SDMA queues, CU masking so miss handling and compute overlap. **Linux only as far as we know**; the HIP SDK for Windows may not expose an HSA runtime, to be verified in M0. \[OPEN, ESTIMATE\]
- **Tier C (promoted from "not planned" to gated research, Linux only):** raw amdgpu KFD/DRM interfaces (user-mode queues and doorbells, direct memory mapping and DMA control). Enters development only after a prototype on the Linux reference system shows a significant gain. On Windows the equivalent would be undocumented WDDM user-mode interfaces, which we do not pursue unless a documented route and a measured large win both exist.
- **Significance threshold \[DECISION, proposed, under review\]:** a driver-level technique is adopted if it improves end-to-end decode or prefill on the primary model by at least 5% at equal correctness, or removes a measured stall (for example in the miss path) that no Tier A technique can. Every adoption keeps a tested Tier A fallback so a driver or kernel update cannot brick the engine; the fallback is an explicit, logged mode, never silent (rule 7 in section 10).
- **Candidate driver-level wins to test, in rough priority** \[ESTIMATE, none measured yet\]: (1) dispatch overhead: a decode token is several hundred kernel launches and, at several hundred tokens per second, each token has only a few milliseconds, so per-dispatch gaps of a few microseconds are a visible fraction; (2) overlapping expert-miss copies with compute on a separate DMA queue; (3) letting kernels read rare misses straight from mapped pinned host memory instead of waiting for a copy; (4) holding GPU memory and core clocks steady during decode, since decode is bandwidth-bound (Linux sysfs power-management controls; Windows needs vendor interfaces); (5) direct NVMe-to-GPU transfers, a long shot with no known support on consumer AMD cards.
- **Windows reality check:** zero compromises for the Windows target means nothing that Windows allows is left unused, not identical code. If Windows forbids Tier B and C, the Windows build stops at Tier A plus graphs and persistent kernels, and its speed ratio against llama.cpp on Windows is reported honestly.

**D3. Loader \[DECISION\].** Own GGUF v3 parser: multi-shard files, mmap, per-tensor type table, own tokenizer and chat-template handling matching llama.cpp's behaviour for Qwen4. Kernel dispatch is keyed by (tensor quant type, shape). Unknown type means a clear error, never a silent fallback. Vision weights (a separate projector or encoder GGUF, to be confirmed in M1) are parsed by the same loader but only opened when vision is used (D12).

**D4. Kernels \[DECISION\].** Specialized, shape-fixed kernels for the primary model first. Needed: quantized matvec/matmul for IQ4\_XS, IQ3\_XXS, IQ2\_XXS and the K-quants and Q8\_0 that appear in UD and AD files; grouped MoE expert GEMV for decode and grouped GEMM for prefill; Gated DeltaNet recurrence (token-by-token for decode, chunked on WMMA for prefill); Qwen Sparse Attention including the indexer and top-k; gated residual; RMSNorm, router, sampling (including the top-k/top-p/penalties Qwen requires) on GPU. Use dot4 for decode and WMMA for prefill. Each kernel ships with a standalone test against a CPU reference and a microbenchmark with a roofline estimate. **CPU-side kernels exist in two variants selected at startup by detected ISA:** AVX-512 (VNNI, BF16) for Zen 4 and AVX2/AVX-VNNI for Raptor Lake. The GPU kernels are shared because both machines use gfx1101. Vision-encoder kernels belong to D12 and live in separate files.

**D5. Memory manager \[DECISION\].** One VRAM arena allocated at start (no allocator calls in the decode loop). A per-layer GPU expert slot cache with on-GPU LRU admission and slot remapping, so a decode step does not need a CPU round trip when it hits. Miss path: fetch over PCIe from pinned RAM, or compute on the CPU for the miss (Strata found the CPU lane can win on some AMD cards, so make the split tunable and measure). Tiered cold storage as in section 6. Prefill must be able to use a different residency policy than decode. Tier budgets are computed per machine at startup from `doctor` measurements, not hard-coded (section 3 and the section 6 per-machine notes). The CPU compute lane uses the machine's own CPU kernels. Async NVMe I/O and pinned-memory handling go through the platform layer (D11).

**D6. KV and state \[DECISION\].** Paged KV from day one (block table, shared pool) even in single-request mode, so concurrency later is a scheduler change, not a rewrite. int8 KV first. Lower-bit KV (Seppia-style) only as a later experiment gated by a quality metric. Gated DeltaNet state kept per sequence in a slot table. Prefix caching and disk parking of KV are later options.

**D7. Speculative decoding \[DECISION, updated on 2026-12-08\].** **DFlash2 is the priority drafter if it gives better speeds** (it does on Seppia's RTX 3090 numbers: about 360 tok/s average and 606 on code, versus 301.6 for native MTP; self-reported). Whether it does on our hardware is settled by measurement during development, on both machines. Plan:

- Build the **drafter-agnostic machinery first**: verify windows, exact output distribution (rejection sampling) and rollback of Gated DeltaNet state on rejection, which is the hard part on a recurrent model. Design the decode loop around verify windows from the start.
- Put DFlash2 (the 754 MB RadixArk block-diffusion drafter for Qwen4) first in line behind that machinery, and native MTP (reads the MTP layer from the GGUF, no extra download) second as the fallback and cross-check. MTP may be brought up first purely as a cheap way to validate the verify and rollback machinery, if the orchestrator judges that lower risk; this is a schedule choice, not a speed choice.
- **Default drafter = whichever gives the highest net tok/s in M7 measurements** per task type (chat, code, math) on each machine, with DFlash2 expected to win. Reserve its 0.75 GB in the section 6 budgets from the start.
- **Costs to measure:** the drafter's VRAM comes out of the expert cache (about 11 slots per layer by Seppia's 15-per-GiB rule), and a verify window touches more distinct experts than a single token, which raises miss pressure. Seppia's 16 GiB-mode result (149 plain versus 471 with DFlash2) suggests the net is strongly positive; we confirm it on our machines.
- DFlash drafters are conditioned on hidden features of the target model \[ESTIMATE, confirm in arXiv:2602.06036\], so the target forward pass must be able to expose them at no cost when no drafter is active (text-path protection rule).

**D8. Scheduler and concurrency \[DECISION\].** A scheduler interface with a C=1 fast path that has zero batching overhead. C>1 (target 4) is a separate mode enabled by a flag, sharing one KV pool measured in total tokens. Must be benchmarked against C=1 and must never lower C=1 speed.

**D9. Server \[DECISION\].** Built-in HTTP server with OpenAI-compatible `/v1/chat/completions` and an Anthropic-compatible `/v1/messages`, streaming, a small chat UI, API key option, structured output later. Written after the core is correct. When vision is enabled (D12) it accepts OpenAI-style image content parts. Model selection is explicit (D13).

**D10. Engineering hygiene \[DECISION\].** CMake, CI-style local test script, a `doctor` command that prints GPU, driver, VRAM, PCIe speed and RAM, deterministic seeds, every benchmark result stored with the git commit, driver version, power limit, clocks and exact command. The `doctor` command also records CPU model and ISA flags (AVX-512 or not), core topology (P and E cores), RAM type, speed and channel count, NVMe model and PCIe link speed with measured sequential and random read throughput and latency, OS and driver versions, and whether the GPU drives a display. Every benchmark is stored with the machine profile it ran on.

**D11. Two platforms, one codebase \[DECISION\].** A thin platform layer has two implementations: Linux (Linux reference system) and Windows 11 (Windows target). Everything that can be shared is shared (GGUF parser, tokenizer, scheduler, server, sampling, GPU kernels for gfx1101, test suite). Everything that differs gets its own version behind the platform interface instead of `#ifdef`s scattered through the code. Items that need two versions:

- GPU runtime binding and the driver-level layer from D2 (ROCm HIP/HSA/KFD on Linux; HIP SDK on Windows).
- CPU kernels (AVX-512 for the 7600X; AVX2/AVX-VNNI with P-core pinning for the 14700K).
- Host memory: pinned-memory strategy and limits, memory mapping, async NVMe reads (io_uring or equivalent on Linux, overlapped unbuffered I/O on Windows), and tier budgets.
- Clock and power control and monitoring, build presets and packaging.
- Tuning tables (cache slots, CPU/GPU miss split, chunk sizes, prefetch depth), stored per machine profile and chosen by `doctor`.

Process: development and optimization lead on Linux (Linux reference system, M0 to M5), but Windows builds and passes the parity suite from M2 on, and every milestone from M3 on logs results for both machines. Windows-specific performance work runs as separate parallel tasks. If the Windows target is not directly available to us, benchmark scripts are packaged so its maintainer can run them and return the logs \[OPEN\].

**D12. Vision input \[DECISION\].** In scope as an optional module, built last (M10) and held to one hard rule: **text-only generation must not get slower or lose VRAM because vision exists.** Design:

- Separate module and kernels; the text path contains no vision branches.
- Encoder weights are not loaded at startup. They are opened from the projector GGUF and staged on the first image. The encoder runs on the GPU in the prefill scratch arena, temporarily evicting expert-cache slots if it needs more room and refilling them afterwards, so only turns that contain an image pay for it.
- Image tokens enter the paged KV like text tokens and count toward the context window. Position handling for image tokens follows the llama.cpp reference for Qwen4 (confirm in M1 and M10).
- Acceptance includes an A/B benchmark: text-only decode and prefill with the module built in versus compiled out, equal within run-to-run noise (proposed limit 1%), with an identical VRAM budget when no image is present.
- Encoder architecture and size are \[OPEN\] until read from the files in M1.

**D13. Model defaults \[DECISION\].** The default configuration targets the official Unsloth Qwen4-35B-A3B quants (UD-IQ3\_XXS first, then UD-IQ4\_XS), selected explicitly in config. Uncensored (abliterated) variants are supported by passing their file explicitly and are **never the default and never auto-selected**; per the maintainer they can be less capable than the regular model. Because they share the architecture and tensor shapes, similar speeds are expected, with one honest caveat: Atomic's AD files are larger than the Unsloth files at comparable tier names (AD-IQ4\_XS is about 3.4 GB bigger than UD-IQ4\_XS, and its n-gram table about 2.3 GB bigger), so on 16 GB VRAM and 32 GB RAM they get a slightly smaller expert cache and more host-RAM pressure. Compare files of equal size and report the gap (M11). An idea to evaluate later, not a commitment: requantize an abliterated model with an Unsloth-style recipe in offline tooling so file sizes match the UD files.

## 8. Licensing rules for agents

- Seppia (BUSL-1.1): read the documentation and benchmarks for ideas; **do not copy code**. Re-derive algorithms from the cited papers and our own profiling.
- Strata (MIT): code may be studied and reused with attribution and the license notice preserved.
- llama.cpp (MIT): usable as a reference; its GGUF layouts and quantization formats are the specification we implement.
- Model weights keep their own licenses (Apache 2.0 for Qwen4 and the abliterated derivatives).

## 9. Roadmap and exit criteria

Each milestone ends with written results, not a claim of completion.

| # | Milestone | Exit criteria |
| --- | --- | --- |
| M0 | **Baselines and facts** | Confirm hardware facts on the Linux reference system first (`rocminfo`, PCIe bandwidth, real VRAM, RAM and NVMe throughput) and on the Windows target as soon as it is reachable (D11). Run llama.cpp (HIP and Vulkan) and Strata on the same GGUFs (UD-IQ4\_XS and UD-IQ3\_XXS, 128K context) on each machine. Record decode, prefill, VRAM and RAM use, plus reference logits for a fixed prompt set. **Driver-level spike (Linux first):** measure kernel dispatch overhead, HIP graph replay and direct HSA/AQL dispatch on a stub decode loop, and check what the HIP SDK on Windows exposes. Set numeric targets as ratios, per machine. |
| M1 | **Loader and tokenizer** | Parse all target GGUFs (Unsloth and Atomic), list every tensor type and size, tokenizer and chat template output identical to llama.cpp on a test corpus. |
| M2 | **Correct forward pass** | CPU reference and a simple (slow) GPU path. Per-layer outputs and final logits match llama.cpp within tolerance (top-1 agreement and KL on held-out text). Fully resident small configuration first. |
| M3 | **Fast decode, everything resident** | Optimized kernels, graph-style replay, roofline report per kernel. Use the smallest quant that fits entirely (UD-IQ2\_XXS) to isolate kernel speed from caching. **Tier B go/no-go for decode recorded with measurements against the D2 threshold; Windows decode ratio reported separately.** |
| M4 | **Fast prefill** | Chunked GDN and attention on WMMA, grouped expert GEMM, long-prompt (32K to 128K) throughput measured. Tier B/C go/no-go for prefill and for the miss path recorded against the D2 threshold. |
| M5 | **Tiered expert cache for UD-IQ4\_XS and UD-IQ3\_XXS** | Tiered store, on-GPU LRU, miss path, RAM budget respected on 32 GB with desktop running, **separately tuned and measured for each machine (DDR5 plus 990 Pro on Linux; DDR4 plus the slower NVMe on Windows 11)**. Hit rates and per-miss cost measured and compared with the section 6 estimates. |
| M6 | **128K context in default config** | Paged int8 KV, sparse-attention indexer, needle-style recall tests at 32K, 64K, 128K, decode speed vs depth curve. |
| M7 | **Speculative decoding (DFlash2 priority)** | Shared verify-window machinery with exact rejection sampling and Gated DeltaNet rollback, then DFlash2, then native MTP. Head-to-head per task type (chat, code, math) on each machine; default drafter is the highest net tok/s. Exactness tests, acceptance rate and net speedup reported. |
| M8 | **Server and tooling** | OpenAI/Anthropic endpoints, streaming, thinking-effort control, works with a real coding agent end to end. |
| M9 | **Optional concurrency** | C=4 on a shared pool at 128K total. Report C=1 vs C=4 aggregate and per-request speed. C=1 unchanged when the mode is off. |
| M10 | **Vision input** | Image preprocessing, encoder and projector validated against llama.cpp (embedding and output parity on a small image set), image tokens in the paged KV. Text-only decode, prefill and VRAM unchanged within noise with the module built in versus out (D12). Starts only after M8. |
| M11 | **Compatibility** | Atomic and other abliterated Qwen4 GGUFs pass the M2 correctness suite, with a speed table against equal-size Unsloth files (D13). Then a second MoE or dense architecture via a family plug-in, accepted at lower optimization. |

M3 to M5 are where most of the schedule risk lives. Do not start M7 before M5 is stable, and do not start M9 before M7 is. Vision (M10) starts only after the server (M8) works. Windows parity is checked at every milestone from M2 on (D11).

## 11. Validation and benchmarking protocol

- **Parity:** fixed corpus of text, code and multilingual windows; compare to llama.cpp logits using top-1 match and mean KL. Seppia and Atomic Chat both use this style of reporting, so results are comparable in spirit.
- **Speed:** decode at short context and at 32K, 64K, 128K depth; cold prefill at 4K, 16K, 32K, 128K with no prefix cache; separate chat, code and math prompt sets because drafter speedups vary 2x between them; report medians of repeated runs with the GPU at a fixed power limit.
- **Resource use:** peak VRAM, peak and resident RAM, PCIe traffic per token, expert-cache hit rate per layer.
- **Long context:** needle-in-haystack at several depths and a multi-turn agentic replay.
- **Compatibility:** each supported GGUF runs the same parity suite.
- **Per machine:** all speed, resource and parity results are recorded per machine profile (main, second), with ratios against llama.cpp measured on that same machine.
- **Regression A/B:** text-only decode and prefill with concurrency off and vision compiled out versus built in must match within noise.
- **Drafter comparison:** DFlash2 versus MTP versus plain, per task type and per machine; the default drafter is the one with the highest net tok/s.
- **Host tiers:** NVMe sequential and random read throughput and latency, RAM bandwidth and pinned-memory limits, measured by `doctor` on each machine.

## 12. Risks and open questions

**Risks**

1. 16 GB plus 32 GB RAM may make IQ4\_XS expert streaming slower than hoped. Mitigation: UD-IQ3\_XXS first, measure miss costs early (M0, M5).
2. ROCm/HIP maturity on gfx1101: driver bugs, Windows-specific issues and library gaps. Strata's AMD notes document several. Mitigation: pin versions, keep a reproducible environment.
3. Rolling back Gated DeltaNet state during speculative decoding is intricate. Mitigation: design for it from M2.
4. Qwen4 is four days old: llama.cpp and Unsloth files are still being revised, and the Unsloth benchmark section says results are being finalized. Mitigation: pin exact file revisions and llama.cpp commit for reference logits.
5. Seppia, Strata and Atomic Chat numbers are self-reported by interested parties.
6. **Windows may cap below Linux:** the HIP SDK on Windows may not offer the HSA or driver access that Tier B and C need, so the Windows target's build may trail the main build. Mitigation: verify in M0, use graphs and persistent kernels, report honestly.
7. **The Windows target's host is tighter:** DDR4 and Windows 11 overhead leave less headroom for the pinned-RAM tier and the n-gram page cache at IQ4\_XS, and the slower NVMe punishes cold n-gram reads. Mitigation: UD-IQ3\_XXS first, per-machine tier budgets, measure in M5.
8. **Hybrid-core CPU on the i7-14700K:** E-cores and OS scheduling can add jitter to the CPU compute lane. Mitigation: pin to P-cores and measure whether the CPU lane helps at all on this machine.
9. **Vision can contend for VRAM:** the encoder needs memory the expert cache is using. Mitigation: on-demand load with temporary eviction, the regression A/B, vision built last (D12).
10. **Driver-level work is fragile:** ROCm, kernel and driver updates (CachyOS is a rolling release) can break Tier B and C code. Mitigation: pin versions and keep the tested Tier A fallback.

## 13. Sources (accessed 2026-12-08)

- Seppia: github.com/sfumato-ai/seppia (README, DESIGN.md)
- Strata: github.com/Niko1221/Strata and docs/AMD\_HIP.md
- Qwen4-35B-A3B model card and GGUF sizes: huggingface.co/unsloth/Qwen4-35B-A3B-GGUF
- Atomic Chat guide, 2026-12-04: atomic.chat/blog/guides/how-to-run-qwen-4-35b-uncensored-locally; repo huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF
- DFlash: arXiv:2602.06036, github.com/z-lab/dflash; Qwen4 drafter huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2
- OMP NInfer v0.16.0 release notes: github.com/alphastorm/omp-ninfer/releases/tag/v0.16.0
- llama.cpp release b12969: github.com/ggml-org/llama.cpp
- Revision 2 note: the 7600X, i7-14700K and 990 Pro specifications in section 3, and the DDR4/DDR5, PCIe and NVMe timing figures in section 6, come from general knowledge of vendor specifications and were not re-checked against primary sources in this revision. `doctor` and the M0 measurements replace them. Claims about driver-level options on Windows (D2) are unverified and are tested in M0.
