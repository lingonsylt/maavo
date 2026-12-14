# Task M4.1 report: expert cache and miss lane inside the window kernel

Status: **partly done, stopped on a hardware fault.** The cache, the miss lane, the epoch scheme and the IQ3_XXS code path are built, the parity gate on UD-IQ4_XS is met, the miss-lane exactness tests pass on the build before the last change, and the cache was found to need shader-kernel copies instead of DMA copies (section 3.4). **The measurement campaign (item 5) was not run:** the GPU became unusable (section 8) and cannot be reset without root. Nothing in section 6 is measured; the script that produces it is ready (`scripts/bench/m41_run.sh`). Nothing committed; `docs/archive/MASTER_PLAN.md` and `src/platform/windows` untouched.

Every number below comes from a log that exists in the repository or in this session; what was not measured is marked "not measured".

## 1. What was built

| piece | where | notes |
|---|---|---|
| expert cache controller | `src/engine/expert_cache.{h,cpp}` (new) | slot table, LFU with decay, policy thread, operation state machine, epoch scheme, statistics |
| cache maintenance kernels | `src/kernels/hip/cache_ops.hip` (new code object) | `cache_copy` (slot fill), `cache_set_entry` (table write); used instead of `hipMemcpyAsync` (section 3.4) |
| engine integration | `src/engine/engine.{h,cpp}` | `ExpertMode::Cache`, `EngineOptions::{cache_slots, cache_reserve_mib, cache_halflife, cache_profile, cache_thread, cache_dma}`, `EngineStats::{vram_cache_bytes, cache_slots, vram_free_before_cache}`, `cache_stats / cache_reset_stats / cache_sync`; expert-major pinned store; arena sizing from free VRAM |
| routing log | `window_params.h` (`kLogLayers`, `PGlobalW::route_log`), `window_common.h` (`moe_top8` logs the 8 ids), `decode_window.hip`, `decode_mtp.hip` | the kernels log the top-8 expert ids of every (token, layer) into a device buffer; the host copies it after the pass |
| IQ3_S | `gemv_common.h` (`PolIQ3_S`), `gemv_v2.h` (`V2<PolIQ3_S>`), `iq_lds_init.h`, `gemv_iq3_s.hip`, `src/core/quant/dequant.cpp` (`deq_iq3_s`), `iq_tables*`, generator scripts, fixtures | needed by UD-IQ3_XXS (its down experts of layers 0..23 and its gate/up experts of layers 32..39) |
| IQ3_XXS window kernel | `decode_window_iq3.hip` (new code object) | `decode_window.hip` compiled with `M41_IQ3`: MoE kinds 0 (IQ4_XS/IQ4_XS/Q4_K), 5 (IQ3_XXS/IQ3_XXS/IQ3_S), 6 (IQ3_S/IQ3_S/IQ4_XS). The default code object keeps kinds 0..4 and its instruction stream (the `#else` branch is the old text). The engine picks the module from the layer kinds and throws if a file mixes the two sets |
| per-op path | `gpu/moe.{h,cpp}`, `moe_gemv.hip`, `gpu/gemv.{h,cpp}` | `MoeKind::IQ3XXS_IQ3S`, `IQ3S_IQ4XS`, `WType::IQ3_S`, so the ops path and the unit tests cover the new types. The M3.2 persistent kernel throws "unsupported" for kinds >= 5 |
| tool | `src/tools/run/main.cpp` | `--experts cache --cache-slots N --cache-reserve MiB --cache-profile FILE --cache-halflife H --no-cache-thread --cache-dma`; cache counters printed after the plain runs and after every speculative configuration (timed runs only); per-round latency percentiles of the speculative loop |
| spec loop | `src/engine/spec.{h,cpp}` | `SpecStats::round_ms`; a draft token outside the vocabulary now throws with its position instead of failing later in `eval_window` |
| tests | `tests/test_gpu_cache.cpp` (ctest `gpu_cache`), `test_gpu_gemv.cpp` (`gemv_synthetic_iq3_s`), `test_gpu_moe.cpp` (`moe_real_experts_iq3_xxs`), `test_dequant.cpp` (`dequant_iq3_s_matches_gguf_py`) | section 5 |
| scripts | `scripts/bench/m41_run.sh` | the measurement run for one file, with free-RAM sampling |

Prefetch from routing prediction ("if time allows") is **not built**. Reason: the predictor of M2.3 needs the router logits of layer L+1 before layer L+1 starts, i.e. several extra barrier phases per layer inside the persistent kernel; the whole benefit is bounded by the miss cost (about 1.06 misses per token at 200 slots on UD-IQ4_XS, 63 us each, about 1.3 % of a token). The phases would cost more than that.

## 2. Memory layout and numbers

**Pinned host store.** One `hipHostMalloc` block per layer, expert-major: record x = gate_x | up_x | down_x, each part 256-byte aligned, `stride` bytes per expert, 256 records. Built by 8 threads. The device sees it through `hipHostGetDevicePointer` (zero copy). UD-IQ4_XS: stride 1,703,936 B (1.625 MiB), 40 layers x 256 x stride = **16,640 MiB pinned** (engine log of the KL run: "pinned host 16640 MiB"); the MTP block (Q5_K x 3) is added with `--spec`.

**VRAM arena.** One `hipMalloc` of `slots x (sum of the strides of all layers)` bytes; layer l owns `slots x stride_l` bytes at its offset. Slots per layer S = min(256, (free VRAM after everything else - reserve) / sum of strides), `--cache-reserve` default 512 MiB. UD-IQ4_XS KL run (no MTP): free VRAM before the arena 13,568 MiB, reserve 512 MiB, **S = 200, arena 13,000 MiB** (78.1 % of the experts resident); dense 2,016 MiB, state 409 MiB, scratch 3 MiB, max_ctx 4096. The display uses about 180 MiB at this moment (`mem_info_vram_used` 183,136,256 B with nothing running). With `--spec` the MTP block (about 770 MiB at V = 32768, M5.2) comes out of the same budget: S is not measured for that configuration.

**UD-IQ3_XXS (computed from the tensor sizes of `maavo-inspect`, not measured at run time):** stride 1,253,376 B (layers 0..23), 1,703,936 B (24..31), 1,458,176 B (32..39); sum over the 40 layers 55,377,920 B = 52.8 MiB per slot of all layers; pinned store of the trunk 13,520 MiB; MTP block (Q4_K x 3) stride 1,769,472 B, 432 MiB.

**Device table.** `PExpert{gate, up, down}[256]` per layer (24 B per entry, 6 KiB per layer), 41 tables in one allocation. Entry = pointer into the arena (hit) or into the pinned store (miss).

**Host RAM (pinning check).** Before the engine: `free -m` 31,158 MiB total, 3,437 MiB used, 22,793 MiB free, 27,721 MiB available (taken before a cache-test run, no engine open). While the KL run held the 16.6 GB pinned store and mapped the 11 GB engram: `free -g` total 30, used 20, free 5, shared 16, buff/cache 21, **available 9 GiB**. The limit of the task (4 GiB available) was never reached. The new run script samples `free -m` every 5 s to `free_samples.txt`; it was not run.

## 3. Cache design

### 3.1 Kernel side

The MoE phases index the layer table with the expert id: `experts[id].{gate, up, down}`. Nothing else changed in the GEMV code, so a hit reads a slot in VRAM and a miss reads the pinned store over PCIe in the same instruction stream (the miss lane is the pointer value). The window and MTP kernels never wait for the cache.

### 3.2 Policy (host, one thread, off the critical path)

- Score per (layer, expert): LFU with exponential decay, half-life 125 tokens (M2.3's winner). On every routing record `score[x] += w`, `w *= 2^(1/halflife)` per record of the layer, renormalised when w exceeds 1e30. Seed score = p x halflife / ln 2 from the M2.3 usage profile (`bench/results/m2.3/expert_profile_iq4xs.bin`), so the seeded slots start at their steady-state scores; the arena is filled with the profile's top-S experts of every layer before the first token (13,000 MiB in 538 ms).
- After every pass the decode thread hands the routing records (block, 8 ids) to the policy thread. A selected expert that is not resident is a candidate; candidates are taken in descending score; a candidate is admitted only when its score is above the lowest score of a non-busy resident expert (otherwise `rejected`). A free slot is used first. At most `max_inflight` (64) operations run at once; further candidates are `dropped` (they come back with the next selection).
- Profile for UD-IQ3_XXS: the UD-IQ4_XS profile is reused as a warm start (same base model); this is untested and only affects the first tokens. A profile measured on the IQ3_XXS file would be better (proposal 3).

### 3.3 Operation state machine (one operation moves one expert into one slot)

`Demote -> EpochWait -> Fill -> Promote`, each stage waits for an event on the cache's own stream; the policy thread polls the events and keeps up to 64 operations in flight.

1. **Demote** (only when a victim is evicted): write the victim's table entry to point back at its pinned host record, record an event.
2. **EpochWait**: when the write has completed, record `retire = launch_seq`; continue when `pass_done >= retire`.
3. **Fill**: copy the new expert's record from the pinned store into the slot, event.
4. **Promote**: write the new expert's table entry to point at the slot, event; then the policy marks it resident.

### 3.4 Publication and epoch scheme

Two counters, both written only by the decode thread: `launch_seq` is incremented **before** every launch of a kernel that reads experts (`pass_begin`), `pass_done` is set to `launch_seq` **after** that launch's stream synchronisation (`pass_end`). Passes are strictly sequential, so a pass numbered n runs between `pass_begin` n and `pass_end` n.

- Host store and slots hold identical bytes for a resident expert, and the host store is never written. So a table entry may point at either place at any time: a kernel that reads an old entry (host) or a new entry (slot) or even a torn entry (gate from one, up from the other) reads correct bytes.
- The only dangerous event is **reusing a slot** while some running pass may still hold the old pointer to it. Demote first moves the old expert's entry back to the host record and waits for that write to complete; every pass launched afterwards (number > retire) starts after the write and sees the host pointer. A pass numbered <= retire may have started before the write and still read the slot, so the slot is overwritten only after `pass_done >= retire`, i.e. after all such passes finished. `launch_seq` is read after the demote write completed, so a pass that has incremented the counter but not yet started is also covered (conservative).
- A promote happens only after the fill completed (event), so a pass never sees a slot pointer for an unfinished fill.
- The residency bitmap that classifies hits and misses in the statistics is a snapshot taken at `pass_begin`; it is the policy's view, which can differ slightly from what the kernel saw (an entry changed during the pass). The counters are therefore approximate at the level of a few selections per thousand; they do not influence the results.

**Coherence finding (the reason for `cache_ops.hip`).** The first version copied slots and table entries with `hipMemcpyAsync` (DMA engine). It passed the forced-tiny-cache exactness test five times, but the speculative exactness test failed in 3 of 6 runs (and an earlier 2 of 3), with wrong tokens, token ids outside the vocabulary, and GPU page faults in the kernel log at host virtual addresses (section 8). The table entries and slot lines are read by the kernels from the GPU's L2; a DMA write does not update or invalidate a line that is already in L2, so a later pass can read a stale table entry (a pointer to a slot that was reused, or to the host memory of an engine that no longer exists) or a stale slot line. With `HSA_ENABLE_SDMA=0` (copies by blit shaders) 0 of 3 runs failed. The fix is to do the cache maintenance with small shader kernels (`cache_copy`, `cache_set_entry`) on the cache stream, so every write goes through L2: **0 of 6 runs failed** (`cache_spec_exact`, 410 rounds each, 3 prompts x 4 configurations). The DMA path stays available as `--cache-dma` / `EngineOptions::cache_dma` / `MAAVO_CACHE_DMA=1` in the test, for the A/B only. This is an inference from the A/B results and the page-fault addresses; no counter proves the L2 mechanism, and the test count is small (6 + 6 + 3 runs).

Cost of the shader copies: a fill kernel reads the record over PCIe and writes VRAM, so it competes with the zero-copy misses for the link; the kernel may also wait for CUs while the persistent kernel runs (an operation stage then takes up to one pass). Not measured.

## 4. Parity (UD-IQ4_XS, 10 chunks, `bench/results/m4.1/kl_iq4xs_cache.{log,json}`)

Window kernel, experts cache with 200 slots per layer seeded from the M2.3 profile, policy thread on, n_ctx 4096, scored positions 2048..4094 of chunks 0..9 against `bench/results/m2.3/ref-f32/base.kld`. This run used the DMA copies (the shader-copy build was not rerun for KL, section 8).

| | mean KL | top-1 | positions |
|---|---|---|---|
| gate | <= 0.021615 | >= 96.590 % | |
| **M4.1 cache** | **0.007618** | **98.2071 %** | 20,470 |
| M2.4 per-op path | 0.007618 | 98.2071 % | |

The result equals M2.4's to the printed digits (median 0.000041, p99 0.147316, p99.9 0.614626, max 2.993118): the cache and the miss lane did not change the arithmetic. During this run: trunk selections 13,104,000, **hit 99.668 %, 1.062 misses per token** (predicted by M2.3 at 180 slots: about 2); distinct (pass, layer, expert) triples 13,060,514 hit and 43,486 miss (1.062 per pass); PCIe zero-copy reads 70,664.8 MiB (1,767 KiB per pass), VRAM expert reads 21,223,335 MiB; refills 41,319 (67,143 MiB), evictions 41,319, table writes 82,638, rejected 69, dropped 537 (max_inflight was 24 then; now 64); refill operations 41,319, mean 2.75 ms, max 923.13 ms; epoch wait 78,874 ms in total (policy thread idle time, not decode time). Teacher-forced speed 74..83 tok/s (this tool copies logits every token; it is not a decode speed).

The log line for every chunk is in the file; chunks 6 and 7 are the worst (0.0253 and 0.0176), as in M2.4.

## 5. Exactness tests

| test | what | result |
|---|---|---|
| `dequant_iq3_s_matches_gguf_py` | CPU IQ3_S dequantizer against gguf-py fixtures (24 blocks) | passes; existing fixtures byte-identical (md5) |
| `gemv_synthetic_iq3_s` | GPU IQ3_S GEMV against the CPU reference, N = 1..8, 9 configurations | passes: rel_l2 2.8e-05 .. 3.0e-05 |
| `moe_real_experts_iq3_xxs` | per-op MoE kinds IQ3XXS_IQ3S (blk 0, 23), IQ4XS_Q4K (blk 24), IQ3S_IQ4XS (blk 32, 39) on the real UD-IQ3_XXS experts, N = 1, 4 | passes: rel_l2 4.6e-05 .. 5.5e-05 (limit 5e-4) |
| `cache_miss_lane_bit_exact` | UD-IQ2_XXS, 6 slots per layer, no profile (slots start empty and churn): 21 prompt tokens + 24 greedy single-token passes + one 4-token window pass, logits compared bit for bit with the all-resident engine (6,952,960 logits) | **passes on the DMA build** in policy-thread mode (hit 15.3 %, 17,882 misses, 808 refills, 568 evictions, 1,376 table writes) and manual mode (hit 18.6 %, 17,188 misses, 849 refills), 0 logits and 0 ids differ. With the MTP block loaded the thread variant failed 4 times before the shader copies (token id outside the vocabulary / mismatch; the manual variant and, once, the thread variant passed). **Not rerun on the final shader-copy build** (section 8) |
| `cache_spec_exact` | cache of 8 slots with the MTP draft: plain greedy against k = 2, 3 and adaptive speculation on 3 prompts, 96 tokens | **passes 6 of 6 runs on the shader-copy build** (410 rounds, 748,816 selections, about 525,900 misses, about 6,720 refills per run); with DMA copies 3 of 6 runs fail (and the DMA runs that printed nothing are the ones with the page faults) |
| `ctest` | final build | unit_tests, tokenizer_parity, chat_template_parity, schema_validation, gpu_gemv, gpu_moe, gpu_ops, gpu_forward (45.9 s), gpu_persistent: **passed (9 of 9 that ran)** (`bench/results/m4.1/ctest_all.log`). gpu_window did not finish (GPU wedged, section 8); gpu_spec and gpu_cache were not reached |

`maavo_tests` (CPU, 193 tests) passes, including the new IQ3_S dequant test.

## 6. Measurements (item 5): not measured

Not measured: hit rate, misses per token, tok/s plain and speculative, latency distributions and PCIe traffic on both files with the `m5.2` prompts, and the comparison with Strata (92.6..125 tok/s, UD-IQ4_XS). Reason: unavailable, GPU wedged (section 8). `scripts/bench/m41_run.sh <iq4xs|iq3xxs> <tag>` runs, per file: the 9 M5.2 prompts (chat, code, math x 3) plus 3 multilingual ones with `--spec 1,2,3,a --n 256 --runs 3` (cache counters of the timed runs, round latency percentiles), and the per-token latency distribution of plain decoding for chat_1, code_1, math_1 (512 tokens), with `free -m` samples; outputs go to `bench/results/m4.1/<tag>/`.

The only decode-speed figure I have is informal: the first smoke run of the cache on UD-IQ4_XS (before the coherence fix, `max_inflight` 24, 319 candidates dropped) printed about 91.9 tok/s plain decode against 34.6 tok/s with all experts zero-copy from host memory; the raw output was not archived, so treat it as a rough indication only, not a measurement. The KL run (section 4) gives the hit rate and miss counts of a 2,047-position x 10-chunk workload, which are measured.

## 7. Next leaks, plan proposals

Next leaks (reasoned, not measured):
1. **Misses.** 1.06 misses per token at 200 slots cost about 1.06 x 63 us = 67 us (about 0.7 % of a 10 ms token) on the KL workload; the real cost with speculation is higher, because a window of N tokens reads the union of up to 4 x 8 experts per layer and rollback re-reads. The campaign was to measure that.
2. **Refill traffic shares the PCIe link with the misses** (every miss admitted into a slot is later fetched again by a fill: 41,319 refills for 43,486 distinct missing triples in the KL run). A policy that fills from the kernel's own miss reads (no second PCIe read) would need a write path from the kernel into the slot; it was not tried.
3. **Slot budget.** 200 of 256 slots at ctx 4096 without MTP; with MTP the slots shrink. A smaller KV (the state is 409 MiB at ctx 4096) or a smaller reserve gives more slots.
4. **Operation latency.** Mean 2.75 ms, max 923 ms (DMA build); with shader copies the stages can wait for CUs. Not measured.

Plan proposals:
1. Record in the plan that cache maintenance must go through shader kernels, not DMA (section 3.4), including any future prefetch path or a second arena.
2. D5 text: "hit / miss is a pointer in the table; coherence by epoch scheme" with the counters of section 3.4.
3. Measure a usage profile on the UD-IQ3_XXS file (the engine already logs the routing; a `--dump-profile` option would be small) instead of reusing the IQ4_XS profile.
4. Keep prefetch out until the miss cost is measured with speculation (item 1 above).
5. Add the GPU health check from section 8 to the measurement-session script (an idle `gpu_busy_percent` of 0 before a run).

## 8. Hardware fault that stopped the work

At about 12:26 two DMA-mode `cache_spec_exact` runs (pids 433857 and 434312) crashed the GPU context: the kernel log shows `[gfxhub] page fault (vmid:8)` at host virtual addresses 0x00007f0c7e6fc000, 0x00007f0933248000, 0x00007f0934be1000 and 0x00007f7eb20d3000 (client TCP, PERMISSION_FAULTS), then `MES failed to respond to msg=REMOVE_QUEUE`, `failed to suspend all gangs`, `reset compute queue`, `device wedged, but no recovery needed`. The pointers the kernel dereferenced were host addresses that are no longer mapped for the GPU, which is what a stale table entry from a previous engine in the same process looks like (the test opens several engines in sequence; the table allocation of the first one is reused by the next).

After that the ctest run still passed the first nine tests (12:28), then `gpu_window` hung at about 12:29:33 (`MES failed to respond to msg=REMOVE_QUEUE` for the test's pid, again at 12:29:39). Since then: `gpu_busy_percent` of the dGPU is 100 % with no process holding `/dev/kfd` and VRAM at 183 MB (the display), and every GPU test, including the 2 s `gemv_synthetic_iq3_s`, hangs (checked at 13:01..13:08, no change after 5 minutes). I killed only my own processes (the ctest unit and the test binaries I started). A reset needs root (`amdgpu_gpu_recover` in debugfs, or a reboot); I did not attempt it (AGENTS.md: no admin actions, and the requires approval about the machine).

What is not known: whether the wedge after 12:29 is a consequence of the page-fault reset at 12:26 (my reading: MES stopped responding after that reset, and the Vram-mode `gpu_window` test only found it) or caused by a change of this task in the window kernel (the routing-log pointer, the `M41_IQ3` switch). The Vram-mode single-token and 4-token passes ran correctly on the new kernels in the exactness tests before and after the wedge-causing runs, and `gpu_forward` / `gpu_persistent` passed after it, but `window_matches_sequential` (N = 2, 3 windows in Vram mode) was never seen to pass in this session. **First action after the GPU is back: `build_gpu/maavo_gpu_tests window_` and `ctest --test-dir build_gpu` on the final build** (`gpu_window`, `gpu_spec`, `gpu_cache`), then `scripts/bench/m41_run.sh iq4xs <tag>` and `iq3xxs`; the IQ3_XXS file has not run on the GPU in any engine mode yet (only the MoE kernel test above did).

## 9. Files

Changed or new: `src/engine/{expert_cache.h,expert_cache.cpp,engine.h,engine.cpp,spec.h,spec.cpp}`, `src/kernels/hip/{cache_ops.hip,decode_window_iq3.hip,gemv_iq3_s.hip,decode_window.hip,decode_mtp.hip,window_common.h,window_params.h,gemv_common.h,gemv_v2.h,iq_lds_init.h,moe_gemv.hip,iq_tables_dev.h}`, `src/gpu/{gemv.h,gemv.cpp,moe.h,moe.cpp}`, `src/core/quant/{dequant.cpp,iq_tables.h,iq_tables.cpp}`, `src/tools/run/main.cpp`, `cmake/maavo_gpu.cmake`, `CMakeLists.txt`, `scripts/tools/{gen_iq_tables.py,gen_iq_tables_dev.py,gen_quant_fixtures.py}`, `scripts/bench/m41_run.sh`, `tests/{test_gpu_cache.cpp,test_gpu_gemv.cpp,test_gpu_moe.cpp,test_dequant.cpp,gemv_test_util.h}`, `tests/fixtures/quant/IQ3_S.{blocks,f32}`. Results: `bench/results/m4.1/{kl_iq4xs_cache.log,.err,.json,ctest_all.log}`.
