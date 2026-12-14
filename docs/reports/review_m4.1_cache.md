# Review of the M4.1 expert cache: coherence and publication

Read-only review. Nothing was run on the GPU, built or edited. The one non-source thing I did: I disassembled the existing `build_gpu/hip/cache_ops.co` with `llvm-objdump` (CPU only) to see which store instructions `cache_set_entry` uses.

Sources read in full: `docs/reports/task_m4.1_report.md`, `src/kernels/hip/cache_ops.hip`, `src/engine/expert_cache.{h,cpp}`, and the engine integration. From the window and MTP kernels I read only the table-read sites, the grid-barrier code and the launch prologue.

Labels: **FACT** was read in the code or disassembly. **INFERENCE** follows from the facts. **GUESS** is not verified. I verified no hardware behaviour by experiment. Where I cite ISA or ROCm memory-model behaviour from memory, it is marked GUESS.

## Summary

1. **Epoch scheme (Q1).** The logic is correct under four assumptions:
   - Passes are strictly sequential.
   - Every expert-reading launch is bracketed by `pass_begin` and `pass_end`.
   - Each 64-bit table pointer is written and read atomically.
   - Writes are visible device-wide.

   Two of those assumptions are not guaranteed by the code:
   - Pointer atomicity: findings 1 and 2.
   - Visibility of the initial DMA writes: finding 3.

   Nothing enforces the other two. That is finding 5.
2. **DMA failure (Q2).** The report's L2 explanation is one of three candidates, and it is not the best-supported one. The shader path is not proven correct. Residual DMA writes remain in `seed()` and at engine bind.
3. **Wedge (Q3).** The page fault is the likely trigger of the MES hang. Several defects can still produce a bad pointer, and the cache has no guard that turns a bad pointer into a diagnosable error instead of a fault.

## Q1. Is the epoch scheme correct?

### What holds (FACT unless marked)

- **Slot reuse is gated correctly.**
  - Demote writes the victim's entry back to the host record.
  - `DemoteWait` completes through an event, and only then is `retire = launch_seq` read (`expert_cache.cpp:341-347`).
  - The slot is overwritten only when `pass_done >= retire` (`:349`).
  - A pass that increments `launch_seq` after that read launches after the event completed, so it sees the host pointer.
  - A pass numbered `<= retire` has finished before the fill.
- **Order of increment and launch.** `launch_seq` is incremented before the launch call and read after the demote completes (`:195`, `:343`). A pass that has incremented but not launched is counted, which is conservative.
- **Promote** happens only after the fill event (`:359-364`). A pass sees host or slot, both identical bytes, because the host store is immutable after construction (`engine.cpp:589-632`).
- **Mixed reads within a pass are fine.** The window kernel reads the layer table more than once per pass:
  - `window_common.h:1442` fills `s_eptr`.
  - `:1495` and `:1527` re-read `Ly.experts[...]`, in the gate/up and down phases.

  A pass may therefore see the old pointer for gate and the new one for down. Both point at identical bytes, so this is harmless.
- **Each pass starts fresh.** The window kernel starts with an agent-scope acquire fence (`decode_window.hip:33`). On gfx11 that is `buffer_gl0_inv` and `buffer_gl1_inv` (GUESS: from the AMDGPU memory model). So L0 and GL1 are invalidated at the start of every pass, whatever the runtime puts in the AQL packet. The grid barrier does the same (`window_common.h:150`, `:178`).

### The kernels

- **Window kernel.** Bracketed at `engine.cpp:1484` (begin) and `:1494-1495` via `report_window_route` (end). The route copy and the stream synchronise sit between the launch and `pass_end`, so `pass_done` is set only after the stream synchronised (`:1375`).
- **MTP draft kernel.** Bracketed inside the `launch` lambda (`engine.cpp:1305`, sync `:1314`, end via `report_mtp_route` `:1380`). In full-vocabulary mode each draft is a separate bracketed launch.
- **Speculative rollback and re-verification.**
  - `Engine::rollback` (`engine.cpp:1539`) changes only host bookkeeping: `n_past`, `history` and `win_n`.
  - It touches no table and no slot.
  - A re-verification is just another bracketed window pass, so rollback cannot break the epoch.

### Stream order

- `copy_stream_` is created non-blocking (`expert_cache.cpp:57`) and has no device-side dependency on the decode stream. All ordering is host-mediated through events and the epoch counters. That is sound as long as the host observes event completion before it reads `launch_seq`, which it does.

### Where it can break

| # | Condition | Status |
|---|---|---|
| a | A table pointer is written or read non-atomically. | Findings 1 and 2. |
| b | A write reaches memory but a later pass reads a stale GL2 line. | Finding 3. Shader writes are safe; DMA writes may not be. |
| c | Two passes in flight, for example drafting overlapped with verifying. `pass_done = launch_seq` at `pass_end` (`:201`) would then retire pass n+1 when pass n ends. | Finding 5. Not true today, but nothing enforces it. |
| d | An expert-reading launch without `pass_begin`. | Finding 5. None found. Cache mode requires the window exec mode (`engine.cpp:548`) and `eval()` routes there. |

## Q2. The DMA failure and the shader fix

### What the evidence shows

- **FACT.** In DMA mode the symptoms were wrong tokens, token ids outside the vocabulary, and page faults at host virtual addresses. The faults were at `0x7f0c7e6fc000`, `0x7f0933248000`, `0x7f0934be1000` and `0x7f7eb20d3000` (report section 8).
- **FACT.** With `HSA_ENABLE_SDMA=0` (copies by blit shaders), 0 of 3 runs failed. The shader-copy cache path gave 0 of 6.
- **Inference.** The failures are specific to the SDMA engine as the writer of the table or slots. I could not tell which mechanism.

### Candidate root causes

**H1. Torn 64-bit pointers from a DMA table write. GUESS, and the one I would test first.**
- A table entry is 24 bytes at 24·k offset (`ExpertPtrsHost`, 3 × 8 B), so it is only 8-byte aligned.
- SDMA copy engines are not documented, as far as I know, to give 8-byte single-copy atomicity for small unaligned copies (GUESS). A write in dword units lets a running kernel observe `hi(old) | lo(new)`.
- The design argues that torn entries are harmless (report 3.4, `expert_cache.h:15`). That holds only at 8-byte granularity. It does not hold within a pointer.
- A mixed pointer is garbage, with three possible results:
  - it lands in the 4 GiB window of the host store but at a wrong expert: wrong tokens;
  - it lands outside: page fault at a page-aligned host-range address;
  - it lands somewhere readable but not weights: token ids out of range.
- That matches all three symptoms, and the intermittency (3 of 6, with small test counts).
- The shader path never leaves the *device-side* reader exposed to this unless finding 1 or 2 applies.

**H2. A stale GL2 line from a DMA write. GUESS.**
- This is the report's explanation. It is not excluded, but it is not demonstrated either.
- It predicts that every churn run would fail eventually, because a DMA write into a hot 6 KiB table never updates GL2 if no invalidation happens.
- The forced-tiny-cache exactness test passed 5 of 5 on DMA, with heavy churn: 808 refills and 1,376 table writes in the report's run.
- If each kernel launch invalidates GL2, as a system-scope acquire on the AQL packet might (GUESS), stale lines only matter inside one running pass, and that is exactly what the epoch tolerates.
- So H2 explains the intermittency poorly.
- H2 does explain page faults at host addresses if lines survive across engines. That is H3.

**H3. Stale hot lines surviving `hipFree` and `hipMalloc` VA reuse across engines. GUESS.**
- The report's own reading is "a stale table entry from a previous engine in the same process" (report section 8).
- It is consistent with H2, not independent of it.
- The test opens several engines in sequence. The new `expert_tables` and `slot_arena` can get the same device VA as the old ones.
- The initial writes of the new engine are `hipMemcpy` (`engine.cpp:646`, `expert_cache.cpp:180`) and `hipMemcpyAsync` (`expert_cache.cpp:168`).
- If those go through SDMA, they do not update GL2 lines that earlier kernels left there.
- Only small hot structures survive: the 6 KiB tables, not weights. 13 GB of weights streams through a 4 MB L2 per token.
- This explains faults at *host* addresses well, because the old table pointed at the old, freed pinned stores.
- It would remain after the shader-copy fix, because `seed()` and bind still use `hipMemcpy`.

**H4. Other lifetimes. Checked, nothing found.**
- The DMA staging records are recycled only after `PromoteWait` completes (`:378-379`), so they are not reused while a copy is in flight.
- `stage_` is freed after the copy stream synchronises (`:98-100`).
- `~Impl` calls `cache.reset()`, then `hipStreamSynchronize(stream)`, then the host frees (`engine.cpp:200-214`).
- A host buffer freed with a copy in flight is therefore not in the code.

### Is the shader path correct?

- **For runtime table and slot writes: very likely correct, not proven.**
  - Writes through the CU go into the device-wide GL2, which is the coherence point for all CUs of this GPU (GUESS: AMDGPU memory model, gfx10/11).
  - After the event completes, a later kernel start invalidates L0 and GL1 (FACT, `decode_window.hip:33`).
  - So a later pass cannot read an older line than L2 holds.
  - The 6-of-6 pass count is weak evidence: if the true failure probability were 0.5 per run, 6 passes in a row would happen with probability about 1.6 %. It cannot exclude a rate near 10 to 20 %.
- **Not covered by it:**
  - The initial table upload at bind and the re-upload in `seed()` still use DMA or hipMemcpy.
  - So do the arena seed copies (`expert_cache.cpp:168`).
  - The MTP-layer table is overwritten the same way.
- **The pointer-width issue (findings 1 and 2) applies to the shader path too.**

### What would make it provably correct

1. Every write to memory that a kernel may have read in the lifetime of the VA must be a shader store, or the memory must be re-initialised by a shader before first use. Concretely:
   - Write the initial tables and slots with `cache_copy` or `cache_set_entry`, not `hipMemcpy` or `hipMemcpyAsync`.
   - Or at least run a zeroing kernel over `expert_tables` and `slot_arena` before the DMA upload. In that case a stale-line cause is excluded, but a torn write during the upload is irrelevant because nothing is running.
2. Make every table pointer write a single 64-bit atomic store (finding 2). A table read by a kernel is then always one of two complete pointers.
3. On the reader side, do not rely on kernel-start invalidation for GL2. There is no GL2 invalidate instruction in the gfx11 shader ISA that I know of (GUESS). The rule is therefore to never produce data by a non-shader path for lines GL2 may hold.
4. Add the debug table audit from finding 4. It turns "provably" into "observed".

## Findings, ranked by severity

### 1. HIGH. Table entries are written by a 16-byte store at an 8-byte-aligned address, and read the same way

- **FACT.** `build_gpu/hip/cache_ops.co`, disassembled: `cache_set_entry` emits `global_store_b128 v6, v[0:3], s[0:1]` for pointers 0 and 1, and `global_store_b64 ... offset:16` for pointer 2.
- **FACT.** Entry `k` sits at byte offset `24·k` from a 256-byte-aligned table, so most entries are 8 B aligned, not 16 B aligned.
- **FACT.** The reader loads the 24-byte `PExpert` with a struct copy: `s_eptr[...] = Ly->experts[...]` (`window_common.h:1442`) and `Ly.experts[s_uid[u]]` (`:1495`, `:1527`).
- **INFERENCE.** An unaligned 128-bit store can straddle a cache line. The two halves are then separate transactions. Dword-level splitting is also possible in unaligned-access mode (GUESS).
- Single-copy atomicity at 8 B is the property the whole "a torn entry is harmless" argument needs, and nothing guarantees it.
- **Fix.**
  - In `cache_set_entry`, write each pointer with `__hip_atomic_store(&e[i], v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)`. That forces three separate 64-bit stores.
  - On the reader, load each pointer with `__hip_atomic_load(..., __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)`, or at least ensure 64-bit loads.
  - Alternatively, pad the entry to 32 B and keep it 32 B aligned, so a 16 B or 32 B vector access never straddles two entries or a line. Atomic per-field stores are the cleaner fix.
  - Do not change the table layout without updating `PExpert` and `ExpertPtrsHost` (`persistent_params.h:28`, `gpu/moe.h:11`) together.

### 2. HIGH. The DMA path (and `seed()`/bind) can tear pointers; the "harmless torn entry" argument covers only 8-byte granularity

- **FACT.** In DMA mode a 24-byte entry is written with `hipMemcpyAsync(e, stage_ + stage, 24, ...)` (`expert_cache.cpp:83`).
- **FACT.** The argument in `expert_cache.h:14-16` and report 3.4 says a torn entry reads correct bytes. That is true only if each pointer is intact.
- **GUESS.** SDMA may write at dword granularity (H1 above).
- **Fix.**
  - Keep the DMA path out of any default, and write that down. Do not let `--cache-dma` run on a table that kernels can read.
  - For the A/B, run it only with no pass in flight. If the failure disappears when writes are quiesced, H1 is confirmed. If it persists, H2 or H3 is.
  - Reword the comment in `expert_cache.h` to say the argument needs 8-byte atomic pointer writes.

### 3. HIGH. `seed()` and engine bind still use DMA for tables and arena; the "fixed" claim is partial

- **FACT.**
  - `expert_cache.cpp:168`: `hipMemcpyAsync` host to arena slot.
  - `:180`: `hipMemcpy` of the whole table.
  - `engine.cpp:646`: `hipMemcpy` of the initial table at bind.
- **FACT.** The report says the shader copies replaced DMA for "cache maintenance" (3.4), but section 8 attributes the faults to stale tables of earlier engines in the same process, and those tables are exactly what is still written by DMA.
- **Why it can still fail.** Under H2 or H3 the table lines of a previous engine can survive in GL2 across `hipFree` and `hipMalloc`.
- **Fix.**
  - Seed the arena and the tables with `cache_copy`, from pinned host staging, in the policy stream. One extra staging copy at open is acceptable.
  - Or launch a zeroing shader over both allocations right after `hipMalloc`. Then there are no stale lines of earlier engines, and DMA-then-shader order is fine.
  - Do the same for the other tables of the tool process if a test opens many engines (`ctrl`, scratch).

### 4. MEDIUM. No guard turns a bad table pointer into a diagnosable error; one bad pointer wedges the GPU

- **FACT.** The kernels dereference `experts[id].{gate,up,down}` with no range check.
- **FACT.** The report's incident (section 8) shows a page fault at a host address, then `MES failed to respond to msg=REMOVE_QUEUE`.
- **GUESS.** A wave stalled on a faulting access cannot be context-saved, so MES's REMOVE_QUEUE times out. That makes the hang a consequence of the page fault rather than a separate bug. The report reaches the same reading.
- **Fix.**
  - Debug build: in the union-build step (`window_common.h:1442`), compare each pointer against `[host_store_lo, host_store_hi)` or `[arena_lo, arena_hi)`. On a mismatch, record `{layer, id, pointer}` in `Ctl` and substitute the host pointer of that expert. The pass completes, the host reports an error, and no GPU fault occurs.
  - Table audit: after each pass in a debug mode, have a shader (not DMA) copy the table to a pinned buffer and compare it with the policy's view when no operation is in flight. A mismatch counts as stale or torn. This separates H1 from H2 and H3 without guessing.
  - Test it with the measurement session, not now (the GPU is busy).

### 5. MEDIUM. The epoch scheme's preconditions are implicit

- **FACT.** `pass_end` sets `pass_done = launch_seq` (`expert_cache.cpp:201`). This is right only if exactly one pass is in flight.
- **FACT.** If `eval_window` or `mtp_draft` throws between `pass_begin` and `pass_end`, for example in `hipStreamSynchronize` or the abort check, the counters stay split (`launch_seq > pass_done`) until the next successful pass. That is safe, because it only delays refills.
- **FACT.** If the stream synchronise fails, the cache thread is not told. It keeps issuing copies to a device that may be in an error state.
- **Fix.**
  - Add a `PassGuard` with RAII that calls `pass_end` (or `cache->poison()`) on exception.
  - After a failed stream sync, call `poison()` so the policy thread stops launching. `fail()` already does this for its own errors (`:104-112`).
  - Add an `assert(launch_seq == pass_done + 1)` in `pass_begin`, to catch overlapped passes if someone adds them (for example drafting while the window runs).
  - State the invariant in `expert_cache.h`: "at most one expert-reading kernel in flight".

### 6. LOW-MEDIUM. Maintenance kernels compete for CUs with the persistent grid

- **FACT.** `cache_copy` is launched from the policy thread with up to 64 blocks of 256 threads (`:74-75`) while the persistent kernel holds all CUs (default `pwgs = 60`, `engine.cpp:901`, `:1129`).
- **FACT.** The report itself notes the copy may wait for CUs (3.4).
- **INFERENCE.** This delays refills but cannot deadlock: the copy does not depend on the persistent kernel, and the persistent kernel does not wait for it.
- **Residual risk.** In non-cooperative launch mode (`persistent_coop` defaults to false, `engine.h:35`), copy blocks resident at launch time can delay the persistent grid's co-residency. The barrier then times out after 3 s and aborts (`M37_BAR_TIMEOUT`). This is not an issue unless a copy runs for seconds. PCIe contention could do that in a worst case, but I have no evidence.
- **Fix.** None required. Count copy waits in the measurement run. If fills show multi-pass latency, reduce the grid to 8 blocks.

### 7. LOW. `cache_copy` relies on kernel-end release implicitly

- **FACT.** `cache_ops.hip:8-10` has no fence.
- **INFERENCE.** For same-device readers it is fine, because the writes sit in L2 at kernel end.
- **Fix.** Add `__builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent")` at the end of both kernels. It is free and makes the intent explicit.

### 8. Verification gaps (not code defects)

- The final shader-copy build did not rerun KL, `cache_miss_lane_bit_exact` or `window_matches_sequential` (report section 5, 8).
- The IQ3_XXS file never ran on the GPU in any engine mode.
- The 6 / 6 result is a small sample (see Q2).
- **Fix.** After the GPU is back, run the exactness tests with the table audit from finding 4 enabled. Add a run with quiesced DMA writes to separate H1 from H2 and H3.

## What I checked and found no defect in

- **Policy state.**
  - Slot selection and `slot_busy` handling (`process_batch`, `:259-289`; no double allocation of a slot, since `start_op` sets `slot_busy` before the next candidate).
  - Victim selection skips busy slots; `pending[]` prevents two operations for one expert.
- **Staging records.** `free_stage_` bookkeeping is balanced, and `stage_` cannot be reused while a copy is in flight.
- **Thread races.** Shared state is under `mu_` or atomic; `ops_` and `free_stage_` belong to the policy thread (or the caller in manual mode); `snap_` belongs to the decode thread.
- **Argument passing.** The kernel argument arrays for `cache_copy` and `cache_set_entry` match the signatures (`expert_cache.cpp:73`, `:86-88`).
- **Alignment.** Sizes are multiples of 16, as `cache_copy` requires; `stride` is a multiple of 256.
- **Shutdown order.** Thread joined, copy stream synchronised, events destroyed, stage freed (`:91-102`), then `hipStreamSynchronize(stream)` before the pinned frees (`engine.cpp:200-214`).
- **Host store.** It is immutable after construction. That is what makes "old or new pointer, same bytes" valid at the byte level.

## Suggested next steps (requires an idle GPU)

1. Apply findings 1, 3 and 7 (small code changes) and rerun the exactness tests.
2. Add the debug table audit and the pointer range check (finding 4). These make any remaining failure show up as a counter instead of a fault.
3. Run the DMA A/B once with quiesced writes (finding 2). It tells which of H1, H2 or H3 was real, so the plan text can state the true cause instead of the inference in report 3.4.
4. Until then, treat the plan proposal "cache maintenance must go through shader kernels" (report section 7) as incomplete: it must also say "no DMA writes to any region a kernel has read, including the initial upload" and "pointer stores are single 64-bit atomics".
