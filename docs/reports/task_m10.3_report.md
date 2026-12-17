# Task M10.3: multi-session window kernel, N ≤ 4 (report)

Raw data: `bench/results/m10.3/` (`R/` below). Base: HEAD `b6cb7bf` (M7.17b).

## 0. Summary

- Built: one window pass evaluates the tokens of up to 4 sessions, with N ≤ 4 tokens in all. It uses the `decode_window_ms1..4` kernels, a separate code object (`decode_window_ms.co`).
  - Session 0 is the live sequence, the primary: flat KV, the engine's own state rings.
  - Sessions 1..S are resident secondaries: paged KV and their own recurrent-state rings.
  - Per-session rollback.
  - Every pass row's logits stay on the device for sampling.
- **(a) Bit-exactness: met.** 46 of 46 rows (F16, quick tier) and 69 of 69 rows (int8, depths 32769 / 4099 / 33470 / 4606) are bit-identical to each session's own `eval_window` passes, logits and argmax. 32 of 32 sampled draws of pass rows equal the per-session draws.
- **(b) C=1 ISA identity: met.** `decode_window.co` is identical to HEAD in 8 of 8 kernels and `decode_window_spec.co` in 6 of 6, by per-kernel disassembly hash. Kernel resources are identical too. This holds for the `m717_co.sh` build and for the cmake build tree.
- **(c) Pass time: outside the §2.6 bands, above them** (section 4). At 32K, C=2 k=1 takes 22.471 ms and C=4 k=0 24.775 ms, against W4 at 20.138. The measured cross-session union and expert misses are larger than M10.1's; a model update is proposed.
- **Not built (open):**
  - batched MTP;
  - a single-launch batched sampler;
  - verification (`spec_verify`) of multi-session pass rows.

  Speculation therefore still works only for the live sequence (section 6).
- Tests: `ctest -L quick` 7 of 7 passed; the full ctest, 19 groups, all passed.

## 1. What was built

### Kernel side (`window_params.h`, `window_common.h`, `decode_window.hip`, new `decode_window_ms.hip`)

- `decode_window_ms.hip` is `decode_window.hip` compiled with `M103_MS=1` and `M717_CONVREG=1` (D1 conv epilogue as in the spec object). Every multi-session hook in `window_common.h` / `decode_window.hip` is under `#if M103_MS`, with the `#else` branch being the previous text. So `decode_window.co` and `decode_window_spec.co` compile unchanged source (section 3).
- `PTokMs` is the design's `PTokSeq` and a kernel argument beside `PTokenW`. Per token n it gives the position `pos[n]` and the session `sid[n]`. Per run r (one session's contiguous tokens) it gives `run_b[r]` and `run_w[r]`. It also points to the session descriptors. The kernel copies it to LDS at entry.
- `PSessDesc` (8 slots, slot 0 = primary) carries R (ring slots), the PLE history ring, and per block a `PSessLayer`:
  - GDN blocks: S and conv rings, `[R][..]`; the state after position p is in slot p mod R;
  - QSA blocks: a `PSessKv`, the `kv_addr` of the design. It is flat for the primary (row = position, the engine's per-layer regions) or paged for secondaries (`pt[p >> 10] * mK + (p & 1023)`).
  - A pool page holds 1024 positions of one layer: `[K 1024 rows | V 1024 rows | idx 1024 × 256 B | pooled 256 × 256 B]`. The int8 scales live in two side arrays indexed by the pool-wide row.
  - The MTP block's QSA layer has its own pages per secondary.
- Per-token changes, all address-only:
  - The state reads and writes of GDN, conv and PLE use the token's session ring.
  - The conv three-tap history stays in registers along a session's run and is reloaded at the first token of each run.
  - Attention and the indexer score loop build their cell lists from the token's session view (`vrow`). The hot K/V load code is unchanged; only the base pointer differs.
  - The intra-window causal part covers only the tokens of the same run.
  - The arithmetic and its order are the single-sequence kernel's. That is why rows are bit-identical.
- The expert phases (T, GU, GQ, DN) are untouched. The union of a pass simply spans sessions (the cross-session union).
- Resources (`R/isa/isa_final.txt`): `decode_window_ms1..4` use 256 VGPRs, 202 / 254 / 243 / 84 B VGPR spill, 1252 / 960 / 844 / 384 B scratch, 31,560 B LDS, occupancy 5. The C=1 `decode_window_n1..n4` use 62 / 256 / 243 / 96 B spill, 712 / 968 / 852 / 432 B scratch, 31,472 B LDS.
  - The ms N=1 kernel spills more than n1. It matters only for single-session passes through the ms object, which the server should not issue: C=1 stays on `decode_window.co`.

### Engine API (`engine.h`, window exec mode)

```cpp
bool ms_configure(int sessions, int ring, std::size_t pool_bytes, std::string& error); // S secondaries (≤ 7), R = 2..kRing ring slots, page pool
void ms_release();
MsInfo ms_info() const;                         // sessions, ring, page/ring/pool bytes, pages / pages_free, int8, passes, copy_ms_last
bool ms_store(int sid, std::string& error);     // live sequence -> secondary sid (history, state of the last position, KV [0,n_past), MTP KV [0,mtp_past), MTP hidden)
bool ms_load(int sid, std::string& error);      // reset(), then secondary sid -> live sequence (sid keeps its copy)
void ms_drop(int sid);                          // pages back to the pool
int  ms_n_past(int sid) const;                  // sid 0: n_past()
std::vector<std::int32_t> ms_sequence(int sid) const;
struct MsRun { int sid; const std::int32_t* tokens; int n; };
void eval_ms(const MsRun* runs, int nruns, std::int32_t* argmax, float* logits = nullptr);  // ONE pass; rows in run order
void eval_ms_keep(const MsRun* runs, int nruns, std::int32_t* argmax);  // logits of every pass row stay on the device: sample_row(row, ...)
void ms_rollback(int sid, int to_pos);          // per session; to_pos in [first position of its last run, n_past]
```

- Limits are checked on the host and refused with a reason, never clamped:
  - ≤ 4 tokens per pass;
  - each session at most once;
  - a secondary run ≤ R − 1 tokens. R = k_max + 2: R = 3 gives k = 1, 2 tokens per secondary;
  - capacity: `kv_ensure` / `kv_check` for the primary, pages for secondaries.
- Rings: S × R × 63.1 MiB. Page: 1,376,256 B (int8) or 2,424,832 B (F16) per 1024 positions per QSA layer.
  - Everything is allocated with `hipMalloc` from free VRAM at `ms_configure`. In cache mode the caller leaves room with `cache_reserve_mib`.
  - If VRAM is short, the call fails with `unavailable: ms_configure needs X MiB ...`.
- Gathers (embedding, PLE, engram) use each token's own session history as its predecessors.
- The route report and expert-cache refill see all N tokens of the pass, unchanged.
- Sampling: `eval_ms_keep` keeps every pass row's logits. `sample_row(row, sp, hist, n_hist, seed, index)` then samples any session's row, given that session's own history and RNG index. This is one sampler launch per row, as today.
- `spec_verify` refuses after a multi-session pass (`win_was_ms`). The MTP calls (`mtp_draft`, `mtp_keep_hidden`) concern only the live sequence and read only its pass rows' hidden states, and only after a pass that contains it.
- No server change. `engine_backend.cpp` is untouched; the backend hook is left to M10.4 (section 7).
- `maavo-long --mode mspasses`: the pass-time bench for acceptance (c) (section 4).

## 2. Exactness evidence (acceptance a)

Test filter `window_ms` (`tests/test_gpu_window_ms.cpp`, in ctest group `gpu_window`):

- **`window_ms_exact_quick`** (in `gpu_quick`): UD-IQ2_XXS, the pooled engine, F16 KV, max_ctx 2304.
  - Four sessions at depths 2044 / 1021 / 300 / 39, so passes cross a KV page boundary and the 2048-position start of the indexer top-k path while other sessions in the same pass stay below it.
  - The schedule has 12 passes:
    - C = 1..4 sessions;
    - the live sequence present or absent;
    - a secondary first in the pass;
    - 1 or 2 tokens per secondary, up to 4 for the live sequence;
    - rollbacks of 0, 1 or 2 tokens per session.
  - The reference runs every session alone with `eval_window` / `rollback`, starting from the same state.
  - Results (`R/quick2.log`):
    - `ms_store / ms_load round trip at 2044: 0 of 248320 logits differ`;
    - **46 of 46 rows bit-identical**;
    - **32 of 32 sampled draws** (C=4 pass, 8 draws per row at T=0.8, top_k 40, top_p 0.95, repeat penalty 1.1, each with the session's own history) equal to the draws from that session's own `eval_window_keep` row;
    - `spec_verify` after a multi-session pass refuses;
    - an over-long secondary run and a session twice in one pass are refused;
    - all pages are returned after `ms_drop`.
  - Test body 14.1 to 14.4 s; the ctest entry 19.0 s including the engine open.
- **`window_ms_exact_depths`** (full tier): UD-IQ4_XS in the production configuration: expert cache, int8 KV, MTP engine, max_ctx 36864.
  - Sessions at 32769 / 4099 / 33470 / 4606 positions, filled by prefill.
  - The 12-pass mixed schedule above, plus 7 passes with only the two 4K sessions or only the two 32K sessions.
  - Result (`R/depths1.log`, again in `R/ctest_full_gpu_window.LastTest.log`): **69 of 69 rows bit-identical**. The test takes 33.7 to 34.9 s.
- The tokens are deterministic pseudo-random ids, not natural text. Exactness does not depend on the text. The routing of these sessions is not representative, so the timing in section 4 uses real prompts.

## 3. ISA evidence (acceptance b)

Method of M7.17b: `scripts/bench/m717_co.sh` (same flags for all), then `bench/results/m7.17b/dis.sh` and `kh.py`. This is a per-kernel hash of the disassembly with addresses and encodings stripped. HEAD = `git archive b6cb7bf` (`R/isa/head_src`). Output: `R/isa/isa_final.txt`.

| object | this tree vs HEAD | hashes (identical on both sides) |
|---|---|---|
| `decode_window.co` | **8 of 8 IDENTICAL** | n1 7d19ffc5ad12, n2 409cf1f4079c, n3 8cba592fbe81, n4 426dfa8cb096, ns1 c00f1d4d6009, ns2 65efbfa26f8c, ns3 aa85892fe824, ns4 2696ff5f21a0 |
| `decode_window_spec.co` | **6 of 6 IDENTICAL** | n2 5ded57cd30c3, n3 746f4b6cf8c5, n4 b35fb5e09b8e, ns2 e294c6ace79c, ns3 e5e10c3cca44, ns4 42335890f314 |

- The hashes are the same as those in the M7.17b report.
- The objects from the cmake build (`build_m103/hip/*.co`) give the same 14 IDENTICAL results.
- Kernel resources (`.res`: VGPRs, spill, scratch, LDS, occupancy) are identical to HEAD for both objects.
- The multi-session kernels are only in `decode_window_ms.co`.

## 4. Pass time (acceptance c)

### Method

`scripts/bench/m103_passes.sh` runs `maavo-long --mode mspasses` (UD-IQ4_XS, expert cache with the production profile, int8 KV, MTP engine as in M7.8) in one process under one GPU lock hold.

- **Sessions.** Four sessions use chat prompts of exactly L tokens over different parts of the corpus, each with a different request (summary, review, program, explanation). Each decodes 48 greedy tokens past its formulaic opening; its greedy continuation is then replayed.
- **Blocks.** Every block restores all four sessions to the same state (saved states, secondaries via `ms_store`), then runs 8 warm-up passes and 48 measured passes.
- **Rounds.** 5 rounds, with the configurations in a rotated order per round.
- **Timing.** Host wall time around the call, as in M7.8 and `--mode passes`. The value is the median over rounds of the per-round mean.
- **Cache.** `--cache-reserve 2800` leaves room for 3 secondaries (rings 567.8 MiB, 1,089 pages = 1,429.3 MiB). The expert cache then has **154 slots per layer** (M10.1 modelled 162).

Configurations:
- `W1` / `W2` / `W4`: `eval_window` of one session, N = 1 / 2 / 4 (`decode_window.co` / `decode_window_spec.co`; T(1), T(2), T(4)).
- `M4`: `eval_ms` of the live sequence alone, N=4 (the ms object for one session).
- `C2k1`: sessions 0 and 1 with 2 tokens each.
- `C2k1s`: two secondaries with 2 tokens each, no live sequence.
- `C4k0`: sessions 0..3 with 1 token each.

### Runs

Two batches: `R/passes.log` and `R/passes2.log`, the same command.
- **Batch 1 is discarded.** Its 1-minute load average was 4.14 at the start.
- **Batch 2 is the result.** It started after waiting for a 1-minute load below 3: 2.20 at the start, 3.29 at the end (the run's own host threads are included). MemAvailable was 28.6 GB before and after.
- Batch 1's medians agree with batch 2's to within 0.5% for every configuration.
- Repeat batch 2 on a fully quiet machine: `scripts/gpu_run.sh scripts/bench/m103_passes.sh build_m103 passes3`.

### Results (batch 2, ms per pass, median of 5 rounds; min..max; union = distinct experts per MoE layer; misses = trunk expert-cache misses per pass)

| L | W1 | W2 | W4 | M4 | **C2k1** | C2k1s | **C4k0** |
|---|---|---|---|---|---|---|---|
| 4096 | 10.030 | 13.807 | 18.776 (18.485..21.086) | 18.128 | **21.786** (21.553..32.174) | 21.971 | **23.001** (22.717..23.047) |
| union / misses | 8.000 / 4.70 | 12.435 / 10.43 | 18.688 / 13.37 | 18.688 / 6.71 | 24.149 / 36.86 | 23.867 / 33.85 | 28.331 / 28.77 |
| 32768 | 10.655 | 14.183 | 20.138 (19.823..20.956) | 19.173 | **22.471** (22.035..22.652) | 23.705 | **24.775** (24.550..25.191) |
| union / misses | 8.000 / 9.56 | 12.264 / 11.18 | 18.914 / 30.76 | 18.914 / 16.56 | 24.395 / 38.51 | 24.620 / 64.15 | 28.881 / 50.42 |

### Against the §2.6 bands: **outside them, above**

Pass band = T(4) + m·ΔU with m in [0.110, 0.320] ms, T(4) and ΔU as stated.

| case | L | §2.6 band, design ΔU (T(4) of M7.8) | band, M10.1 ΔU | band, measured W4 and measured ΔU | measured |
|---|---|---|---|---|---|
| C=2 k=1 | 4K | 19.23 to 20.07 (ΔU 4.04) | 19.07 to 19.61 (ΔU 2.58) | 19.38 to 20.52 (ΔU 5.461) | **21.786** |
| C=2 k=1 | 32K | 20.16 to 21.01 | 20.00 to 20.54 | 20.74 to 21.89 (ΔU 5.481) | **22.471** |
| C=4 k=0 | 4K | 19.83 to 21.82 (ΔU 9.49) | 19.42 to 20.63 (ΔU 5.78) | 19.84 to 21.86 (ΔU 9.643) | **23.001** |
| C=4 k=0 | 32K | 20.76 to 22.75 | 20.35 to 21.57 | 21.23 to 23.33 (ΔU 9.967) | **24.775** |

Reading [DERIVED from the table]:
1. **The measured cross-session union excess is larger than M10.1's.**
   - C=2 k=1: ΔU 5.46 to 5.48 (M10.1 2.58, design 4.04).
   - C=4 k=0: ΔU 9.64 to 9.97 (M10.1 5.78, design 9.49).
   - These four sessions are different requests over different text. M10.1's replay agents shared the harness, system prompt and repository, and its report called its numbers an optimistic bound. This bench is closer to the design's corpus value.
2. **The pass also pays more expert misses**, at 154 slots and 8 warm-up passes after each restore: +7.75 to +23.49 per pass over W4.
   - Charging 61 µs per extra miss (design §2.8) and dividing the rest by ΔU gives m = 0.289 / 0.339 (C=2 k=1, 4K / 32K) and 0.341 / 0.345 (C=4 k=0). That is at or up to 8% above the band's high end of 0.320.
   - Without the miss charge, m is 0.426 to 0.551.
   - The miss counts of a 48-pass block include the refill after the previous block's sessions. They are not steady-state replay misses (M10.1 modelled 17.73 / 19.24 per pass at 162 slots).
3. `M4` is 0.65 ms (4K) and 0.97 ms (32K) faster than `W4` with half the misses (6.7 vs 13.4, 16.6 vs 30.8). The ms object is not slower than the C=1 N=4 kernel for one session, within the miss accounting. No separate kernel-only timing was done.
4. `C2k1s` (no live sequence) is 0.19 ms (4K) and 1.23 ms (32K) above `C2k1`. At 32K it has 25.6 more misses per pass. The paged KV path itself was not isolated from the misses.

**Model update proposed.**
- For §2.6, use pass(C=2 k=1) ≈ T(4) + 2.3 to 3.0 ms and pass(C=4 k=0) ≈ T(4) + 4.2 to 4.6 ms at 154 slots.
- With the design's E(1) = 1.789 (from its 79.5 tok/s at 22.51 ms) and the k=1 draft at 0.7035 ms (largest single) to 1.407 ms (sum of two), the estimates at 32K [ESTIMATE, T0] are:
  - **C=2 k=1:** round 23.17 to 23.88 ms, **74.9 to 77.2 tok/s per session** (design 79.5 to 85.6). That is 1.18 to 1.22× ideal time-slicing (63.3).
  - **C=4 k=0:** **40.4 tok/s per session**, 161.5 aggregate (design 43.9 to 48.2). That is 1.27× time-slicing (31.7).
  - At 4K: C=2 k=1 77.1 to 79.5, C=4 k=0 43.5 per session.
- **M10.4's gate (aggregate ≥ 1.2× the time-sliced aggregate at C=2) sits at the edge of this estimate.** Reducing the cross-session miss stall matters for it: more slots, or tiering, §4.3.

## 5. Tests

| what | result | log |
|---|---|---|
| `maavo_gpu_tests window_ms_exact_quick` | passed (46/46 rows, 32/32 draws) | `R/quick2.log` |
| `maavo_gpu_tests window_ms_exact_depths` | passed (69/69 rows) | `R/depths1.log` |
| `ctest -L quick` (final build) | 7 of 7 passed (gpu_quick 126.5 s, includes `window_ms_exact_quick`) | `R/ctest_quick.log`, `R/ctest_quick_LastTest.log` |
| full ctest (final build, one lock hold per group) | 19 of 19 groups passed | `R/ctest_full.log`, `R/ctest_full_<group>.LastTest.log` |

- The full ctest ran at load averages from 2.2 to 5.3, logged per group. That affects timing only, not correctness.
- The quick-tier list (`MAAVO_GPU_QUICK_FILTER` in `CMakeLists.txt`) now includes `window_ms_exact_quick`.

## 6. Not built, and known limits

1. **Batched MTP (design §2.5): not built.**
   - `decode_mtp.hip` is unchanged and runs for the live sequence only.
   - Secondaries carry their MTP KV and MTP hidden through `ms_store` / `ms_load`. Their MTP cache does **not** advance while they decode as secondaries.
   - After `ms_load` of a session that took multi-session passes, `mtp_past` lags `n_past`. `mtp_draft` then refuses with "leaves a gap in the MTP cache", because the trunk hidden states of those positions are gone.
   - So today a secondary can only decode k=0. C=2 k=1 needs the batched MTP, which takes per-token session tables like `PTokMs` with the MTP layer's paged view and per-session `hprev`. `ms.hprev`, one slot per session, is already allocated and carried by store/load.
2. **Batched sampler: not built as one launch.** Pass rows are sampled with one `sample_row` launch each, which is exact (32/32 draws). A single launch over R rows with per-row parameters (§2.5) is not done.
3. **Multi-session verify: not built.** `spec_verify` refuses after `eval_ms`. Per-session acceptance of drafts in a multi-session pass needs a verify over a run's rows (`run_b`, `run_w`) with that session's history and seed.
4. The host per-pass overhead (design §2.6 step list, target < 0.2 ms at C=4) is [OPEN]: not measured separately. The `M4` row of section 4 compares the ms object against `W4` for one session. The gathers are timed into `stats().win_gather_ms` as for `eval_window`.
5. The device KV guard (`kvg`) checks positions against the primary's limit. For secondaries the host checks the page capacity before every pass instead.
6. Ring R and pool size are fixed at `ms_configure`. Changing them needs every secondary dropped.

## 7. What M10.4 needs from this

- Session model: the scheduler keeps one live sequence (primary) and up to S secondaries.
  - Promotion is `ms_store(old)` + `ms_load(new)`, a device copy. The measured copy time is in `ms_info().copy_ms_last`; no benchmark was run for it in this task.
  - A pass is `eval_ms` / `eval_ms_keep` with one `MsRun` per active session, ≤ 4 tokens in all.
- Memory: rings S × R × 63.1 MiB, plus pages of 1.31 MiB (int8) per 1024 positions per QSA layer (11 layers). A 32K secondary takes 33 × 11 = 363 pages = 476.4 MiB.
  - The pool comes from free VRAM after the expert cache opened, so the server must open with a `cache_reserve_mib` that covers it (the expert-cache vs KV trade of design §4.3).
- Before k ≥ 1 for secondaries: items 1 to 3 of section 6 (batched MTP, batched sampler, multi-session verify). Until then the scheduler can run C ≤ 4 with k=0 for secondaries and the live sequence's normal spec path in separate passes.
- Backend hook: none added. `engine_backend.cpp` still drives one live sequence. Its park images (M10.2) and the ms secondaries are separate stores.

## 8. Changed files

| file | change |
|---|---|
| `src/kernels/hip/window_params.h` | `kMsSlots`, `kMsPage`, `PSessKv`, `PSessLayer`, `PSessDesc`, `PTokMs` |
| `src/kernels/hip/window_common.h` | `M103_MS` hooks: token table in LDS, per-session ring and KV addressing, cell lists from session views, conv run reload (all `#if M103_MS`) |
| `src/kernels/hip/decode_window.hip` | `M103_MS` hooks in the kernel body; the ms kernels `decode_window_ms1..4` (`#if M103_MS`) |
| `src/kernels/hip/decode_window_ms.hip` | new: the multi-session code object |
| `cmake/maavo_gpu.cmake` | `decode_window_ms` in `MAAVO_HIP_KERNELS` |
| `src/engine/engine.h`, `engine.cpp` | the API of section 1, implemented at the end of `engine.cpp`. The park code is not touched. Shared state: `win_was_ms` and the `sample_row` message |
| `tests/test_gpu_window_ms.cpp`, `CMakeLists.txt` | the `window_ms` tests; quick-tier list |
| `src/tools/long/main.cpp` | `--mode mspasses` |
| `scripts/bench/m103_passes.sh` | the acceptance (c) batch |

- Not touched: `src/platform/windows`, `src/engine/prefill.cpp`, `src/kernels/hip/prefill_*`, `decode_mtp.hip`, `sampler.hip`, `src/server/*`.
