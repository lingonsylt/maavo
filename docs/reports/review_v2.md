# Review of V2 (r2): V2 steps d and e (fused sampled round, confidence gate in the kernel)

Reviewed: bb642e3 against ed7dcb4 (branch vp26-stack). Date 2026-12-24. Line numbers are those of bb642e3.

## Verdict

- **Step d: accept after fixes** (F1, F2).
- **Step e: accept.** I found nothing wrong in it. It shares F1 and F2 with d, because it is only reachable through d.

I found no case in which the fused round changes a token, the distribution or the engine state. F1 concerns recovery after an error, F2 wrong statistics. Both apply only with the switch on.

## Findings

### F1 (medium): an error inside a fused round disables the engine until it is reopened; the ordinary path recovers
- `src/engine/engine.cpp:3054` (`round_wait` throws after a barrier timeout) is called while the expert-cache pass is open, both for the draft (guard at 3136) and for the window.
- `ExpertCache::PassGuard` then calls `pass_abort()`, which poisons the cache (`expert_cache.cpp:221`). `cache->check()` throws for every later request, and `reset()` does not clear that.
- The ordinary path closes the pass first and throws afterwards (`engine.cpp:2593, 2932, 3352`). The server resets the engine and the next request works.
- The host's reads of the engram and embedding rows (`gather`, from 3150) also moved inside the open draft pass. A read error there now poisons the cache too. In `eval_window` they run before the pass opens.
- A timeout is rare (30 s), but the plan records one that came from a paused GPU, not from a kernel bug.
- Fix: in `round_wait` the stream is already known to be idle when it throws, so the pass can be closed there without records. For a `gather` error: keep the exception, wait for the stream, close the pass, then rethrow.
- Found by reading. Not provoked, as instructed.

### F2 (low, but visible in production logs): the server's window statistics are wrong with the switch on
- `++st.win_calls` and the page-fault counts sit inside `if (!rnd.verify)` (`engine.cpp:3268-3292`), so fused windows are not counted.
- Confirmed in `v2/st2`: `dec_windows` is 0 in every turn I listed of hb1 and mb1, and equals `dec_rounds` in ha1. `dec_gather_minflt` is also 0 in hb1 and mb1, against 547 to 9643 in ha1. A reader sees "no page faults", which was not measured.
- Fix: count the window in both paths, and either measure the faults in `sampled_round` or leave the fields out.

### F3 (low): the KV overrun guard does not cover the new draft kernel
- `kvg_push` (`engine.cpp:1329`) and `kvg_poll` (1339) do not include `rnd.mmod` (`decode_mtp_smp`). In a build with `MAAVO_KV_GUARD=1` its violations are counted on the device and never read, so a guard run would pass without having checked the fused draft.
- The host-side `kv_check` in `sampled_round` is in place. Normal builds are not affected.

### F4 (low): `MAAVO_ROUND_OPTS` is parsed without a check
- `engine.cpp:1710`: `abc` gives 0 and unknown bits are ignored. The log line appears only for a non-zero mask and with verbose on. V3 was made strict for the same reason. The test bit 1024 is also accepted in production.

### F5 (nit)
- Rounds with an empty residual are no longer added to `sampler_residual_empty()` (`engine.cpp:3239`; the ordinary path counts at `sampler.cpp:280`). Nothing in src, tests or bench calls that function today.
- The report lists "greedy request" among the counted reasons. Greedy requests without penalties never reach the counter (`spec.cpp`: `sampled && !fused`). Rounds without a draft at the context limit and passes shared by several sessions are not counted either.
- The fused path does not call `prestage_take`. A leftover prestage job could then write slot 0 while the fused round fills it. That needs `--engram-prestage` (off by default) and an ordinary round that failed before its window.

## Answers to the objections

1. **Waiting and pinned memory: no defect found.**
   - No kernel waits on pinned memory or on the host. Kernels poll only their own barrier counters in VRAM. A descheduled host makes the round slower and nothing else.
   - The host waits for a 64-bit tag that contains the round's sequence number, so values of an earlier round cannot match. Drafts the gate skipped keep an old tag and are never read.
   - The tag is written last, as a system-scope release store. LLVM's GFX10-GFX11 table requires `s_waitcnt` on loads and stores before it. The other workgroups' mail writes are completed by their own release fence before the grid barrier. The host reads with acquire.
   - Memory type: AMD's page contradicts itself about `hipHostMallocDefault` (the table says fine-grained, the footnote says coarse-grained when `HIP_HOST_COHERENT` is unset). This matters because kernels now read `h_Hw`, `h_engw` and `h_emb` directly. I measured it on the installed runtime: default and coherent both give fine-grained memory, only the non-coherent flag gives coarse-grained (`memprobe.log`).
   - The sleep only affects time. It is at most 8 ms, and an overslept wait halves the estimate.
2. **Verification queued before the host knows the drafts: this does not happen.** The host has received every draft and has fixed k before it launches the window, and the verification is launched after the window. Cancel, stop token, context limit and yield are checked only between rounds, as before. After the verify tag the verification kernel touches only its own barrier counters, so a following reset, park or prefill meets no kernel that still uses shared data. The later copies I followed use the same stream or synchronise it first.
3. **Timeout or overflow in the middle.** After a timeout every workgroup leaves, no tag appears, and the host notices that the stream is idle, clears the control blocks and throws. I see no path that leaves a kernel spinning. The consequence is F1. An overflow repeats the affected part with the same seed and indices, so the draws are the same.
4. **Candidate limit: exact.** The list contains every element at or above a lower bound of the k-th largest value. If more than 256 qualify, the ordinary path repeats the work and gives the tokens it would have given anyway. The fallback therefore cannot bias the output, whatever triggers it. The trigger is the row's logits, not the draw from that row.
5. **Cut catch-up: complete.** K, V, the indexer rows and the pooled rows are all written by phase W_Q2, after which the cut step stops. Route records of cut steps are missing on purpose; they only feed the cache policy. My tests compare all K, V, indexer and pooled rows of the MTP block bit for bit.
6. **Sampler functions.** The move is text-only, and `sampler.co` has unchanged machine code (author's `textcmp.txt`, not repeated by me). By reading: ties, -0 against +0, top_k 1, top-p edges, min-p and very low temperature follow the same rules in both. `draft_rows` and `n_vocab` must be multiples of 4, which is checked, so request rows at the end of the list are inside the last slice. **NaN logits are the one difference**: the ordinary sampler lets them into the top-k, the new one drops them. They would mean a broken model pass.
7. **Two paths.** Fused: window mode, reduced draft head, top_k 1 to 48, no penalties, no images, experts not Q8_0, no audit or profiling. Everything else is ordinary, logged once per reason and counted, apart from F5. Moving between the paths in one conversation gave no difference (tests below).

**Switch off (claim 3).** The changes in `decode_mtp` are neutral by reading: the template with one part, `cut_catch` 0 and the `V2_*` macros at 0 give the old steps. The added `cur = 0` for catch-up steps only repeats the value it already had. Coverage is indirect. The exactness tests compare the new object with itself; the link to the old one is `rps12h` (old binary against the pre-stack build with mask 12, 755 equal rounds, checked twice). The drafts are only proposals, so an error there could cost speed or change a seeded sample, not the distribution. One other visible change with the switch off: a log line when the full draft head ignores the V7 options.

## What I ran

Tests in `r2_tests.patch` (on bb642e3), binary `gt_r2`, log `g1.log`, one GPU job, 70.9 s of tests:

| test | content | result |
|---|---|---|
| `r2_stop_in_round_next_request` | request ends by callback, cancel or end token after 2 to 10 tokens; the next request follows at once with one of five sampling settings; gate off and 0.5/0.25; 512 request rows; also with forced overflow | 104 cases, 74 of them end inside a round, 544 fused rounds, 110 repeated, **0 mismatching** |
| `r2_sessions_alternate` | two sessions change places through the park pool every 1, 2 or 3 rounds; one also changes between fused and ordinary rounds | 24 compared, 453 switches, 382 fused, 77 repeated, 140 ordinary, **0 mismatching** |

Compared with all options off: tokens and the full engine state including the MTP block, bit for bit. The first test also compares round statistics and the reused prefix.

- `decode_mtp_smp` and `round_ops` compiled by me from bb642e3 have the same machine code as the tested ones in `v2/bin/stack`. For the other kernels my test binary uses the author's compiled objects.
- The new draft kernel needs the same LDS and register count as `decode_mtp`, so it fits the grid in the same way.
- I read the result lines of t1 to t5: they match the report (504 runs with 0 mismatching; peeking control +6.47).

## Not checked

- The timeout path and F1 were read, not run.
- The state comparison ran only on the small IQ2_XXS test model, and I did not check whether it used the expert cache. For the cache mode of the production model the evidence is the author's token comparison (f5, st2).
- Spill to disk, the Q8_0 image variant, plain launches of the fused kernels (mask 28), and a guard build.
- No timing. I did not recompute claim 2, as agreed.

## Sources

- HIP coherence control: https://rocm.docs.amd.com/projects/HIP/en/docs-7.2.4/how-to/hip_runtime_api/memory_management/coherence_control.html
- LLVM AMDGPU usage, release 20, "Memory Model GFX10-GFX11": https://raw.githubusercontent.com/llvm/llvm-project/release/20.x/llvm/docs/AMDGPUUsage.rst

## After the review

F1 to F5 were fixed by the author (stack/f.patch). The fixes were read, and the author's failure test, the tests of this review and `quick_spec_round_opts` pass (v2/stack/t6.log). The failure test injects the errors after the kernels have ended; a real barrier timeout on the GPU was not provoked. The guard build of `decode_mtp_smp` was compiled, not run.
