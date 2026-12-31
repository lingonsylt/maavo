# Review of V6 "thin shell" (r6, independent reviewer, 2026-12-23)
Reviewed: `v6/v6_final.patch` on 854ce9c, plus `v6/v6_fix1.patch` (by reading only).

## Verdict: ACCEPT (v6_final.patch + v6_fix1.patch), switch default off
- No kernel defect found. Bit-exact in everything that was run, including the end of a full 131072 KV.
- Gain in the replay, 4 process pairs per mode: headless -1.853 ms/round [-2.019, -1.687], monitors settings -1.918 [-1.937, -1.899].
- Left on the merged build: see the new log lines once (command below) and the full ctest.

## Findings, by severity
**F1 (medium, FIXED by v6_fix1.patch): the switch could be ignored without a word.** `src/engine/engine.cpp:2227` (v6_final). Nothing was logged for a file without a spec object (UD-IQ3_XXS) or with `MAAVO_NO_SPEC_KERNELS=1`,
and image sessions ran `decode_window_spec_img` although the log named the shell. The fix covers all three. Read, applies cleanly on v6_final; I did not build it.
 - The image line can be seen cheaply on the merged build: `MAAVO_SHELL_KERNELS=1 <build>/maavo_gpu_tests ^image_session` (16 s), then look for `_img has no shell build`. bin_fin cannot show it.
 - The IQ3 line needs a UD-IQ3_XXS file; I found none on this disk.

**F2 (low, claim): the author's phase census is of sh3, not of the delivered object.** sh3 also has pruned types and V6_SMEM. I repeated the census with the real switch (below). It changes part of the explanation.
Also, "0 VGPR spills, scratch 8 B" in NOTES is sh3. The delivered object has 0/15/0 spills and 12/140/8 B of scratch at N=2/3/4 (baseline 287/94/100 and 848/372/396 B).

**F3 (low, coverage): only regular UD-IQ4_XS text sessions gain.** The abliterated model, sessions with an image and UD-IQ3_XXS keep the old kernels.

**F4 (nit, about 0.05 ms at N=3): the N=3 grid barrier got slower**, 284 to 333 us per pass headless and 274 to 332 with the monitors settings. N=2 and N=4 did not. In the N=3 kernel the pointer to the barrier counter is spilled, and the poll loop
reloads it from scratch on every spin (seen in the disassembly; that this costs the 0.05 ms is my inference). Harmless for correctness, and already inside the measured gain.

**F5 (nit): stamps inside a phase are absent in the shell object** (`prof = nullptr` in `window_phase_fn`). v6_fix1 documents this and why `static` + `noinline, not_tail_called` must stay.

## Claim 1, switch off: CONFIRMED
- All 38 code objects: `.text`, kernel metadata and `.rodata` equal between bin_head and bin_fin (own unbundling and compare).
- I built the shell object from the patch: `.text` f14f8ef20921f097 = bin_fin = fin1.co. The tested, delivered and reviewed code are the same.
- `decode_window_phase.inc` equals the lines removed from `decode_window.hip`, apart from PHASE_* macros that expand to the old text.
- Host: same object name when the switch is unset. New options of `maavo-long` and `ab.py` default to the old behaviour. One unconditional change: `ab.py` no longer counts maavo-dashboard as a competitor.
- Cost when off: one more embedded object (1,566,144 bytes) and its compile time.

## Claim 2, bit-exact: CONFIRMED for what was run
- Author, checked by me in the logs: 15 cells / 3960 positions, 17 GPU tests, and q7 (chat/code/math through the switch): 9 of 9 hashes equal, switch line in every log.
- Mine (`ja.log`, `a/`), all through the real switch in bin_fin:
  - Full KV: ctx 131072, prompt 130920, windows up to position 131063. One hash (a9ec1d77345bcd1a, 144 positions) for N=2, 3 and 4, switch off and on.
  - `window_matches_sequential`, `window_rollback`, `window_long_context_topk`, `image_session_reuse_exact`: pass. The first covers mixed window sizes, the last covers park, spill, images and speculation on and off.

## Less work, a skipped barrier, stale data? Looked for, not found
1. **Calls:** 17 direct calls per kernel, no indirect call, no dynamic stack. Scratch in the metadata covers kernel frame + deepest callee (N=3: 64 + 72 <= 140 B). Scratch is smaller than in the baseline, so it cannot newly limit co-residency.
2. **Registers:** the caller relies on inter-procedural register allocation. Liveness over each kernel against what each callee writes: 102 call sites, no live register overwritten. `r6_ipra.py` prints v1 at every site;
   that is a false alarm (result of the exit atomic, read after a branch for an empty exec mask; traced in the N=3 kernel, same pattern assumed in the others).
3. **Wait counts:** LLVM's ABI wants all counters except the store counter at zero on return. 37 of 54 returns have a wait in the last 8 instructions. I did not prove for the other 17 that nothing is outstanding. Stores are
   waited for in `gsync`, after the call and before the arrival atomic.
4. **Barriers and atomics:** own static count, baseline against shell, at every N: atomics, glc loads and gl1 invalidations equal, `s_barrier` and gl0 invalidations never fewer. All 597 phases per pass ran in both arms.
   The extra grid barrier of the split-K attention comes back in the return value and is added to the target. An abort returns -1 and leaves the kernel, as before (read, not triggered).
5. **Constant memory:** in the optimized IR all 1207 constant-space loads of the phase functions take their address from PGlobalW, the PLayer table, constant tables or implicit arguments. The host uploads the first two once, at open.
   The expert table that refills write during a pass is read with agent-scope atomics, as before. LLVM AMDGPUUsage: constant memory must not change during a dispatch, and the caches are invalidated before each one.
6. **LDS:** 31480 B against 31472 B. The expert union kept from gate/up to down survives the calls. The lookup table is rebuilt in every gate/up and down call, never assumed.
7. **Tile heights:** the per-class constant equals `kind_rpw` for every kind.
8. **N=1 against N=2..4:** N=1 still comes from `decode_window.co`. All state is in the same global buffers, so mixing objects is what production already does.

## Gain against the phase-bench tax, for the delivered object
Own census (`jb.log`, `b/`; one lock hold, load at most 2.45; headless a b b a, monitors settings one pair), shell minus default, us per pass:

| mode | N | phases that phase_bench has | phase_bench tax | other phases | sum | host |
|---|---|---|---|---|---|---|
| headless | 2 | -1245 | -1523 | -99 | -1344 | -1358 |
| headless | 3 | -3113 | -2856 | -146 | -3260 | -3262 |
| headless | 4 | -2184 | -1522 | -275 | -2460 | -2474 |
| monitors | 2 | -1310 | -1523 | -55 | -1366 | -1362 |
| monitors | 3 | -2868 | -2856 | -154 | -3022 | -3008 |
| monitors | 4 | -2016 | -1522 | -257 | -2273 | -2261 |

- The phases explain the whole gain within 15 us per pass.
- **At N=2 the delivered object gains less than the tax.** At N=3 it is close, and part of the rest is phases that phase_bench does not measure. A real excess remains only at N=4, mostly in moe down, qkvz, stream preparation and
  the GDN step. The larger observed excess came from sh3.
- Mechanism: baseline spills are mostly gone, and each phase has its own schedule. That fits, but no hardware counter was read, so it is **plausible, not proven**.
- Not every phase gains: PLE inject +16 to +37 us, shared gate/up at N=2 +42 to +50 us.

## Recomputed numbers (own scripts, `recalc_n.sh`)
Verify pass, 32K int8, ms per pass, 95% t interval over process pairs (I use run means, ab.py run medians, hence small differences to the author):

| batch | N=2 | N=3 | N=4 | max load |
|---|---|---|---|---|
| headless _1, 3 pairs | -1.301 [-1.365, -1.236] | -3.198 [-3.235, -3.160] | -2.385 [-2.543, -2.227] | 2.88 |
| headless _2, 3 pairs | -1.279 [-1.393, -1.165] | -3.156 [-3.285, -3.027] | -2.362 [-2.512, -2.212] | 2.94 |
| monitors _1, 3 pairs, NOT counted | -1.265 [-1.451, -1.080] | -2.989 [-3.092, -2.885] | -2.256 [-2.347, -2.166] | 3.12 |
| monitors _2, 6 pairs, NOT counted | -1.328 [-1.351, -1.305] | -2.986 [-3.014, -2.958] | -2.289 [-2.311, -2.267] | 4.5 |

p90 falls as much as the median, so no tail is hidden.

Replay, ms per round, identical rounds in all four runs of each batch:

| batch | rounds | tokens | verify | draft | round | process pairs |
|---|---|---|---|---|---|---|
| headless 9400 | 1047 | 2095 | -1.787 | +0.021 | -1.765 | -1.741, -1.789 |
| headless 9500 | 1126 | 2339 | -1.967 | +0.026 | -1.941 | -1.926, -1.956 |
| monitors 9400 | 607 | 1346 | -1.928 | +0.020 | -1.908 | -1.914, -1.903 |
| monitors 9500 | 1145 | 2453 | -1.947 | +0.019 | -1.927 | -1.924, -1.930 |

- Headless 9400 had one load reading of 3.01, at a server start before the session. Read strictly it does not count; 9500 alone (load at most 2.92) then meets the rule for that mode.
- By window size the replay agrees with the verify-pass test, also in the monitors settings (seed 9500: -1.282 / -2.974 / -2.278). The uncounted monitors batches are therefore not needed.

## Draft time
Small but consistent: all eight a/b pairs are positive, +0.011 to +0.032 ms. Identical binaries differ by +0.002 and +0.012 (base1), and equal arms of seed 9400 by -0.013 to +0.009. The draft kernel is unchanged, the cause is unknown.
It is about 1% of the gain and already inside the round figure.

## Not checked
- v6_fix1 in a running engine; the UD-IQ3_XXS and abliterated paths with the switch (read only).
- The abort path on the GPU; a KV-guard build of the shell object; the last 8 positions of the KV in a window.
- A run with a screen attached: "monitors" here means the settings (119 slots, 52 workgroups).

## Reproduce
`ir.sh` builds the IR and object; `irload.py`, `as4.py`, `sync.py`, `r6_ipra.py` and `stack.py` read the IR or the disassembly (large intermediates deleted). GPU jobs: `ja.sh`, `jb.sh`. Numbers: `recalc_n.sh`.
