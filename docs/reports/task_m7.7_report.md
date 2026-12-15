# Task M7.7 report: what context depth adds to a speculative round

Result in one line: the cost was attributed, two kernel changes cut their target phases (top-k −105 to −130 µs per pass at 32K) but did **not** lower the time per pass or per round (N=1 got slower), so both are switched off by default. The 120 tok/s target at 32K was **not reached**: 113.31 tok/s measured on the final build (brief baseline 113.11). Nothing was committed and docs/archive/MASTER_PLAN.md was not touched.

Machine: RX 7800 XT, UD-IQ4_XS + MTP, F16 KV, ctx 131344, prefix prompt "depth", no other GPU job during any measurement.

## 1. Attribution (F16 KV, warm expert cache replay, `maavo-long --mode passes --prof`)

Method: the greedy continuation is generated once, the state is reloaded, and the tokens are replayed in windows of N. Each `eval_window` is timed. Per-phase times come from the in-kernel phase profile. Delta = 32K minus 4K, µs per pass.

| Item | N=1 | N=2 | N=3 | N=4 |
|---|---|---|---|---|
| host time per pass (mean), delta | +230 | +280 | +320 | +300 |
| QSA top-k blocks | +188 | +198 | +211 | +205 |
| QSA indexer scores | +57 | +98 | +141 | +179 |
| QSA attention | 0 | +6 | +16 | +14 |
| other phases (sum) | rest, within noise | | | |

- Merge barrier / split-K merge: not separable from the attention phase in this profile (inside "attention"); its delta is within the attention row above.
- Expert cache, fewer slots versus longer context: 178 against 188 slots at 4K gave the same round time, so slot loss is negligible. The 32K misses are content-driven: about 3.1 distinct missing experts per pass against about 0.03 at 4K, served over PCIe at about 65 µs each (link-bound), i.e. about 0.2 ms per pass. The cache half-life (30/60/125/250) did not change the miss rate. `--cache-thread 0` cannot be used for this experiment.
- Real spec rounds (k=2), 4K to 32K: verify +0.78 ms, draft +0.16 ms. The indexer (scores + top-k) explains about 0.3 ms of the verify delta, misses about 0.3 to 0.45 ms.
- Host time per pass is about 0.3 ms above the kernel phase sum, at both depths.
- Int8 KV (`--kv-int8 1`): **not measured** for the attribution or the final runs; only F16 was. "auto" and `--kv-int8 0` in the table below both ran the F16 layout.

## 2. What was tried

Both changes are kept in the source, compile-time switches, **default off**:

- `M77_TOPK=1` (`qsa_topk_fast` in window_common.h): top-k with 8-wide clamped loads, wave-scan emission, one histogram zero per pass. Top-k phase at 32K: 287 → 181 µs (N=1), 308 → 179 µs (N=2); at 4K +14 µs.
- `M77_SCORE=1` (`qsa_score_loop_multi`): one sweep over the pooled keys for all tokens of the window, with prefetch. Scores at N=3/4: about −33 µs per pass; no change at N=1; slightly worse at 4K.

Why they are off: with both on, per pass at 32K (3 alternating pairs, median of run means, ms; new vs reference):
N=1 10.54–10.64 vs 10.39–10.41 (worse by 0.15 to 0.23); N=2 13.88–13.98 vs 13.89–13.96 (same); N=3 17.09–17.18 vs 17.19–17.21 (−0.1); N=4 18.97–19.04 vs 19.63–19.64 (−0.6). The per-phase table shows the saved top-k time reappearing in the MoE phases (N=1: gate/up +67, down +83, router +19 µs; N=2: sum of other phases +110 µs), so the saving is not realised. The cause was not isolated (candidates: spill/code-size changes in the same kernel, 55 to 95 spills in `decode_window_n1`; miss service no longer overlapping). The real round at k=2, 32K, F16: new 19.28 ms against reference 19.33 ms (4K: 18.48 against 18.45). That is 0.05 ms, 0.3 %, not worth the N=1 regression, so the defaults were set back to the M7.1 paths (`M77_TOPK=0`, `M77_SCORE=0`).

Tried and not kept:
- 32-key register-cache top-k variant and guarded/branched loads: slower (cold instruction fetch and serialised dependent loads); removed.
- Cache half-life tuning, slot overrides (188/160/128), `--cache-thread 0`: no effect on misses or round time (diagnostic only).
- The two switches above (kept as opt-in A/B builds only).

## 3. Final numbers (build_m77, defaults, i.e. the HEAD kernels)

Depth script, `maavo-long --mode depth --lens 4096,32768 --ctx 131344 --n 256 --runs 3`, median of 3:

| Depth | KV | plain tok/s | spec adaptive tok/s | committed/round |
|---|---|---|---|---|
| 4K | auto | 97.95 | 117.73 | 2.143 |
| 32K | auto | 94.21 | 113.31 | 2.090 |
| 4K | `--kv-int8 0` | 97.56 | 117.94 | 2.125 |
| 32K | `--kv-int8 0` | 93.71 | 111.08 | 1.747 |

(Brief baseline: 116.91 / 113.11 spec, 97.97 / 94.21 plain; i.e. unchanged. The 32K spec figure varies with the accepted tokens per round, 1.76 to 2.18 over the runs.)
`scripts/bench/quick.sh build_m77 m77`: plain 101.73, spec 135.13 tok/s (median of 3 prompts, exact: yes); 16K prefill 3046 tok/s; 32K depth plain 88.97, spec 114.54, exact yes. All outputs equal plain greedy.

## 4. Correctness (final build, defaults)

- `ctest -L full` in the documented two chunks: both pass (9 of 9, then 3 of 3; 94.8 s and 762.6 s).
- KL gate (`maavo-run --kl-base bench/results/m2.3/ref-f32/base.kld`): mean KLD 0.012322 (limit 0.021615), top-1 97.5769 % (limit 96.590 %). Pass.
- Needles at 32K (depth 0.1, 0.5, 0.9): 3 of 3 found.
- Bit-identity of the opt-in paths versus the reference (`m73_parity.sh`, `m72_exact.sh`) was **not run**, because the opt-in paths were not kept as defaults. They must not be enabled before that is done.
- `maavo_gpu_tests` was only run on the default build; the opt-in builds were not run through ctest.

## 5. Other code changes

- `src/engine/engine.cpp` + `window_params.h`: new `kQsaTopkMaxBlocks = 33792` and a guard that throws "unavailable: max_ctx ... exceeds the 135168 positions the window kernel top-k bitmaps hold" for contexts the (opt-in) bitmap top-k cannot hold. The guard applies in every build, so it is a behaviour change for max_ctx above 135168 (the supported maximum is 131344, so no change for the supported setups). Say if you want it only active with `M77_TOPK=1`.
- `M77_STAMP=1`: diagnostic in-kernel stamps for WG 0 in the top-k (default 0, printed by `--mode passes --prof`).
- `M77_SB` (default 4): blocks per wave and iteration, only used with `M77_SCORE=1`.
- No debug environment variables were added; the switches are compile-time (`MAAVO_HIP_DEFS`).

## 6. Open items

1. Expert-miss overlap: about 3.1 distinct misses per pass at 32K cost about 0.2 ms per pass (link-bound). Fix needs next-layer expert prediction plus prefetch (plan D5). It is the largest remaining depth-dependent item.
2. Why the top-k saving does not show in the pass time (MoE phases get slower by about as much). Needs an isolated experiment (e.g. an artificial delay in the old top-k, or a spill-free variant) before more kernel work in this phase.
3. Host overhead about 0.3 ms per pass above the kernel sum, at both depths.
4. Int8-KV attribution table, not run.
5. The 120 tok/s target at 32K is not met. Also acceptance (tokens per round) varies by run at 32K, so differences below about 0.05 ms per round are not measurable with this script.

## 7. Files changed

Source: src/kernels/hip/window_common.h, decode_window.hip, decode_mtp.hip, window_params.h, src/engine/engine.cpp, src/tools/long/main.cpp (new modes/options `--mode passes`, `--ns`, `--fixk`, `--warm`, `--cache-halflife`, "rounds:" and policy lines).
Scripts: scripts/bench/m77_run.sh, m77_rounds.sh, m77_phase_table.py.
Results: bench/results/m7.7/, bench/results/quick/m77/. Local build dirs: build_m77, build_m77_base, build_m77_ref, build_m77_stamp, build_m77_stampf, build_m77_tk.
