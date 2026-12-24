# V4: fused hyper-connection phases (hcf3) on the shell kernels

**Result: the verify pass is 0.44 ms (h) and 0.47 ms (m) faster per round, and the KL test of the decode kernels shows no loss (the limits are met). Behind `MAAVO_HC_FUSED=1`, default off. Reviewed: `review_v4.md`.**

Raw data: `R` = `bench/results/vp26/V4`. Base: main d6a545c. Patch: `R/v4_final.patch` (uncommitted diff of the worktree). Binaries of this state: `R/bin_fin2`.
The speed and KL runs used the same kernels on 504d1bf + V6's two patches; the `.text` of both fused objects they ran is unchanged (d7eefd93, e51d95e2).

## Result

Real passes, 32K, `--ctx 131344` (int8 KV), A = V6 shell, B = V6 shell + hcf3, 3 a b b a rounds (6 pairs) per mode, d = B - A in ms per pass with the 95% t interval:

| Mode | N=2 | N=3 | N=4 | Weighted | Max load |
|---|---|---|---|---|---|
| h (60 WGs, 185 slots) | -0.448 [-0.509, -0.387] | -0.361 [-0.397, -0.325] | -0.495 [-0.521, -0.468] | **-0.442 [-0.486, -0.397]** | 2.61 |
| m (52 WGs, 119 slots) | -0.481 [-0.531, -0.431] | -0.402 [-0.454, -0.351] | -0.474 [-0.521, -0.426] | **-0.466 [-0.513, -0.419]** | 2.78 |

- Raw: `R/ab/s2h`, `R/ab/s2m` (.json, .txt, one log per process), `R/logs/s2.log`, load log `R/logs/s2_running.log`.
- Rule set before the run: weighted gain of at least 0.3 ms/round in both modes, interval excludes zero, no N slower. Met.
- Weights = window sizes of V6's eight replays per mode, fixed before the run (`R/mix.py`): h 0.5992 / 0.1868 / 0.2140 (8692 rounds), m 0.4663 / 0.1547 / 0.3790 (7008 rounds).
- "Per round" here is the verify pass weighted by that mix. No server replay has measured it; measure it with the total.
- Expert misses per pass were nearly equal in both arms (largest difference 0.48 per pass, B higher), so they do not explain the gain.

First attempt, reported for completeness (`R/ab/s1h`, `R/ab/s1m`): h -0.426 [-0.470, -0.383], m -0.468 [-0.500, -0.436]. m was INVALID (started at load 4.46). h started at 2.16, but 87 of 170 samples were above load 3 (peak 5.34). The repeat was fixed as the deciding run before it started. The source of the load is unknown.

On the old kernel, same weights (`R/ab/p6h`, `p6m`): h -0.399 [-0.411, -0.386], m -0.372 [-0.386, -0.358].

## What changed

`src/kernels/hip/hc_fused.h`, switch `V4_HCF` (default 0):

- **Prep + down in one phase.** z = 1/4 sum_s sc_s D_s(g_s * H'_s) is linear, so the RMS factor is applied after the products. One wave owns 128 channels of the four streams and a few rows, keeps the activations as floats in registers and publishes its sums of squares as tagged 64-bit records. One grid barrier per half layer is gone.
- **Up phase** (Q6_K): all loads are issued first, one or two tiles of a workgroup are computed together. Other types take the generic `hcf_up` (the head matrix is Q8_0).
- **Not bit-identical** to the int8 path, so every window kernel a session can meet changes together:

| Windows | Object with the fused phases | Form |
|---|---|---|
| N=1 | `decode_window_hcf` | monolith |
| N=2..4 | `decode_window_spec_shell_hcf` | shell |
| several sessions, N=1..4 | `decode_window_ms_shell_hcf` | shell (new) |
| images, N=1 | `decode_window_img_hcf` | monolith |
| images, N=2..4 | `decode_window_spec_shell_img_hcf` | shell (new) |

- **Host:** `MAAVO_HC_FUSED=1`, default off, needs `MAAVO_SHELL_KERNELS=1`. All five objects are used or none (`hc_fused_objects_of` in `src/engine/file_variant.h`). None, with a log line, when the file uses other window kernels (abliterated, UD-IQ3_XXS), a trunk or head hc down matrix is not Q8_0, the shell build is not active, or the build lacks one of the objects.
- **Shell for the multi-session and image windows:** only V6's `#error` had to go; the per-pass tables are workgroup variables, so the phase functions can read them. These shell builds exist only with the fused phases.
- The MTP draft kernels keep their own phases. They only propose tokens.

## Quality: KL on the decode kernels

`R/kl.sh`, 20470 positions, 4 tokens per pass. Rule written before the runs: mean KLD at most 5% above default, top-1 at most 0.15 points below. **Passed.**

| Kernels | Mean KLD | p99 | Max | Top-1 | Raw |
|---|---|---|---|---|---|
| default (shell) | 0.007287 | 0.144669 | 2.925077 | 98.1681% | `R/logs/kl_default_n4.log` |
| fused | 0.005586 | 0.103267 | 2.126231 | 98.4270% | `R/logs/kl_fused_n4.log` |

It covers the N=4 text windows. The other text windows give the same logits (hashes below). The KL context is 4096 tokens.

**The documented command did not test this.** `maavo-run --exec window --coop --kl-base ...` sends each chunk through the batched prefill; `bench/results/m7.12/kl.log` shows "launches per token 0". The value 0.012239 / 97.6063% belongs to the prefill, and any decode change passes that gate without being run. For decode kernels:

    maavo-run --model <gguf> --exec window --coop --prefill teacher --kl-window 4 --kl-base bench/results/m2.3/ref-f32/base.kld

`--kl-window` is new; without it one token goes through per pass. The runs took 179 s and 175 s. Corrected in `docs/design/m7.14_decode_redesign.md`. `docs/archive/MASTER_PLAN.md` is not touched and still quotes the prefill value.

## Checks

| Check | Result | Raw |
|---|---|---|
| `.text` of the 39 objects V6 delivered, against V6's build | equal | `R/logs/text_v4b.txt`, `text_v6.txt` |
| Logit hashes N=1..4, chat_1 / code_1 / math_1 | one hash per prompt; chat_1 equals the old-kernel hcf3 hash | `R/logs/s3.log` |
| Logit hashes N=1..4 at 32K, int8 KV, h and m | one hash per mode. h and m differ from each other, as they do with the default kernels (`v6/exact/h32_default.txt`, `m32_default.txt`) | `R/logs/s3/long_*.log` |
| GPU tests, switches on: `^window_` / `^image_session` / `^spec_` / `^sched_` | 6 / 1 / 3 / 6 ran, 0 failed, 0 skipped, fused line in every log | `R/logs/t1.log`, `R/logs/t1/` |
| of these, multi-session against solo passes | logits bit-identical, UD-IQ2_XXS and UD-IQ4_XS (int8 KV, about 4K and 32K) | `t1/on_window_.log` |
| of these, image session | speculative = plain token ids | `t1/on_image_session.log` |
| GPU tests, switches off: `window_matches_sequential`, `window_ms_exact_quick`, `image_session_reuse_exact` | 3 ran, 0 failed | `t1/off_*.log` |
| Refusal on the real abliterated and UD-IQ3_XXS files | both run with the default kernels and log the reason | `t1/refuse_*.log` |
| CPU tests `maavo_tests variant` | 9 ran, 0 failed (each missing object is refused) | |

Static, N=2/3/4, V6 shell -> with hcf3: VGPR spills 0/15/0 -> 13/17/9, scratch 12/140/8 -> 96/384/56 bytes, `s_barrier` 160/158/156 -> 157/155/153, LDS 31480 bytes in both. The new scratch accesses sit mainly in the N=3 up phase (131 loads, 77 stores); the fused down phase has none.

### Multi-session passes: shell against monolith

Both arms with the fused phases, m (52 WGs, 119 slots), 8K, int8 KV, a b b a, max load 2.80. d per pair in ms per pass, 2 rounds of 40 passes per process:

| Configuration | Monolith (a1, a2) | Shell (b1, b2) | d of the two pairs |
|---|---|---|---|
| 1 session, 4 tokens | 20.917, 20.942 | 18.556, 18.602 | -2.361, -2.340 |
| live + 1 session, 2 tokens each | 23.131, 23.160 | 20.525, 20.527 | -2.606, -2.632 |
| 2 parked sessions, 2 tokens each | 24.645, 24.730 | 22.016, 22.011 | -2.630, -2.718 |
| 4 sessions, 1 token each | 24.967, 25.021 | 22.232, 22.237 | -2.735, -2.784 |
| control: solo windows (same object in both arms) | | | -0.065 to +0.039 |

VGPR spills N=1..4: 201/179/233/154 -> 13/13/17/12. This is the gain of the shell form alone. The fused phases against today's `decode_window_ms` were not measured, h was not measured, and the image shell was not timed. Raw: `R/logs/t2.log`, `R/ms/`.

### N=1

| Mode | d (4 pairs) | Misses per token, A -> B, run 1 | Samples above load 3 |
|---|---|---|---|
| h | -0.075 [-0.114, -0.036] | 1.44 -> 0.75 | 46 of 113 (peak 3.93) |
| m | -0.267 [-0.302, -0.233] | 15.64 -> 12.69 | 5 of 106 (peak 3.03) |

Do not read this as a gain. The arms generate their own text, the texts differ, and B missed the expert cache less often. In m, the two runs of arm A differ by 4.76 misses and 0.309 ms, so B's 2.95 fewer misses explain roughly 0.19 of the 0.267 ms. What it supports is "no sign that N=1 is slower". `ab.py` calls both batches valid because it tests only the starting load. Raw: `R/ab/n1h`, `R/ab/n1m`.

## Rejected

- **hcf1** (prep + down only), old kernel, h, 2 rounds: -0.208 / -0.343 / +0.352 ms, only N=3 resolved. hcf3 includes it. Patch: `R/old/hcf3_on_504d1bf.patch`.
- **Memory barriers between the LDS loads of the up phase**, against the N=3 spills: spill counts unchanged, dropped.

## Not verified

- Server replay in either mode.
- Speed at any depth other than 32K (solo windows) or 8K (multi-session).
- Speed of the image windows.
- Image windows against text windows for the same text: no existing test compares them.
- KL of the multi-session and image objects themselves; they share the phase code, and the multi-session logits equal the solo ones.
- Full ctest.
