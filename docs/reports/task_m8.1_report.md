# Task M8.1 report: what the Unsloth DFlash drafter would give (CPU study)

Status: **done** (all five deliverables). CPU only, 4 threads, no GPU or HIP call. Spec: `docs/spec/dflash.md`.

## 0. Verdict (short)

- The drafter in the file is **DFlash2** (RadixArk `Qwen4-35B-A3B-Dflash2`), not plain DFlash: a 5-layer Q8_0 block (420 MB) that conditions on the target's layer inputs 20/24/28/32/36 and drafts 7 tokens in **one** forward, then picks them with a learned top-16 selector walk. It is implemented as an F32 CPU reference and verified (section 3).
- **Acceptance (UD-IQ2_XXS, 12 prompts, 8556 positions, greedy):** E[accepted+1] at N=4 is chat 2.233 / code 2.483 / math 3.225 / multilingual 2.407. At equal N it is **below the updated MTP of the IQ2_XXS file** for every task type and every N<=5 (e.g. chat N=4: 2.233 against 2.689). It only reaches MTP-like numbers on math at N=8 (4.696, MTP has no N>5 data).
- **With the measured per-pass curve (8.462/11.165/14.260/16.899 ms for N=1..4, N>4 extrapolated) DFlash2 does not beat MTP.** Best fixed N, full head, draft cost 1.2 ms: chat 131.6, code 140.9, math 179.8, multilingual 137.1 tok/s (plain 118.2). M5.2 measured MTP: about 141 / 144 / 177 / 144. With the reduced V=32768 head: 129.4 / 135.8 / 170.6 / 135.6.
- It pays off only if (a) the verify pass becomes flat in N (upper bound: 266 / 307 / 486 / 290 tok/s at 1.2 ms, **not achievable so far**, M3.8/M3.9 failed to flatten it), or (b) a confidence-adaptive window is used, which brings it to roughly the level of the MTP formula (153 / 157 / 201 / 157), not above it.
- **Recommendation: do not build DFlash2 on the GPU now.** Reconsider only if the verify pass cost per extra token drops well below the measured +2.6 to +3.1 ms. Separate finding that matters more today: the **UD-IQ4_XS file carries the older MTP release** (section 7); grafting the updated MTP into it should be tested before anyone concludes MTP is weak on IQ4_XS.

## 1. Download and file

`~/ai/models/gguf/unsloth-qwen4/MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf`, 431,124,544 B (tensor data 420,172,800 B), sha256 `641fb7844ce537112ac48b6a73d24dc5069eddb206e8a4f9e2fe21511640546c` (stored in `...Q8_0.gguf.sha256`, equal to the Hugging Face LFS oid; checked 2026-12-12). Also fetched: `README.md`, `DFLASH_NOTICE`, `DFLASH_LICENSE` (Apache-2.0), `graft_mtp.py`. `huggingface.co` did not resolve on this machine; I resolved it over DNS-over-HTTPS and pinned the address with `curl --resolve` (TLS still validated). No system setting was changed.

## 2. Architecture (details and sources in `docs/spec/dflash.md`)

- 5 layers, n_embd 2048, FFN 6144 SwiGLU, 16 query / 2 KV heads, head dim 128, RoPE NeoX base 1e7, sliding window 2048 on all layers, **causal** block attention, trained block 8 (anchor + 7 mask tokens, mask id 248077), dynamic depthwise conv (kernel 2, group 16) in every layer, selector rank 256 / top-k 16.
- **Shares the target's `token_embd` and output head** (no own copy, full 248,320 vocabulary).
- Context: the target's layer inputs at layers [20,24,28,32,36], each collapsed from the 4 hyper-connection streams by the **plain mean** (llama.cpp `hc_stream_mean`), concatenated (10240 floats), `fc` + rmsnorm, then per layer `wk/wv`, per-head k_norm, RoPE. Computed once per accepted target position; rejected positions leave nothing in the drafter, so **no drafter rollback**.
- Selector (greedy walk over the top-16 candidates per position with predecessor/successor tables and a gate) gives the drafts and a confidence 1/Σexp(s−smax).
- Because attention and conv are causal, **one forward of the 7-draft block serves every verify window N<=8** (the first N−1 drafts equal those of a block of N).
- Verification is ordinary greedy: accepted prefix + 1 token. The GDN state rollback of M3.4/M5.2 applies to the target, as for MTP.

## 3. Correctness evidence

The implementation is `src/cpu/ref/dflash.{h,cpp}` (F32). There is no reference tensor dump of the drafter, so the evidence is functional:

1. **End-to-end cross-check against llama.cpp** (MIT; built CPU-only in `build_m81_llama`, `llama-speculative-simple --spec-type draft-dflash2 --spec-draft-n-max 7 --spec-draft-p-min 0 --temp 0 --top-k 1`, same IQ2_XXS file and drafter, prompt `math_1`). llama.cpp's trajectory diverged from my F32 trunk after about 35 tokens (a near-tie in the quantized CPU path), so my drafter was **scored on llama.cpp's own generated tokens** (teacher-forced, `bench/results/m8.1/llama_xcheck/`), rounds replayed from the same anchors: **41 of 45 rounds accept exactly the same number of drafts; total accepted 114 (llama.cpp) against 117 (mine)**. The 4 differing rounds (llama.cpp vs mine): 1 vs 6, 0 vs 3, 7 vs 4, 3 vs 1. Differences are expected from F32 against llama.cpp's quantized-activation CPU kernels; I did not separate that from a small bug, so treat this as "agrees closely", not "bit-identical". Only one prompt, 45 rounds.
2. **Feature ablation** (IQ2_XXS, 300 positions, full head; `ablate_chat_1.*`, `ablate_math_1.*`): the right feature construction is clearly the best, wrong ones collapse acceptance:

| variant | chat_1 first draft accepted / E[acc+1, N=8] | math_1 first draft accepted / E[acc+1, N=8] |
|---|---|---|
| mean of 4 streams (used) | 73.0% / 2.937 | 85.0% / 4.290 |
| stream 0 only | 62.0% / 2.193 | 69.3% / 2.803 |
| stream 3 only | 23.3% / 1.300 | 40.3% / 1.643 |
| features shifted by one position | 52.7% / 2.140 | 63.7% / 2.957 |
| zero features (no target context) | 3.7% / 1.037 | 2.3% / 1.027 |

   Zero features give near-zero acceptance, so the drafter really works from the injected context. That the plain mean is what RadixArk trained with stays **[OPEN]** (spec section 9); the cross-check above and this ablation are the evidence.
3. Loud failures: the loader rejects unsupported variants and unexpected tensor counts (81 tensors = 6 + 15 per layer).

## 4. Acceptance: DFlash2 against MTP

Method (as M5.1): greedy generation reusing the M5.1 trunk caches (token ids and trunk argmax) of the 12 prompts, thinking-mode traces. A round at position p has anchor x_p; L = number of leading drafts equal to the trunk's greedy continuation; E[acc+1 | N] = 1 + mean(min(L, N−1)). Selector walk values; plain argmax in brackets. 2139 positions per task type (IQ2_XXS), 713 per type (IQ4_XS, one prompt per type). MTP = M5.1, k = N−1, available to N=5.

### 4.1 UD-IQ2_XXS (primary), full head

| type | N=2 | N=3 | N=4 | N=5 | N=6 | N=7 | N=8 |
|---|---|---|---|---|---|---|---|
| chat DFlash2 | 1.627 (1.618) | 2.004 (1.977) | 2.233 (2.185) | 2.374 (2.313) | 2.467 (2.393) | 2.527 (2.443) | 2.568 (2.475) |
| chat MTP | 1.770 | 2.318 | 2.689 | 2.952 | - | - | - |
| code DFlash2 | 1.705 (1.699) | 2.178 (2.135) | 2.483 (2.395) | 2.691 (2.554) | 2.822 (2.640) | 2.911 (2.689) | 2.968 (2.718) |
| code MTP | 1.808 | 2.433 | 2.902 | 3.262 | - | - | - |
| math DFlash2 | 1.868 (1.861) | 2.610 (2.568) | 3.225 (3.138) | 3.729 (3.588) | 4.138 (3.933) | 4.459 (4.187) | 4.696 (4.363) |
| math MTP | 1.934 | 2.779 | 3.534 | 4.196 | - | - | - |
| multilingual DFlash2 | 1.673 (1.673) | 2.120 (2.102) | 2.407 (2.360) | 2.587 (2.516) | 2.698 (2.612) | 2.759 (2.663) | 2.800 (2.696) |
| multilingual MTP | 1.824 | 2.460 | 2.939 | 3.298 | - | - | - |

Standard error of the mean accepted per type is 0.040 to 0.054 (positions treated as independent, so this is understated). The selector walk beats plain argmax by 0 to 0.6% at N=2, up to 7.6% at N=8 (math).

Per prompt (N=2 / 4 / 8): chat_1 1.809 / 2.851 / 3.599, chat_2 1.457 / 1.711 / 1.773, chat_3 1.616 / 2.136 / 2.331, code_1 1.750 / 2.641 / 3.199, code_2 1.712 / 2.499 / 3.079, code_3 1.654 / 2.310 / 2.626, math_1 1.867 / 3.199 / 4.555, math_2 1.846 / 3.128 / 4.473, math_3 1.891 / 3.348 / 5.060, ml_de 1.769 / 2.763 / 3.356, ml_sv 1.666 / 2.405 / 2.805, ml_zh 1.585 / 2.053 / 2.238. The spread between prompts of one type is large (chat 1.77 to 3.60 at N=8), larger than the DFlash2 against MTP gap in some cells.

P(accepted = a), full window of 7 drafts: chat a=0 37.3%, a=7 4.0%; code 29.5% / 5.7%; math 13.2% / 23.7%; multilingual 32.7% / 4.1% (full table in `bench/results/m8.1/ud-iq2_xxs/summary.md`). About 37% of chat rounds accept no draft at all.

### 4.2 UD-IQ4_XS (secondary, one prompt per type, 713 positions each)

| prompt | N=2 | N=3 | N=4 | N=5 | N=8 | MTP (M5.1, this file) N=2 / 3 / 4 / 5 |
|---|---|---|---|---|---|---|
| chat_1 | 1.792 | 2.384 | 2.804 | 3.066 | 3.387 | 1.911 / 2.464 / 2.656 / 2.703 |
| code_1 | 1.742 | 2.243 | 2.561 | 2.766 | 2.989 | 1.853 / 2.309 / 2.448 / 2.489 |
| math_1 | 1.860 | 2.578 | 3.156 | 3.610 | 4.408 | 1.948 / 2.585 / 2.863 / 2.936 |
| ml_de | 1.763 | 2.321 | 2.719 | 2.989 | 3.360 | 1.884 / 2.395 / 2.541 / 2.574 |

On this file the picture reverses at N>=4 (DFlash2 above MTP), but the MTP numbers are the **degraded MTP of this file** (section 7). A single prompt per type: a ±0.05 to 0.09 band and prompt-specific. IQ4_XS needs its own verify-pass curve, which does not exist, so there is **no tok/s projection for IQ4_XS** (the projection tables below use the IQ2_XXS curve).

### 4.3 Reduced candidate head (V most frequent tokens), IQ2_XXS, E[acc+1] at N=4 / N=8

| type | V=4096 | V=8192 | V=16384 | V=32768 | full |
|---|---|---|---|---|---|
| chat | 1.878 / 2.053 | 1.998 / 2.250 | 2.114 / 2.416 | 2.168 / 2.489 | 2.233 / 2.568 |
| code | 1.846 / 1.944 | 1.992 / 2.149 | 2.233 / 2.508 | 2.363 / 2.741 | 2.483 / 2.968 |
| math | 2.579 / 3.250 | 2.751 / 3.558 | 2.900 / 3.863 | 3.088 / 4.335 | 3.225 / 4.696 |
| multilingual | 2.038 / 2.216 | 2.202 / 2.511 | 2.332 / 2.710 | 2.381 / 2.767 | 2.407 / 2.800 |

Ranking from the M5.1 corpus (`bench/results/m5.1/rank_corpus.i32`). Because the drafts do not feed back into the block, the reduced head costs no extra passes; it only restricts the candidates. V=32768 loses about 1% (multilingual) to 5% (code) of E at N=4 against the full head (chat 2.9%, math 4.2%).

### 4.4 N = 9..16 (off-label)

The model was trained with block 8 and llama.cpp clamps drafts to 7, so N>8 is **not supported**. I ran block 16 anyway on three prompts (IQ2_XXS, 705 positions each, V=248320 selector, `b16_*`) only to see where it saturates: E[acc+1] at N=8 / 10 / 12 / 16 is math_1 4.540 / 4.790 / 4.928 / 5.026, chat_1 3.565 / 3.657 / 3.675 / 3.677, code_1 3.189 / 3.238 / 3.255 / 3.257. Beyond N=8 the gain is at most +0.49 (math) and 0.0 to 0.1 elsewhere, so a longer block would not change the conclusion. These are untrained-extrapolation numbers on one prompt each; the N=8 values are 8 positions fewer than the main run (no trunk continuation for the last positions), which accounts for the small differences from section 4.1.

## 5. Draft cost per round (from the files and the model dimensions; not measured on a GPU)

- MACs: 246.415 M per block token (5 layers, all matrices); a block of 8: 1.971 GMAC = 3.943 GFLOP; injection 26.214 M MAC per accepted token (fc + wk/wv). The head adds 7 rows x V x 2048.
- Bytes per round read once: layers 262.231 MB (5 x 52.446 MB: attention 10.027, convs 2.294, FFN 40.108, norms 0.017) + selector tables/gates + injection 27.853 MB + the head (V x row bytes, Q5_K 1408 B/row in the IQ2_XXS file, Q6_K 1680 B/row in IQ4_XS).

| head | head bytes IQ2 / IQ4 | bytes per round (IQ2) | ideal ms at 616 GB/s | head GFLOP (7 rows) |
|---|---|---|---|---|
| V=4096 | 5.8 / 6.9 MB | 296.4 MB | 0.481 | 0.12 |
| V=8192 | 11.5 / 13.8 MB | 302.2 MB | 0.491 | 0.23 |
| V=16384 | 23.1 / 27.5 MB | 313.7 MB | 0.509 | 0.47 |
| V=32768 | 46.1 / 55.1 MB | 336.8 MB | 0.547 | 0.94 |
| V=248320 | 349.6 / 417.2 MB | 640.3 MB | 1.039 | 7.12 |

"Ideal ms" is bytes divided by the bandwidth peak and is a floor, not a prediction: the drafter is a chain of about 5 x (norm, attention, conv, FFN) kernels per round, and real kernel costs and launch overheads are not measured. For comparison one MTP draft step is 47.96 MB (IQ2_XXS block) plus the head; k=3 at V=32768 is 282 MB in 3 dependent steps, against 337 MB in 1 step for DFlash2. The projections therefore treat the draft cost as a **parameter** (0 / 0.6 / 1.2 / 2.0 ms), not a result.

## 6. Projected tok/s (IQ2_XXS, plain 8.462 ms/token = 118.2 tok/s)

Formula: tok/s = E[acc+1 | N] / (t_pass(N) + t_draft). Pass curve: **measured** for N=1..4 (8.462 / 11.165 / 14.260 / 16.899 ms), **extrapolated** at +2.639 ms per extra token for N>4 (ESTIMATE, not measured). The MTP comparison uses the same method and its draft cost k x 0.25 ms; M5.2 found this formula over-estimates the measured speedup by about 11 to 14%, and that bias is likely to apply to the DFlash2 numbers too (not measured for DFlash2).

### 6.1 Main case: measured curve, full head, best fixed N

| type | 0.0 ms | 0.6 ms | 1.2 ms | 2.0 ms | N=2 / 3 / 4 at 1.2 ms | MTP formula (best k) | M5.2 measured MTP |
|---|---|---|---|---|---|---|---|
| chat | 145.8 (N=2) | 138.3 (2) | 131.6 (2) | 123.6 (2) | 131.6 / 129.6 / 123.4 | 157.0 (k=2) | about 141 (+19.6%) |
| code | 152.8 (2) | 146.6 (3) | 140.9 (3) | 134.0 (3) | 137.9 / 140.9 / 137.2 | 164.8 (k=2) | about 144 (+21.5%) |
| math | 190.9 (5) | 185.2 (5) | 179.8 (5) | 173.1 (5) | 151.0 / 168.8 / 178.2 | 200.2 (k=3) | about 177 (+49.5%) |
| multilingual | 149.9 (2) | 142.6 (3) | 137.1 (3) | 130.4 (3) | 135.3 / 137.1 / 133.0 | 166.7 (k=2) | about 144 (+22.0%) |

Even at a draft cost of 0 ms DFlash2 stays at or below the MTP formula for chat, code, multilingual (145.8 / 152.8 / 149.9 against 157 / 165 / 167). Only math reaches it (190.9 at 0 ms, 179.8 at 1.2 ms against 200.2), and N=5 for math uses the extrapolated pass time. With the V=32768 head (the M5.2 default) at 1.2 ms: chat 129.4 (N=2), code 135.8 (N=3), math 170.6 (N=4), multilingual 135.6 (N=3).

### 6.2 Upper bound only: flat curve (every N costs the N=1 pass; not achievable so far)

| type | 0.0 ms | 0.6 ms | 1.2 ms | 2.0 ms (best N=8 everywhere) |
|---|---|---|---|---|
| chat | 303.4 | 283.3 | 265.7 | 245.4 |
| code | 350.7 | 327.5 | 307.2 | 283.7 |
| math | 555.0 | 518.2 | 486.0 | 448.9 |
| multilingual | 330.9 | 309.0 | 289.8 | 267.6 |

I did not compute a flat-curve MTP for comparison (MTP drafts serially and would gain less, but that is an unmeasured statement). A flat curve is the condition under which a single-pass drafter wins; M3.8/M3.9 did not deliver it.

### 6.3 Confidence-adaptive window (draft only while the selector's confidence >= p_min; measured curve, 1.2 ms, full head)

| type | p_min 0 | 0.4 | 0.5 | 0.6 | 0.75 |
|---|---|---|---|---|---|
| chat | 89.6 | 135.4 | 147.7 | 153.3 | 151.5 |
| code | 103.6 | 141.0 | 152.5 | 157.0 | 156.1 |
| math | 163.9 | 182.0 | 193.2 | 201.2 | 204.4 |
| multilingual | 97.7 | 134.6 | 149.5 | 157.0 | 158.1 |

This is the same level as the MTP formula (157 / 165 / 200 / 167), not above it, and it is offline (thresholds applied to recorded confidences) with the extrapolated pass time for N>4. The confidence is informative (adapting from a fixed N=8 at 90 to 164 tok/s up to 153 to 204), which is the only configuration in which DFlash2 is competitive on the measured curve.

## 7. Side finding: the IQ4_XS file carries the older MTP

M5.1 found that MTP acceptance on UD-IQ4_XS collapses at depth (k=4: 2.5 to 2.9 against 3.0 to 4.2 on IQ2_XXS) and traced it to the MTP block and head weights of the file. The Unsloth `MTP/README.md` and `graft_mtp.py` explain it as a release difference: the IQ4_XS file has the previous MTP, the IQ2_XXS file the updated one (I read the README; I did **not** run the graft nor re-measure MTP with an updated block on IQ4_XS). Consequence for sizing: the IQ4_XS MTP numbers in M5.1 are the conservative case; the IQ2_XXS MTP numbers are the representative ones, and these are what the comparison in section 4.1 uses. Recommend grafting or loading the standalone `mtp-*.gguf` for IQ4_XS before judging it. A DFlash comparison on IQ4_XS should be redone against the updated MTP (not measured here).

## 8. Not done / uncertain

- **Sampling acceptance** (temperature > 0, exact rejection sampling with the selector's `q`) not studied; greedy only.
- **Teacher-forced corpora** (prose, code, German/Swedish/Chinese text as in M5.1) not run for DFlash2; only the 12 generated thinking-mode traces, so acceptance on non-thinking output is unmeasured.
- IQ4_XS: 4 prompts only, no projections (no verify-pass curve for that file).
- **Numerics:** F32 CPU against the engine's GPU int8/quantized paths; llama.cpp agreed in 41/45 rounds, not all.
- **No GPU measurement**: draft cost is from bytes and MACs, a floor; selector tables (2 x 67.5 MB Q8_0, 17 rows read per position) are not in the cost table except as gather reads.
- The N>4 verify-pass times are an extrapolation; every projection for N>4 (including the math optimum N=5) inherits it.
- The sliding window (2048) is implemented, but the study traces are at most about 810 positions long (below the window), so that path was not exercised against any reference.
- Whether RadixArk trained on the stream mean is not confirmed from their code (section 3).

## 9. Files and commands

New: `docs/spec/dflash.md`, `src/cpu/ref/dflash.{h,cpp}`, `src/tools/ref/dflash_study.{h,cpp}`, `scripts/bench/m8_1_run.sh`, `scripts/bench/m8_1_summary.py`, `bench/results/m8.1/**`, this report. Edited: `src/cpu/ref/model.{h,cpp}` (accessors `pool()`, `token_embd_mat()`, `output_mat()`), `src/tools/ref/main.cpp` (flags `--dflash-study MODE`, `--dflash FILE`, `--study-import PREFIX`, `--study-block B`, `--study-stride S`, `--study-ablate-features`; relaxed the `--tokens` requirement for this mode), and the **shared `CMakeLists.txt`** (two source lines added to `maavo_ref` / `maavo-ref`). No src/engine, src/kernels, src/server, platform or Windows file touched.

Build: `cmake -S . -B build_m81 ... && cmake --build build_m81 -j4` (CPU-only, own directory). llama.cpp for the cross-check: `build_m81_llama` (CPU, `LD_LIBRARY_PATH=build_m81_llama/bin`).

Study (per prompt, 4 threads, as a systemd user unit):
`scripts/bench/m8_1_run.sh ud-iq2_xxs $IQ2 math_1 chat_1 code_1 ml_de chat_2 chat_3 code_2 code_3 math_2 math_3 ml_sv ml_zh` (IQ4_XS: `ud-iq4_xs $IQ4 chat_1 code_1 math_1 ml_de`), which runs `maavo-ref --dflash $DF --dflash-study gen --study-import bench/results/m5.1/<tag>/cache/gen_<n> --study-rank bench/results/m5.1/rank_corpus.i32 --study-v 4096,8192,16384,32768`. Tables: `python3 -I scripts/bench/m8_1_summary.py bench/results/m8.1/<tag> > .../summary.md`. Ablation: `--study-ablate-features --study-ablate 300`. Block 16: `--study-block 16 --study-v 32768`. Cross-check command: `llama-speculative-simple -m $IQ2 -md $DF --spec-type draft-dflash2 --spec-draft-n-max 7 --spec-draft-p-min 0 -ngl 0 -ngld 0 -t 4 -c 2048 --temp 0 --top-k 1 --seed 1 -n 160 -f bench/results/m8.1/llama_xcheck/math_1_prompt.txt -lv 4`.
Minor quirk: `m8_1_run.sh` writes the done marker as `DONE_<first prompt>` (after `shift`), harmless.
