# Task M4.1b report: Q5_K hc up path, and the M4.1 measurement campaign on UD-IQ4_XS

Status: **done.** The Q5_K hc up path is added, all 12 ctests pass, and `scripts/bench/m41_run.sh iq4xs m41b_iq4xs` ran to the end (12 prompts, 3 latency runs, no `FAILED` line, every speculative output equal to plain greedy). Nothing committed; `docs/archive/MASTER_PLAN.md`, `src/platform/*` untouched. No GPU fault during the work (`gpu_busy_percent` 0 before each start, no `MES failed` in the kernel log).

## 1. The fix

Cause: block 40 (the MTP block) of UD-IQ4_XS stores `hc_attn_up`, `hc_ffn_up` and `nextn.hc_head_up` as Q5_K (`[256,8192]`); the engine accepted only Q8_0, Q6_K and Q4_K for an hc up weight, and the kernel dispatch had no Q5_K branch.

| change | where |
|---|---|
| Q5_K accepted for hc up | `src/engine/engine.cpp` (`ty` in `setup_persistent`, the `ok` test of `up`) |
| Q5_K branch in the hc up phase: `up_tile<PolQ5_K, NT, 4>` (same RPW as Q4_K; same 256-column rows) | `src/kernels/hip/window_common.h` (`a2_phase`) |

`a2_phase` is shared by `decode_window.hip` (window kernel) and `decode_mtp.hip` (MTP draft kernel), so one branch serves both; `decode_window_iq3.hip` is the same source. `PolQ5_K` is the existing policy of `gemv_q5_k.hip` / `gemv_v2.h`; no new dequant code. Window and MTP kernels need no change for the other tensors of the file: all other types of the file (checked with `maavo-inspect`: block 40 is Q5_K for attention q/k/v/output, experts gate/up/down, shared experts, `hc_*_down_inject`, `nextn.eh_proj`, `nextn.hc_head_down`/`up`; BF16 indexer; F32 norms) were already accepted, and the campaign ran without an "unsupported" error. The trunk has no Q5_K hc up weight, so only the MTP code object takes the new branch at run time.

## 2. Test

New ctest case `spec_iq4xs_q5k_hc_up` in `tests/test_gpu_spec.cpp` (ctest `gpu_spec`; skips when the UD-IQ4_XS file is missing; path from `MAAVO_IQ4XS_MODEL` or the Hugging Face cache). It opens UD-IQ4_XS with the MTP block, runs plain greedy and speculative k = 2 on `chat_1` for 96 tokens, and requires (a) identical output, (b) more than 20 rounds in which draft 1 was compared, (c) draft 1 accepted in at least 30 % of them. Measured when run alone: 50 rounds, draft 1 accepted 33 of 50.

Limits, stated plainly: this is **not** a comparison against a CPU reference. There is no CPU reference of the MTP block in the repository, and a wrong draft cannot change the verified output, so (c) is the check that the Q5_K up projection computes something close to right (a broken up projection gives drafts that are almost never accepted). It would not catch a small numerical error. The Q5_K GEMV arithmetic itself is covered by the existing GPU-vs-CPU `gemv_synthetic_*` / `moe` tests (the policy is the unchanged `PolQ5_K`); the new instantiation is `up_tile` with the shared policy.

`ctest --test-dir build_gpu`: **12 of 12 passed** (unit_tests, tokenizer_parity, chat_template_parity, schema_validation, gpu_gemv 3.24 s, gpu_moe 8.49 s, gpu_ops 7.66 s, gpu_forward 53.67 s, gpu_persistent 5.64 s, gpu_window 63.39 s, gpu_spec 240.54 s, gpu_cache 41.79 s; total 436.55 s). This also closes the open point of the M4.1 report (`window_*` and `gpu_cache` never ran there).

## 3. Measurement (`bench/results/m4.1/m41b_iq4xs/`)

File UD-IQ4_XS, `--exec window --coop --experts cache`, profile `bench/results/m2.3/expert_profile_iq4xs.bin`, `--spec 1,2,3,a --n 256 --runs 3`. With the MTP block loaded the cache has 189 slots per layer x 41 layers (arena 12,675 MiB, 73.8 % of the experts resident; free VRAM was 13,202 MiB, reserve 512 MiB); pinned host 17,168 MiB. Each timed block is 3 runs of 256 tokens. Free RAM never fell below 10,176 MiB "available" in the 5-s samples (`free_samples.txt`). Strata not running; this is the machine's own measurement, so the comparison with Strata is **not measured here**.

Columns: plain / spec a = median decode tok/s of 3 runs (plain min..max in section 3.1); trunk hit, misses per token-evaluation, PCIe zero-copy reads: the "expert cache [spec a, timed runs]" block (trunk selections only; the MTP block has its own hit rate in the `.txt`); passes = kernel passes of that block.

| prompt | plain tok/s | spec a tok/s | spec a speed-up | trunk hit % | misses / token-eval | PCIe MiB total (KiB / pass) | passes | exact |
|---|---|---|---|---|---|---|---|---|
| chat_1 | 103.05 | 134.12 | 1.301 | 99.581 | 1.341 | 2453.4 (2848.4) | 882 | yes |
| chat_2 | 104.80 | 129.45 | 1.235 | 99.884 | 0.373 | 1010.3 (1091.3) | 948 | yes |
| chat_3 | 105.06 | 126.65 | 1.205 | 99.891 | 0.348 | 784.7 (842.3) | 954 | yes |
| code_1 | 103.32 | 131.86 | 1.276 | 99.265 | 2.351 | 4289.6 (4723.2) | 930 | yes |
| code_2 | 104.48 | 133.55 | 1.278 | 99.781 | 0.700 | 1580.2 (1912.7) | 846 | yes |
| code_3 | 103.33 | 129.56 | 1.254 | 99.226 | 2.476 | 4966.9 (5540.5) | 918 | yes |
| math_1 | 104.77 | 153.33 | 1.464 | 99.883 | 0.375 | 1134.6 (1489.5) | 780 | yes |
| math_2 | 104.73 | 147.82 | 1.411 | 99.759 | 0.771 | 1928.2 (2812.7) | 702 | yes |
| math_3 | 104.74 | 146.98 | 1.403 | 99.809 | 0.612 | 1680.0 (2275.6) | 756 | yes |
| ml_de | 104.61 | 130.04 | 1.243 | 99.721 | 0.894 | 2042.1 (2365.5) | 884 | yes |
| ml_zh | 102.88 | 116.79 | 1.135 | 99.164 | 2.674 | 5927.4 (5985.8) | 1014 | yes |
| ml_sv | 103.81 | 136.86 | 1.318 | 99.519 | 1.539 | 3265.6 (4365.5) | 766 | yes |

"exact" = the line `exactness: all speculative outputs equal the plain greedy output` is present in the prompt's file (all 12 files). The speed-up is the tool's own ratio (spec a median / plain median of the same file); chat_1's column 1.301 is 134.12 / 103.05 as printed. PCIe MiB per pass in MiB = (KiB per pass) / 1024; the tool prints KiB per pass with one decimal, so no finer value exists.

Per-pass PCIe reads are zero-copy expert reads of the misses (distinct (pass, layer, expert) triples) only; refill traffic is counted separately in the files (e.g. chat_1 spec a: refills 1,301 = 2,175.8 MiB).

### 3.1 Plain decode (same files, "expert cache [plain, timed runs]")

| prompt | plain min .. max tok/s | trunk hit % | misses / token-eval |
|---|---|---|---|
| chat_1 | 101.63 .. 104.16 | 99.297 | 2.248 |
| chat_2 | 103.88 .. 104.88 | 99.690 | 0.991 |
| chat_3 | 104.26 .. 105.16 | 99.666 | 1.069 |
| code_1 | 102.29 .. 103.73 | 99.149 | 2.725 |
| code_2 | 103.84 .. 104.66 | 99.674 | 1.042 |
| code_3 | 102.59 .. 103.41 | 99.093 | 2.902 |
| math_1 | 104.00 .. 104.79 | 99.671 | 1.052 |
| math_2 | 103.70 .. 104.77 | 99.530 | 1.503 |
| math_3 | 103.66 .. 104.88 | 99.571 | 1.373 |
| ml_de | 103.59 .. 104.77 | 99.483 | 1.655 |
| ml_zh | 101.81 .. 103.31 | 98.958 | 3.333 |
| ml_sv | 102.43 .. 104.04 | 99.249 | 2.402 |

### 3.2 Speculative detail for chat_1 (all configurations in `chat_1.txt`)

| config | tok/s median | speed-up | rounds | tokens / round | round latency p50 / p99 (ms) |
|---|---|---|---|---|---|
| plain | 103.05 | | | | |
| k = 1 | 137.21 | 1.331 | 423 | 1.809 | 13.124 / 14.021 |
| k = 2 | 137.25 | 1.332 | 327 | 2.339 | 16.952 / 18.389 |
| k = 3 | 116.30 | 1.129 | 321 | 2.383 | 20.410 / 22.254 |
| adaptive | 134.12 | 1.301 | 411 | 1.861 | 13.201 / 20.780 |

The other prompts' fixed-k and round-latency numbers are in their `.txt` files. In the files I looked at, adaptive does not beat the best fixed k on chat_1 (k = 1 and k = 2 give 137.2); I did not tabulate the best fixed k for the other 11 prompts.

### 3.3 Per-token latency, plain decoding, 511 tokens, one run each (`lat_*.txt`)

Cache with 200 slots per layer x 40 layers (arena 13,000 MiB, no MTP block), cold start from the profile seed; one run, so the first tokens include cache warm-up.

| prompt | decode tok/s | min ms | median ms | p99 ms | max ms | trunk hit % | misses / token | PCIe MiB (KiB / pass) |
|---|---|---|---|---|---|---|---|---|
| chat_1 | 90.54 | 9.570 | 11.046 | 12.357 | 78.040 | 98.076 | 6.158 | 5503.9 (10247.2) |
| code_1 | 91.18 | 9.562 | 11.066 | 11.965 | 13.070 | 98.224 | 5.683 | 5338.1 (9457.2) |
| math_1 | 95.53 | 9.544 | 10.324 | 11.920 | 12.210 | 98.566 | 4.588 | 4488.2 (7634.5) |

Files: `lat_chat_1.txt`, `lat_code_1.txt`, `lat_math_1.txt` (each with its `.err`). The 78.040 ms maximum of chat_1 is one token; its cause was not investigated. These single-run decode rates (90.54, 91.18, 95.53) are lower than the plain medians of section 3 (about 103..105) because they are one cold run of 511 tokens at 6.158 / 5.683 / 4.588 misses per token against 0.35..2.9 in the 3-run blocks; I did not isolate the cause beyond that comparison (the per-token latency files include the warm-up; the two sets also differ in slots, 200 vs 189 per layer, and in the MTP block).

## 4. Not measured / caveats

- No comparison with Strata, no IQ3_XXS run (the script was run for iq4xs only).
- `spec_iq4xs_q5k_hc_up` is a functional check, not a CPU-reference check (section 2).
- Speed-up per fixed k and the best-k comparison for 11 of the 12 prompts are in the raw files only.
- Hit/miss counters are the policy's snapshot view and approximate at the level described in the M4.1 report, section 3.4.

## 5. Files

Changed: `src/kernels/hip/window_common.h`, `src/engine/engine.cpp`, `tests/test_gpu_spec.cpp`. Results: `bench/results/m4.1/m41b_iq4xs/` (`<prompt>.txt` / `.err` for the 12 prompts, `lat_{chat_1,code_1,math_1}.txt` / `.err`, `info.txt`, `free_samples.txt`).
