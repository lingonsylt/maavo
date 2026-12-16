# Task M7.15: lossless output-head screening, CPU study

Date: 2026-12-16. Model: Qwen4-35B-A3B UD-IQ4_XS. CPU only. No GPU command was run, and nothing was committed. The plan and the spec are untouched.

## 1. Summary

- **Every design is provably safe, and none is a large win.**
  - Over 7,536 positions and 11 sketch designs, no bound was ever violated and no true top-1 or top-20 row was ever screened out.
  - The study covered 248,320 rows per position. The smallest margin by which any bound held was 1.6175 logits.
- **Only one design prunes usefully: the top 4 bits of each Q6_K weight plus the block scales.** It works for greedy decoding and much less for top-20 sampling.
  - The 2- and 3-bit sketches keep almost every row.
  - All projection (PCA) sketches keep every row.
- **Why: a provable bound has to assume worst-case alignment, and its radius is too large.**
  - Median radius R in logits: 7.194 for the 4-bit sketch, 16.129 for 3-bit, 33.149 for 2-bit, and 51.6 or more for the projections.
  - The top-1 to top-2 gap is 5.3549 at the median. The top-1 to top-20 gap is 12.7677.
  - On average 66.04 rows lie within 2 logits of the 20th logit, and 285.75 within 4.
  - So an exact top-20 with a few hundred candidates needs a provable radius of about 1 to 2 logits. That is close to the precision of the full 6-bit row.
- **Generated text, the real decode case, is far more confident than teacher-forced literary text.**
  - Greedy 4-bit candidates per position: mean 912.21 and median 23 on 1,536 generated positions; mean 28,468.38 and median 575 on 6,000 teacher-forced positions.
- **Expected gain of the 4-bit split-plane design.** The screen reads the top 4 bits plus scales; candidates then read the missing 2 low bits.
  - The table uses generated positions, and assumes head-phase time scales with bytes read (not measured; section 6).

  | Mode | Head bytes | Saved per pass (of the measured head time) | Share of the whole pass |
  |---|---:|---:|---:|
  | Greedy, N=1 | 70.59% | about 219.7 µs of 746.9 µs | 2.2% of 9,859.1 µs |
  | Greedy, N=3 | 70.76% | about 247.3 µs of 845.9 µs | 1.5% of 16,685.7 µs |
  | Top-20 sampling, N=1 | 85.12% | about 111.2 µs | |
  | Top-20 sampling, N=3 | 92.11% | about 66.7 µs | |

  - Production samples with top-k 20, so the production gain is the smaller one.
- **Routers: a bf16 screen of the F32 routers works well.**
  - It leaves 10.8850 candidates of 256 on average for an exact top-8 (median 10, p99 19, max 36), with 0 violations over 301,920 (position, layer) records.
  - It reads 54.25% of the router bytes per token, which saves 38,376,255 B per token at N=1. At the head's achieved bandwidth that is about 66 µs (an estimate, not measured).
- **Recommendation (section 7):** do not build the projection or 2/3-bit designs. The 4-bit split-plane head is a modest, low-priority item, worth a GPU prototype only after the audit's larger levers (A, B, E). Build it greedy-first, with top-20 as a mode. The router screen is likewise low priority.

## 2. Method

### 2.1 Data: final hidden states from the CPU reference

`maavo-headscreen-dump` (new, `src/tools/headscreen/dump.cpp`) links the CPU reference (`maavo_ref`, F32) and saves the head input at each position.
- It uses the reference's existing `result_norm` hook, so no change to `src/cpu/ref` or `src/tools/ref` was needed. The head input is the output of the head hc mixer, `n_embd` = 2048 floats.
- The GPU engine was not used. I chose the CPU reference because it was already built and is the F32 oracle.

Two sets of positions:
- **Teacher-forced:** the first 1,400 tokens of each corpus file (`prose_en`, `code_cpp`, `code_py`, `text_de`, `text_zh`, `text_sv`), with no BOS, matching the corpus README.
  - Positions 0–999 of each file are evaluated, 6,000 in all.
  - Positions 1000–1399, 2,400 in all, are held out to build the projection basis V_x.
- **Generated:** 128 greedy tokens from the CPU reference for each of the 12 benchmark prompts that `m41_run.sh` uses (`bench/prompts/{chat,code,math}_{1,2,3}`, `bench/mtp_study/prompts/ml_{de,zh,sv}`).
  - Each prompt uses the chat template with thinking on, as `maavo-run`'s default.
  - The head inputs of the last prompt position and of every generated position are saved: 12 × 128 = 1,536 positions. No prompt hit an end-of-generation token before 128.
- Total evaluated: 7,536 positions.
- The N=3 proxy: 2,502 non-overlapping windows of three consecutive evaluated positions of one sequence (504 generated, 1,998 teacher-forced). This approximates a verify pass whose drafts were accepted.

Run notes:
- The first run took 16 GB RSS outside the lock. Per the test rule update of 23:35 it was stopped and rerun under `scripts/gpu_run.sh` at `nice -n 19 ionice -c 3`, in five batches of at most about 12 minutes each.
- Total dump time: 23:35 to 00:11. The CPU reference ran on 4 threads.

### 2.2 The exact quantity being bounded

The engine computes the head as Q6_K × two-term int8 activations (`gemv_common.h`, `pk_quant.h`).

`m715_headscreen.py` applies the engine's quantizer to each hidden state in F32, bit for bit as `pk_quant.h` does:
- hi = rint(x·(127/amax)), d1 = amax/127;
- r = x − hi·d1;
- lo = rint(r·(127/rmax)), d2 = rmax/127.

It then forms x̃ = hi·d1 + lo·d2. The engine's logit is, up to F32 rounding, the exact real number L_r = Σ_i w_ri·x̃_i, where w = d·sc·(q − 32) is the dequantized Q6_K row.

- The script decodes Q6_K itself and checks the result bit-exact against gguf-py's dequantizer (an assertion on 64 rows).
- The head is Q6_K: 248,320 rows of 1,680 B, 417,177,600 B in total, read from the GGUF.
- Every bound below is on the real-valued L_r of these exact inputs. Section 3 covers the gap to the float result.

### 2.3 Sketch designs

**bits b (b = 2, 3, 4): the top b bits of each 6-bit quant, plus the block scales.** With s = 6 − b and c = (2^s − 1)/2, the sketch weight is d·sc·((q >> s)·2^s + c − 32), so the residual satisfies |e_i| ≤ c·|d·sc_j| for element i in 16-element sub-block j. The radius R is the smaller of two valid bounds:
- **Hölder per sub-block:** Σ_j c·|d·sc_j|·‖x̃_j‖₁. It needs only the scales the sketch already holds.
- **Cauchy-Schwarz per 256-block:** Σ_B ‖e_B‖₂·‖x̃_B‖₂. It needs one stored residual norm per 256-block (8 fp16 per row).

Sketch size: b·256 + 8·18 (sc and d) + 8·2 (norms) = 672, 928 or 1,184 B per row for b = 2, 3, 4.

**pca_V k (k = 64, 128, 256, 512): a projection sketch.** For an orthonormal basis V_k (2048 × k):
- The stored row sketch is U_r = fp16(c_r), with c_r = V_kᵀw_r.
- The stored residual norm is ρ_r = ‖(I − P)w_r‖₂.
- With z = V_kᵀx̃, the exact identity is L_r = c_r·z + ((I − P)w_r)·((I − P)x̃). The sketch logit is U_r·z, and R = Σ_k |c_rk − U_rk|·|z_k| + ρ_r·‖(I − P)x̃‖₂.
- Two bases were tried:
  - V_x: the top eigenvectors of Σ x̃x̃ᵀ over the 2,400 held-out positions. The bound is valid for any x regardless of the basis; the basis only affects how tight it is.
  - V_w: the top eigenvectors of WᵀW.
- Size: 2k + 4 B per row, plus V, which is shared and read once per pass.

The audit's "per-block norm bound" idea is covered by the Cauchy-Schwarz term above. A bound from a block norm alone (no sketch) is the projection design with k = 0, R = ‖w_r‖·‖x̃‖. That is never smaller than the residual term of any k > 0, because ρ_r ≤ ‖w_r‖ and ‖(I−P)x̃‖ ≤ ‖x̃‖. It was not evaluated separately.

### 2.4 Candidate rule and counting

For K = 1 (greedy) and K = 20 (top-k 20), the threshold T is the K-th largest lower bound s_r − R_r over all rows. Candidates are the rows with s_r + R_r ≥ T.

Pass 1 finds T for every design and position. Pass 2 counts candidates, checks every row's bound against the reference logit, and checks that no true top-K row is screened out. The N=3 count is the size of the union of the three positions' candidate sets.

## 3. Safety argument

1. **The true top-K rows are always candidates.** Let L be the logits and ℓ_r ≤ L_r ≤ u_r the bounds. The K-th largest ℓ is at most the K-th largest L, because ℓ ≤ L pointwise. Call these values T and L_(K).
   - Any row in the true top-K, ties included, has u_r ≥ L_r ≥ L_(K) ≥ T, so it is a candidate.
   - Recomputing the candidates' exact logits and taking the top-K among them gives exactly the full head's top-K set and logits. The tie rule (lowest index) is preserved, because every tied row is a candidate.
2. **The bounds are proofs, not statistics:**
   - Hölder: |Σ e_i·x_i| ≤ max_i |e_i| · Σ|x_i| per sub-block.
   - Cauchy-Schwarz per block.
   - The projection identity, with the orthogonality of V and the exact fp16 rounding of U.
   - None depends on the training data. V_x is fitted on held-out positions, but a bad basis only loosens the bound.
3. **F32 rounding in the engine.** The engine's float logit L̂_r differs from L_r by its accumulation error. A GPU kernel must add a slack term to R:
   - The standard bound is γ_n·Σ|w_i·x̃_i| with γ_n = n·u/(1 − n·u), u = 2⁻²⁴, and n the longest accumulation chain. Σ|w_i·x̃_i| itself has the Hölder bound Σ_j |d·sc_j|·32·‖x̃_j‖₁ (|q − 32| ≤ 32).
   - With n = 300 this adds about 1.8·10⁻⁵ relative to that sum. That is far below the measured slack: no bound came within 1.6175 logits of failing for any design.
   - The screen's own float evaluation of s and R needs the same treatment: round R up, or add the same γ term.
4. **Keeping today's exact output.** If the refine step recomputes candidate rows with the existing Q6_K dot code, after reassembling q from the two planes, the candidates' float logits are bit-identical to today's head. Non-candidates are provably below the threshold, so argmax and top-20 output are unchanged, provided the per-row reduction order does not depend on the tile assignment (`EpHdN` already makes the running max order-independent).
5. **Penalties.** The sampler's repetition, presence and frequency penalties (`sampling.cpp:60-66`) are monotone increasing maps of a token's logit (v·p for v ≤ 0, v/p for v > 0, then a subtraction). Applying the same map to that token's ℓ and u keeps the bounds valid. Logit bias, if added, would work the same way.
6. **Measured validation:** 0 bound violations and 0 missed true top-K rows for every design (table 4.1, last two columns). The "reference" logits are an F32 GEMM of the same inputs, so their own error is about 10⁻⁵ relative, far below the margins.

## 4. Results

All tables come from `scripts/study/m715_tables.py` (`bench/results/m7.15/tables.md`); nothing was transcribed by hand.

### 4.1 Candidates per position

Over all 7,536 evaluated positions (N=1) and the 2,502 windows of three (N=3 union).

| design | sketch B/row | greedy N=1 mean | p50 | p99 | max | greedy N=3 union mean | top-20 N=1 mean | p50 | p99 | top-20 N=3 union mean | violations | min margin |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| bits2 | 672 | 248320.00 | 248320 | 248320.0 | 248320 | 248320.00 | 248320.00 | 248320 | 248320.0 | 248320.00 | 0 | 7.1146 |
| bits3 | 928 | 216948.07 | 248319 | 248320.0 | 248320 | 240540.82 | 248278.58 | 248320 | 248320.0 | 248320.00 | 0 | 3.5424 |
| bits4 | 1184 | 22851.83 | 244 | 218221.4 | 244560 | 48631.89 | 174261.76 | 206632 | 248119.6 | 213351.56 | 0 | 1.6175 |
| pca_Vx_64 | 132 | 248320.00 | 248320 | 248320.0 | 248320 | 248320.00 | 248320.00 | 248320 | 248320.0 | 248320.00 | 0 | 15.7008 |
| pca_Vx_128 | 260 | 248320.00 | 248320 | 248320.0 | 248320 | 248320.00 | 248320.00 | 248320 | 248320.0 | 248320.00 | 0 | 12.9649 |
| pca_Vx_256 | 516 | 248320.00 | 248320 | 248320.0 | 248320 | 248320.00 | 248320.00 | 248320 | 248320.0 | 248320.00 | 0 | 11.1558 |
| pca_Vx_512 | 1028 | 248320.00 | 248320 | 248320.0 | 248320 | 248320.00 | 248320.00 | 248320 | 248320.0 | 248320.00 | 0 | 9.0701 |
| pca_Vw_64 | 132 | 248320.00 | 248320 | 248320.0 | 248320 | 248320.00 | 248320.00 | 248320 | 248320.0 | 248320.00 | 0 | 3.6450 |
| pca_Vw_128 | 260 | 248320.00 | 248320 | 248320.0 | 248320 | 248320.00 | 248320.00 | 248320 | 248320.0 | 248320.00 | 0 | 3.4491 |
| pca_Vw_256 | 516 | 248320.00 | 248320 | 248320.0 | 248320 | 248320.00 | 248320.00 | 248320 | 248320.0 | 248320.00 | 0 | 3.1535 |
| pca_Vw_512 | 1028 | 248320.00 | 248320 | 248320.0 | 248320 | 248320.00 | 248320.00 | 248320 | 248320.0 | 248320.00 | 0 | 2.7933 |

### 4.2 bits4 by subset: generated (decode) vs teacher-forced

From `bench/results/m7.15/bytes_by_subset.md`. Per-prompt and per-file rows are in `analysis/headscreen.json` (groups).

| K | subset | N | positions or windows | candidates mean | p50 | p90 | p99 | max |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | generated | 1 | 1536 | 912.21 | 23 | 750 | 23006.9 | 172828 |
| 1 | generated | 3 | 504 | 2310.37 | 128 | 2651 | 38455.5 | 179120 |
| 1 | teacher-forced | 1 | 6000 | 28468.38 | 575 | 123724 | 221467.3 | 244560 |
| 1 | teacher-forced | 3 | 1998 | 60316.60 | 10013 | 202176 | 239837.7 | 247000 |
| 20 | generated | 1 | 1536 | 119283.06 | 109062 | 235555 | 247371.0 | 248129 |
| 20 | generated | 3 | 504 | 176283.54 | 187378 | 246819 | 248219.6 | 248305 |
| 20 | teacher-forced | 1 | 6000 | 188336.30 | 226386 | 247236 | 248134.0 | 248281 |
| 20 | teacher-forced | 3 | 1998 | 222702.05 | 245943 | 248308 | 248320.0 | 248320 |

Greedy, generated, per prompt (mean / p50 / max candidates):

| prompt | mean | p50 | max |
|---|---:|---:|---:|
| chat_1 | 134.9 | 26 | 2493 |
| chat_2 | 1509.1 | 42 | 75604 |
| chat_3 | 921.3 | 108 | 34085 |
| code_1 | 546.1 | 30 | 12677 |
| code_2 | 342.9 | 12 | 9260 |
| code_3 | 279.3 | 32 | 3139 |
| math_1 | 32.1 | 11 | 377 |
| math_2 | 59.3 | 13 | 1191 |
| math_3 | 26.4 | 8 | 524 |
| ml_de | 313.3 | 45 | 6175 |
| ml_sv | 2240.7 | 46 | 172828 |
| ml_zh | 4541.3 | 62 | 80685 |

Teacher-forced greedy means per file: `code_cpp` 563.3, `code_py` 12647.6, `prose_en` 2022.0, `text_de` 55210.5, `text_sv` 77857.4, `text_zh` 22509.4. The German verse and Strindberg prose that the model is forced through are the low-confidence cases. The model's own greedy output is high-confidence.

### 4.3 Why the bounds are too loose: the logit structure and each design's radius

Logits over the 7,536 positions:
- Top-1 logit: mean 23.8891, p50 24.4090.
- Top-1 minus top-2: mean 5.8171, p50 5.3549, p99 16.2126, min 0.0007.
- Top-1 minus top-20: mean 12.3521, p50 12.7677, min 1.1263.

The next table counts the rows whose logit lies within δ of the K-th logit. A screen with uniform radius R keeps at least the rows within 2R of the K-th logit, so this is a lower bound on any design's candidate count.

| δ | top-1: mean | p50 | p99 | max | top-20: mean | p50 | p99 | max |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.25 | 1.05 | 1.0 | 2.0 | 5 | 22.92 | 23.0 | 29.0 | 38 |
| 0.5 | 1.12 | 1.0 | 3.0 | 8 | 26.38 | 26.0 | 37.0 | 52 |
| 1 | 1.26 | 1.0 | 5.0 | 16 | 35.30 | 34.0 | 59.0 | 101 |
| 2 | 1.74 | 1.0 | 11.0 | 56 | 66.04 | 60.0 | 153.0 | 710 |
| 4 | 4.15 | 1.0 | 49.0 | 318 | 285.75 | 208.0 | 1214.7 | 28082 |
| 8 | 58.76 | 3.0 | 1165.8 | 8489 | 8955.32 | 4183.0 | 78656.1 | 245222 |
| 16 | 12144.25 | 113.5 | 175354.1 | 243062 | 208027.47 | 232659.0 | 248320.0 | 248320 |

The radius R of each design, sampled at 64 positions across every 8th chunk of 2,048 rows:

| design | mean | p10 | p50 | p99 | max |
|---|---:|---:|---:|---:|---:|
| bits2 | 33.405 | 22.780 | 33.149 | 52.453 | 89.114 |
| bits3 | 16.200 | 11.076 | 16.129 | 25.122 | 42.579 |
| bits4 | 7.228 | 5.041 | 7.194 | 11.051 | 18.715 |
| pca_Vx_64 | 79.695 | 54.082 | 79.047 | 125.739 | 224.169 |
| pca_Vx_512 | 51.803 | 34.983 | 51.629 | 82.730 | 159.289 |
| pca_Vw_64 | 85.666 | 57.040 | 84.279 | 139.656 | 181.152 |
| pca_Vw_512 | 63.421 | 42.595 | 62.058 | 106.544 | 138.779 |

The other ranks fall between these and are in `analysis/margin.json`.

The projection designs fail because the head inputs are not low-rank:

| k | mean ‖(I−P)x‖/‖x‖ (V_x, evaluation set) | max | share of ‖W‖² in V_w | share of ‖W‖² in V_x |
|---:|---:|---:|---:|---:|
| 64 | 0.7985 | 0.9726 | 0.2371 | 0.0359 |
| 128 | 0.7449 | 0.9405 | 0.2765 | 0.0640 |
| 256 | 0.6736 | 0.8903 | 0.3474 | 0.1178 |
| 512 | 0.5815 | 0.7984 | 0.4748 | 0.2241 |

Even 512 of 2,048 directions leave 58% of the hidden state's norm, and the head rows have most of their energy outside the hidden-state subspace. The product bound ρ_r·‖(I − P)x̃‖ is then tens of logits.

Reading the two tables together:
- **Greedy:** bits4's radius of about 7 (2R ≈ 14) still separates the winner in most generated positions, because the top-1 gap is large.
- **Top-20:** a few hundred candidates would need R ≲ 1–2. That is 4 to 7 times tighter than bits4, which in Q6_K terms means about 6 bits per weight: the full row. **An exact top-20 screen that reads much less than the head does not exist with worst-case bounds on this model.**

### 4.4 Router screening (F32, top-8 of 256 per layer)

Computed inline in the dump tool on the router inputs (`hc_mixed_ffn` tap) against the GGUF's F32 `ffn_gate_inp` weights.
- bf16 sketch: round-to-nearest-even, R = u/(1−u)·Σ|w′_i·x_i| with u = 2⁻⁸.
- int8 sketch: per-row symmetric int8 with scale s = max|w|/127, R = (s/2)·‖x‖₁.
- 301,920 records: 40 layers × 7,548 positions. The generated sequences contribute one more position each than the head study, because their last generated token is also routed.

| sketch | mean | p50 | p99 | max | min | violations |
|---|---:|---:|---:|---:|---:|---:|
| bf16 | 10.8850 | 10 | 19 | 36 | 8 | 0 |
| int8 | 93.9279 | 87 | 204 | 243 | 9 | 0 |

- Per-layer bf16 mean ranges from 10.2105 (layer 18) to 12.0703 (layer 37).
- The gap between the 8th and 9th exact router logits is small (mean 0.04694, min 5.84·10⁻⁸). That is why bf16's relative bound works and int8's absolute one does not.
- Bytes per layer: bf16 sketch 1,048,576 + 10.8850 × 8,192 (candidate F32 rows) = 1,137,746 B, against 2,097,152 B F32. Per token, all 40 layers: 45,509,825 B against 83,886,080 B (54.25%), a saving of 38,376,255 B at N=1.
- The N=3 union for the router was not measured.

Exactness note: the engine's routing weights are softmax over all 256 logits, then renormalized over the top-8 (`layers.cpp` `moe_route`). Mathematically only the top-8 logits matter. But the float value of the full-softmax denominator changes the rounding, so the result is not bit-identical unless the full softmax is kept. The non-candidates' softmax contribution can be bounded but not computed exactly. Under the keep rule (deterministic, KL gate) the difference should be negligible; this was not measured.

## 5. Bytes per pass

Full head: 417,177,600 B. Generated positions throughout, from `bench/results/m7.15/bytes_by_subset.md`.

Two layouts for the 4-bit sketch:
- **Full-row refine:** the sketch is a separate copy, and candidates re-read the 1,680 B row. This needs 1,184 + 1,680 B of storage per row and reads more than today whenever there are more than 73,313 candidates ((417,177,600 − 248,320 × 1,184) / 1,680 = 73,313.5).
- **Split planes:** the head is re-packed into plane A (top 4 bits, scales and residual norms, 1,184 B per row) and plane B (the low 2 bits, 512 B per row). The values are the same, so this is lossless. Candidates read plane B.
  - The table below charges 512 B per candidate. If the refine re-reads plane A to reassemble q for the bit-identical dot (section 3.4), add 1,184 B per candidate: for greedy N=1 that is 912.21 × 1,184 = 1,080,057 B more (70.85% instead of 70.59%).
  - Worst case, when every row is a candidate: 1,696 B per row, 100.95% of today's head.

| design (split planes) | K | N | candidates mean | bytes | % of head | implied µs | saved µs |
|---|---:|---:|---:|---:|---:|---:|---:|
| bits4 | 1 | 1 | 912.21 | 294,477,933 | 70.59 | 527.2 | 219.7 |
| bits4 | 1 | 3 | 2310.37 | 295,193,790 | 70.76 | 598.6 | 247.3 |
| bits4 | 20 | 1 | 119283.06 | 355,083,808 | 85.12 | 635.7 | 111.2 |
| bits4 | 20 | 3 | 176283.54 | 384,268,053 | 92.11 | 779.2 | 66.7 |
| bits3 | 1 | 1 | 181980.13 | 370,201,698 | 88.74 | 662.8 | 84.1 |
| bits3 | 20 | 1 | 248320.00 | 421,150,720 | 100.95 | 754.0 | −7.1 |

Over all positions, teacher-forced included, bits4 greedy N=1 is 73.97% of the head bytes on the teacher-forced set and 70.59% on the generated set. The full table, including the full-row layout, is in `bench/results/m7.15/bytes_table.md` and `bytes_by_subset.md`.

## 6. Time model and its limits

**Assumption (stated, not measured):** the head phase time scales with the bytes it reads.
- Measured head phase (critical path, work max + barrier, `bench/results/m7.8/table_final.md`): 746.9 µs at N=1 and 845.9 µs at N=3.
- The N=1 median work of 717.04 µs over 417,177,600 B is 581.8 GB/s.

Implied µs = measured × bytes / 417,177,600. This is optimistic for five reasons:
- **Compute is not reduced.** The screen does the same number of dot-product MACs on 4-bit values as the full head does on 6-bit ones, plus about 128 extra MACs per row per token for the Hölder bound. At N=3 the head is partly compute-bound (845.9 vs 746.9 µs for the same bytes), so the N=3 saving is overstated.
- **The design adds a phase.** Screen, then a grid barrier to agree on the K-th lower bound across workgroups, then refine. The audit measures 6–10 µs of fixed cost per phase (barrier, ramp, skew).
- **Candidates are uneven across workgroups.** With p99 at 23,006.9 candidates (generated, greedy) in one pass, a few workgroups get most of the refine work. That is skew, not bytes.
- **The upper bounds have to be stored.** At N=3 they do not fit in LDS (about 4,139 rows × N × 8 B per workgroup), so they go to global memory, which stays in L2: about 2 MB written per token, not counted above.
- **The candidate rows are random 512 B reads.** Their efficiency is not measured.

A realistic N=1 greedy gain is therefore somewhat below 219.7 µs, and the N=3 gain well below 247.3 µs. Neither has been measured.

## 7. Recommendation

1. **Do not build** the projection screens or the 2- or 3-bit sketches. They prune nothing for top-20 and almost nothing for greedy (table 4.1).
2. **4-bit split-plane head: build only as a low-priority prototype**, after the audit's larger items (A: verify-pass redesign, B: fusions, E: per-workgroup top-k sampler).
   - Expected gains by the bytes model: about 2.2% of an N=1 greedy pass and about 1.5% of an N=3 greedy pass; for production sampling (top-20), about 1.1% at N=1 and 0.4% at N=3, before the costs in section 6.
   - Design sketch:
     - **Pack:** re-pack `output.weight` into plane A (per 256-block: 128 B high nibbles, 16 B sc, 2 B d, 2 B residual norm ‖e_B‖ in fp16 rounded up; 1,184 B per row) and plane B (per 256-block: 64 B low 2-bit pairs; 512 B per row). No values change, so the parity path is untouched.
     - **Phase H1 (screen):** stream plane A. For each row and token, compute s with the existing int dot4 path using q′ = 4·h + 1.5 as the effective quant: integer 2·(4h) + 3 on doubled scales, with the −32 offset through the existing x sums. Compute R = min(Hölder, Cauchy-Schwarz) + γ slack from the per-sub-block ‖x̃_j‖₁ and per-block ‖x̃_B‖₂, which the activation quantizer can emit next to the x sums. Keep each workgroup's top-K lower bounds per token and write u_r per (row, token).
     - **Barrier**, then every workgroup merges the 60 local top-K lists into T per token.
     - **Phase H2 (refine):** each workgroup scans its own rows' u_r. For candidates (u_r ≥ T for any token in the window), read plane B (and plane A again), reassemble q, and run today's Q6_K dot. The logits are then bit-identical to today's head for candidates, and the existing running max / top-k epilogue gives an identical argmax and top-20.
     - **Validation:** greedy output bit-identical to today's on the needles and the 12 prompts; speculative output still equal to plain decode; a paired A/B of the head phase.
   - Combined with audit item E (per-workgroup top-k), the refine phase could merge top-k on the fly and the separate sampler could go.
3. **Router bf16 screen: low priority.** About 38.4 MB per token saved at N=1, about 66 µs if bandwidth-bound (an estimate). But the refine needs the global top-8 threshold. It would have to be folded into the existing "top-8 + shared gate/up" phase, about 11 rows × 8 KB fetched by the routing workgroup, which adds latency there. The router phase is mostly fixed cost (the audit's inherent share is 136 of 392.8 µs). Not worth building before the phase-count work in audit A/B.
4. **The study does not cover:**
   - Tighter but non-provable (statistical) bounds. These would break exactness and are out of scope.
   - A 5-bit sketch. Its sketch alone is 1,440 B per row, 85.71% of the head, which is already worse than bits4's 70.59% for greedy. For top-20 its total is at least 85.71% against bits4's 85.12% (generated, N=1), so it cannot be a meaningful gain either.
   - Measured GPU costs.

## 8. Files

New:
- `src/tools/headscreen/dump.cpp`: `maavo-headscreen-dump`, which saves the head inputs and does the inline router screening.
- `scripts/study/m715_dump.sh`: the dump batches; each runs under `scripts/gpu_run.sh nice -n 19 ionice -c 3`. `bench/results/m7.15/run_all.sh` runs the five batches.
- `scripts/study/m715_py.sh`: runs the study scripts with a numpy that links OpenBLAS.
  - The system numpy links the reference netlib BLAS: an F32 GEMM of 7,536 × 2,048 × 2,048 took 18.08 s, against 0.134 s with OpenBLAS.
  - It uses the uv-managed CPython 3.12 with the numpy 2.5.5 and pyyaml wheels already unpacked in the uv cache. Nothing was installed.
- `scripts/study/m715_headscreen.py`: the main analysis; its two passes took 1,047 s.
- `scripts/study/m715_margin.py`: the logit-structure and radius diagnostic.
- `scripts/study/m715_router.py`, `m715_bytes.py`, `m715_gen_bytes.py`, `m715_tables.py`: aggregation and tables.

Changed:
- `CMakeLists.txt`: two lines, one `add_executable` and one `target_link_libraries` for `maavo-headscreen-dump`, next to `maavo-ref`. Built in `build_m715` with `-DMAAVO_GPU=OFF -DMAAVO_REF_MARCH=znver4`, `-j4`.

Results in `bench/results/m7.15/`:
- `tok/`: token ids.
- `dump/`: head inputs `*.x`, about 80 MB in all; positions `*.tsv`; router stats `*.rt.tsv`.
- `analysis/headscreen.json`, `counts.npz`, `margin.json`, `bases.npz`.
- `router.json`, `tables.md`, `bytes_table.md`, `bytes_by_subset.md`.
- Logs: `dump_run.log`, `analysis.log`, `margin.log`.

No file under `src/server`, `src/engine`, `src/platform`, `src/kernels` or `src/cpu/ref` was touched.
