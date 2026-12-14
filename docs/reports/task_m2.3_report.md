# Task M2.3 report: F32 oracle logits, expert routing skew, cache simulation, router prediction, miss cost

Date: 2026-12-11. Model: Qwen4-35B-A3B UD-IQ4_XS. CPU only (12 threads), GPU never touched, nothing committed, plan and spec untouched.
All data below comes from one `maavo-ref` run over `bench/corpus/parity_all.txt` (10 chunks x 4096 tokens, each chunk a fresh context, 40,960 positions, all 40 trunk layers). Files are in `bench/results/m2.3/`.

## 1. Verdict

- **Oracle base written and checked.** `bench/results/m2.3/ref-f32/base.kld` (10.17 GB, llama-perplexity `--kl-divergence-base` layout, 10 chunks, n_ctx 4096) holds the F32 reference's log-probs.
  - `maavo-ref --kl-base base.kld` on its own base (first 2 chunks): mean KL **-0.000000** (the printed value is a rounding of ~1e-8), max 0.000055, top-1 100%, PPL identical. It is not exactly 0 because the format stores 16-bit quantised log-probs.
  - The llama.cpp HIP base against the F32 reference: the same run scored our F32 logits against `logits_c4096.kld` while writing, giving mean KL **0.021840** (top-1 96.59%, PPL 2.32846 / 2.31905), which matches the M2.1 figure of 0.0218. That is KL(HIP || F32), the direction llama-perplexity uses.
- **Routing is strongly skewed, but the best cache policy is a decayed-frequency / recency one, not a static profile.** At 180 slots per layer (70.3% residency), the best honest policy (LFU with decay, half-life 125 tokens) hits **99.38%**, i.e. **1.99 misses per token** over all 40 layers (about 0.05 per layer). The static oracle at S=180 hits 97.70% (7.37 misses/token), and the honest held-out static profile only 92.1% (25.3 misses/token).
- **A frequency profile does not transfer across domains.** Code is essentially uncorrelated with the other domains (Spearman about 0), so a profile trained on the other five parts fails on code and Chinese (held-out static hit at S=180: code 89 to 90%, zh 84%).
- **One-layer-ahead prediction is useful but not a cure.** Layer L+1's router applied to the state at the end of layer L has 82.3% (k=8), 91.7% (k=12), 94.5% (k=16) coverage of the true experts. It catches 63% / 80% / 87% of the best policy's misses. But those misses are so rare (about 2 per token) that the whole stall is small to start with: **125 µs/token without prefetch (about 2.8% of a 4.4 ms token)**, 74 µs with prefetch, 59 µs with the CPU lane, 41 µs with both (all with the stated model assumptions, section 7).

## 2. What was built (all additive, no existing behaviour changed)

| Change | Where |
|---|---|
| `--write-base FILE`: writes llama-perplexity's base format from our logits (`kld_quantise_row`, the writer arithmetic from M2.1). Tokens and chunking come from `--kl-base` (whose KL is then also reported) or from `--tokens` split into `--ctx` sized chunks. | `src/tools/ref/main.cpp` |
| `--routing-no-logits`: routing records with ids and weights only (the router logits would add 1.7 GB). | same |
| `--predict PREFIX`: router-prediction experiment (section 4). | `src/cpu/ref/layers.h` (`PredictTap`, `Hooks::predict`), `src/cpu/ref/model.cpp` (`predict_next`), `main.cpp` |
| Analysis | `scripts/tools/m23_analyze.py` (stdlib + numpy, `python3 -I`; stages skew, sim, pred, cost) |

Notes:
- The shared `CMakeLists.txt` was being edited by another agent (it referenced a not-yet-existing `bench/kernels`), so I did not touch it. I built `maavo-ref` from a private CMake project in my scratchpad that compiles the repo's sources with the same flags (`-O3 -march=znver4`). The shared build tree and `maavo_tests` were not rebuilt or run by me; a re-build once the CMake tree is consistent is advisable. The new code paths were checked with a 45-token smoke run (file sizes exactly as computed, self-KL 6e-6, prediction vs routing consistency).
- **Tokenization.** The base's 40,960 tokens are bit-identical to `maavo-tokenize --no-escape --ids --no-bos -f parity_all.txt` (the whole file has 42,232 tokens, not the README's 42,230: the README counts were made with escape processing on, which changes the C++ part to 6,665 tokens instead of 6,667). Token ranges per part used here: prose [0, 11673), cpp [11673, 18340), py [18340, 23147), de [23147, 29718), zh [29718, 36439), sv [36439, 40960) (sv truncated at 4,521 tokens by the dropped partial chunk).
- The oracle run took 767.6 s (53.4 tok/s, including quantising and writing 10 GB, routing and the prediction hook).
- Python note: this machine's Python 3.14 defaults to forkserver; the script uses an explicit `fork` context.
- `kld_between_bases.py` has a floor: comparing `base.kld` with itself gives mean KL 0.0277 (it renormalises the clipped tail). Its F32-vs-HIP numbers (0.0453 one way, 0.0455 the other, `kld_f32_vs_llamahip.log`, `kld_llamahip_vs_f32_reverse.log`) are therefore inflated by about 0.028 and are **not** the sanity check. The authoritative one is the maavo-ref number above (0.021840).

## 3. Skew (a) [measured]

Source: `skew.json`. Selections: 8 per token per layer, 327,680 per layer.

| top-S experts by frequency | 64 | 128 | 170 | 200 |
|---|---|---|---|---|
| share of selections, mean over 40 layers | 76.6% | 92.4% | 97.0% | 98.8% |
| worst layer | 61.3% (L14) | 84.8% (L0) | 93.5% (L0) | 97.2% (L0) |
| best layer | 84.4% (L19) | 96.0% (L24) | 98.7% (L19) | 99.6% (L19) |

- Entropy of the per-layer expert distribution: mean 6.70 bits (max possible 8), range 6.27 (L17) to 7.23 (L0). Layer 0 is the flattest. 77 (layer, expert) pairs of 10,240 were never selected in this corpus. Weight-mass (router weight) covered by the top-180: 98.2% on average.
- **Rank stability across parts** (Spearman of per-layer counts, mean over layers; the per-layer mean of the off-diagonal pairs is 0.17 to 0.39):

| | prose | code(cpp+py) | de | zh | sv |
|---|---|---|---|---|---|
| prose | 1 | -0.02 | 0.74 | 0.48 | 0.72 |
| code | | 1 | -0.01 | -0.08 | -0.05 |
| de | | | 1 | 0.51 | 0.79 |
| zh | | | | 1 | 0.48 |

  cpp vs py: 0.70. Overlap of the top-170 sets between groups: 0.67 to 0.86 (code the lowest, 0.67 to 0.70). Reading: natural-language domains share a ranking; **code uses a different expert population**, so a single static profile is domain-sensitive. Caveat: the parts are small (4.5k to 11.7k tokens, so 36k to 93k selections over 256 experts per layer), so low-count experts are noisy; the sets are far more stable than the rank correlation suggests.

## 4. Router-prediction hook (3) [definition]

For every trunk layer L < 39 and every token, `predict_next` computes the top-16 experts layer L+1's router would select (descending router logit; ties to the lower id), from a residual state that exists before layer L+1's mixer has run:

- **Tensor**: the hyper-connection residual `H` of the token, `[4 streams x 2048]` in F32 (exactly what `run_block` operates on).
  - **Variant 0 (end of L)**: `H` after layer L's FFN combine = the input of layer L+1.
  - **Variant 1 (start of L)**: `H` entering layer L (output of layer L-1, before layer L's PLE/engram injection), i.e. two blocks before the target.
- **Computation** (the same function `moe_forward` gets its input from, using layer L+1's own weights): per-stream grouped RMSNorm with `hc_ffn_norm` of layer L+1; `hc_ffn_down_inject` (rows 0..255 only used), SiLU of `z/4`, `hc_ffn_up`, per-element sigmoid gate, mean over the 4 streams -> `a` [2048]; router logits = `ffn_gate_inp` (F32) · `a`; top-k by logit (softmax is monotone).
- **Approximation, stated plainly.** The true router input of layer L+1 is `hc_mix` applied to the residual **after layer L+1's token mixer** (GDN or QSA) has been added. That state does not exist at the end of layer L, so the prediction skips the mixer's contribution (and, for variant 1, also layer L's whole block and PLE injection). Nothing else is approximated; the same norms, gates and router weights are used.

## 5. Cache simulation (b) [measured on the stream]

Setup: per layer, an independent cache of S slots; tokens are processed one at a time in corpus order, for each token the 8 selected experts are looked up (hits are touched first, then the misses inserted), over all 40,960 tokens as one continuous stream (chunk resets are not seen by the cache; the cold start is filled once). **This approximates decode**: it uses the prefill positions of teacher-forced text in single-token order. Real decode differs (sampled instead of corpus text, batched verification windows, and the routing of a generated token follows its own context), so these hit rates are measurements of this stream, not a promise for decode.
Policies: static top-S (oracle = profile from the same data; held-out = profile from the other 5 parts, tested on the 6th, token-weighted over the 6 folds); LRU; LFU with decay (score doubles per half-life; a miss is admitted only if its score beats the weakest resident; `noadmit` variants always admit; half-lives 32 to 16,000 were tried; the best was tuned on the same stream, a mild optimism of the order of 0.0005 hit rate); hybrid = static top-(S-32) + 32-slot LRU (oracle and held-out profile, LRU cold at each fold start).

Hit rate over selections (mean over layers) / misses per token (summed over the 40 layers), `sim_misses.json`:

| policy | S=128 | 150 | 170 | **180** | 190 | 200 | 220 | misses/token at 180 |
|---|---|---|---|---|---|---|---|---|
| static, oracle | 92.37 | 95.17 | 96.99 | **97.70** | 98.30 | 98.80 | 99.54 | 7.37 |
| static, held-out (honest) | 81.53 | 86.97 | 90.39 | **92.10** | 93.54 | 94.93 | 97.26 | 25.28 |
| LRU | 97.79 | 98.64 | 99.15 | **99.34** | 99.50 | 99.62 | 99.80 | 2.12 |
| LFU decay, half-life 125 (no admission) | 97.95 | 98.73 | 99.20 | **99.38** | 99.52 | 99.64 | 99.80 | **1.99** |
| LFU decay, half-life 1000 | 96.96 | 98.15 | 98.87 | 99.15 | 99.37 | 99.54 | 99.78 | 2.73 |
| LFU decay, half-life 16000 | 93.26 | 95.73 | 97.33 | 97.96 | 98.48 | 98.91 | 99.53 | 6.54 |
| hybrid static(S-32)+LRU32, oracle | 96.26 | 97.72 | 98.64 | 98.98 | 99.27 | 99.49 | 99.80 | 3.26 |
| hybrid static(S-32)+LRU32, held-out | 95.24 | 97.05 | 98.24 | **98.68** | 99.04 | 99.33 | 99.73 | 4.22 |

(Values in %. Misses per token at S=128/150/170/180/190/200/220 for the best policy: 6.55 / 4.05 / 2.55 / 1.99 / 1.53 / 1.16 / 0.63.)

- Dynamic policies beat even the oracle static set because consecutive tokens' routing is strongly correlated: **previous token's same-layer selection alone covers 54.2% of the next token's experts** (8 slots), while the static top-8 covers 28.2%.
- Short memory wins: half-lives of 64 to 250 tokens are the best; the long-memory LFU (frequency-like) is clearly worse. LRU is within 0.04 points of the best.
- Per part at S=180 (best policy): prose 99.66, cpp 98.23, py 98.60, de 99.81, zh 99.88, sv 99.80. Per layer: min 98.54, max 99.81. Code is the hardest domain for every policy. The held-out static profile per part: prose 94.2, cpp 89.3, py 90.1, de 97.9, zh 84.0, sv 96.6.
- The hybrid with a held-out profile needs a profile only to seed the static part; as the pure dynamic policies need none, the profile file mainly helps the cold start (not simulated separately: the dynamic policies start empty here and the cold start is a few hundred tokens of a 40,960-token stream).

## 6. Prediction accuracy (c) [measured]

Source: `prediction.json`. Layers 1 to 39 (layer 0 has no predecessor), mean over tokens: fraction of the true 8 experts of layer L+1 inside the predicted top-k.

| | k=8 | k=12 | k=16 |
|---|---|---|---|
| variant 0 (end of L) | **82.3%** | **91.7%** | **94.5%** |
| variant 1 (start of L) | 67.9% | 78.5% | 83.4% |
| baseline: static top-k by frequency | 28.2% | 36.0% | 42.2% |
| baseline: previous token's own experts (k=8) | 54.2% | | |

Per layer (variant 0, k=8): min 43.4% (layer 1) to max 94.5% (layer 27); k=16: 57.0% (layer 1) to 99.7% (layer 33). Variant 1 is far worse in the first layers (layer 1: 7.3% at k=8). By part (variant 0, k=8): prose 83.7, cpp 75.1, py 77.1, de 85.4, zh 86.5, sv 84.5.

**Prefetchable misses** (misses of the policy at S=180 whose expert is in the predicted top-k; denominator = all 81,415 misses of 40,960 tokens x 40 layers for the best policy; layer 0 has no prediction and holds 4,132 of them, i.e. 5.1%; the fractions below are of the layers 1 to 39 misses, 77,283):

| policy at S=180 | misses/token | v0 k=8 | v0 k=12 | v0 k=16 | v1 k=8 | v1 k=12 | v1 k=16 |
|---|---|---|---|---|---|---|---|
| LFU decay hl125 (best honest) | 1.99 | **62.9%** | 80.2% | **86.9%** | 41.4% | 56.2% | 64.9% |
| hybrid held-out | 4.22 | 64.4% | 81.4% | 87.7% | 43.1% | 58.0% | 66.5% |
| static oracle | 7.37 | 66.0% | 82.5% | 88.5% | 45.1% | 59.8% | 68.2% |

The price of prefetching is link traffic: for the best policy, prefetch copies per token (predicted, not resident) are 5.2 / 12.4 / 23.0 for v0 k=8/12/16 (precision of those copies 23% / 12% / 7%) and 12.8 / 23.7 / 37.4 for v1. The wrong ones only waste PCIe time in this model, they are not inserted into the cache.

## 7. Expected miss cost per token (d) [model, ESTIMATE]

Source: `cost.json` (105 configurations, all 40,960 tokens, `scripts/tools/m23_analyze.py cost`). The cache and prediction results above are measurements; the timing is a small model with these assumptions:

- Lane costs per 1.71 MB expert: zero-copy read for a demand miss **63 µs**; SDMA copy for a prefetch **72.5 µs**; the copy and the kernel's reads share **one** PCIe link (FIFO, one transfer at a time; a demand miss waits for the copy already in flight but goes ahead of queued ones).
- CPU lane: **29 µs/expert** is the DDR5 read at 59 GB/s. Its compute is an **estimate**: the expert GEMV is memory-bound (about 3.1 M multiply-adds, 6.3 Mflop per expert, which needs about 217 Gflop/s to hide inside the 29 µs read), so I show two cases: compute fully overlapped (29 µs/expert) and compute not overlapped and as long as the read (58 µs/expert). Plus a 1.72 µs round trip per layer in which the lane is used. The CPU lane can only start when the true router output exists (it needs the actual input vector), so it serves demand misses only; each demand miss goes to whichever lane finishes first.
- Layer timeline (no stalls): `tau` per layer, of which the first `alpha = 0.5` is the token mixer, then the MoE. Prefetch for layer j is issued at the end of layer j-1 (v0, window = the mixer, 0.5 tau) or at the start of layer j-1 (v1, window = 1.5 tau). **`tau` and `alpha` are assumptions**, not measured: `tau = 110 µs` is the plan's 226 tok/s roofline (4.4 ms per token), alpha is a guess; 170 and 250 µs are shown as sensitivity.
- Ignored: the cost of computing the prediction (about the cost of an hc_mix + router per layer), slot-fill copies for admitted misses (they would add link time off the critical path), hit-compute overlap with the miss wait, verify windows/multi-token batches (which would raise misses per token), the MTP block.

Mean stall per token in µs (p99 in brackets), best honest policy (LFU decay hl125, S=180, 1.99 misses/token), tau = 110 µs. Ideal token time 4,400 µs (227 tok/s):

| configuration | PCIe lane only | + CPU lane (29 µs/expert) | + CPU lane (58 µs/expert) |
|---|---|---|---|
| no prefetch | **125** (1071) | **59** (515) | 106 (843) |
| prefetch v0 k=8 | 84 (714) | 44.5 (362) | 69.5 (562) |
| prefetch v0 k=12 | 76 (686) | 41.7 (347) | 61 (516) |
| prefetch v0 k=16 | **74** (682) | **41** (346) | 59 (509) |
| prefetch v1 k=8 | 94 (753) | 39 (306) | 71 (538) |
| prefetch v1 k=12 | 86 (734) | **34** (294) | 60 (484) |
| prefetch v1 k=16 | 87 (791) | **34** (308) | 58 (497) |

- Without prefetch the stall is just misses x 63 µs (1.99 x 63 = 125 µs); the median token stalls 63 µs and the p99 token 1,071 µs. That is **2.8%** of an ideal token (4,525 µs vs 4,400 µs, i.e. about 221 tok/s instead of 227 for this component alone).
- Prefetch removes up to 41% of that stall on the PCIe lane (74 µs). With the half-layer window (v0) only about 1 copy fits before the MoE starts; v1 has a larger window but its prediction is weaker and floods the link (1.5 to 2 ms of link time per token at k=16).
- The CPU lane halves the no-prefetch stall (125 -> 59 µs) if its compute overlaps the read, and only reduces it by 15% (106 µs) if it does not. Both lanes plus prefetch reach 34 to 41 µs.
- Sensitivity to the layer time (best policy): at tau = 170 µs, no prefetch stays 125 µs, v0 k=12 PCIe-only 58 µs, v0 k=12 + CPU(29) 28.8 µs; at tau = 250 µs, v0 k=16 + CPU(29) 18.8 µs. A longer layer gives prefetch more room; a shorter one less.
- Other policies for comparison (tau = 110, no prefetch, PCIe only): hybrid with held-out profile (4.22 misses/token) 266 µs; static oracle (7.37) 464 µs. With v0 k=16 + CPU(29) these become 87 and 150 µs.
- Link use: PCIe time per token for demand and prefetch copies is 125 µs (no prefetch) up to about 1 ms (v0 k=16) and 2 ms (v1 k=16) of the 4.4 ms token, so the link is never the bottleneck at this miss rate. Wrong prefetches are the cost.

## 8. Expert profile file (5)

`bench/results/m2.3/expert_profile_iq4xs.bin` (61,472 bytes) + `expert_profile_iq4xs.json` (layout, sha256, per-layer coverage, and the same counts and rank order in plain JSON). Layout: 8-byte magic `MAVOEPRF`; little-endian `uint32` version=1, n_layer=40, n_expert=256, top_k=8; `uint64` n_tokens=40960; then `uint32 counts[40][256]` and `uint16 rank[40][256]` (expert ids, most to least selected, ties to the lower id). Counts are selections of the 40,960-token, six-domain corpus, expert ids are the GGUF expert-axis indices. Use it as a seed, not as the policy: section 3 shows that a profile transfers poorly to a domain it was not built from (code, Chinese).

## 9. What is not verified or not done

- Everything is prefill order of teacher-forced text, one stream; true decode, speculative verify windows (several tokens per step touch the union of their experts) and multi-user interleaving are not measured.
- Layer time `tau`, mixer fraction `alpha`, the CPU-lane compute cost and the prefetch/demand link priority are assumptions, not measurements; the PCIe model is a single FIFO with no contention from the kernel's own reads (M0.2 measured kernel slow-down of 8.5% beside copies).
- The prediction hook cost and the slot-fill traffic are not included; prefetched experts that are wrong are discarded, not cached (no pollution).
- Dynamic policies were tuned (half-life) on the same stream; only the static profile has an honest held-out variant.
- The F32 base is the F32 reference's own output; it is as trustworthy as the M2.1 report says (section 8 there), no better.
- `maavo_tests` / the shared build were not rebuilt by me (see section 2). `bench/results/m2.3/` is 9.7 GB, mostly `ref-f32/base.kld`.
- I did not look at expert 'identity' (which experts are hot, shared across layers), only counts.
