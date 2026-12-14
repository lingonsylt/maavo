# Task M5.1 report: MTP draft acceptance study (CPU)

Status: **done for UD-IQ2_XXS (full set), partial for UD-IQ4_XS (one prompt per type), with one unresolved finding (section 4).** CPU only, 6 threads, no GPU or HIP call.

## 0. Headline numbers (read section 4 before using them)

E[accepted + 1] per verify pass, full-vocabulary draft head, greedy generation (exact measurement, 2148 drafted positions per type on IQ2_XXS):

| task type (IQ2_XXS) | k=1 | k=2 | k=3 | k=4 |
|---|---|---|---|---|
| chat (3 prompts) | 1.770 | 2.318 | 2.689 | 2.952 |
| code (3) | 1.808 | 2.433 | 2.902 | 3.262 |
| math (3) | 1.934 | 2.779 | 3.534 | 4.196 |
| multilingual de/zh/sv chat (3) | 1.824 | 2.460 | 2.939 | 3.298 |

Same measurement on UD-IQ4_XS, **one prompt per type, 716 positions each** (so a ±0.04 to 0.05 band, and prompt-specific):

| task type (IQ4_XS) | k=1 | k=2 | k=3 | k=4 |
|---|---|---|---|---|
| chat_1 | 1.911 | 2.464 | 2.656 | 2.703 |
| code_1 | 1.853 | 2.309 | 2.448 | 2.489 |
| math_1 | 1.948 | 2.585 | 2.863 | 2.936 |
| ml_de | 1.884 | 2.395 | 2.541 | 2.574 |

- k=1 agrees between the two files (the first draft is about 77 to 95% accepted). **Depth k>=3 does not: IQ4_XS is far lower** (k=4: 2.5 to 2.9 against 3.0 to 4.2). I traced this to the MTP block and output head weights of each file, not to the trunk or the text (section 4). I could not decide which behaviour is the "true" one. **For sizing, use the IQ4_XS numbers (the lower ones) as the conservative case until that is resolved.**
- Reduced head: restricting the draft argmax to the top V tokens costs acceptance mostly at V=4096 and 8192; V=32768 loses 4 to 8% of E at k=4 (1 to 3% at k=1) (section 5). V=16384/32768 is where the byte saving (about 8x to 15x on the head) is nearly free.

## 1. Correctness check of the CPU reference's MTP path

**Method:** read `graph_mtp` (`ref/llama.cpp/src/models/qwen4exp.cpp:590-688`) and the drafting driver (`common/speculative.cpp` around 2300-2650) line by line against `RefModel::eval_mtp` (`src/cpu/ref/model.cpp`), then test the conventions empirically (section 1.2). No llama.cpp MTP run was done (the CPU llama.cpp build here has no speculative tool, and running one was outside the CPU budget), so there is **still no numeric parity reference for the MTP block**; this is source agreement plus behavioural evidence.

### 1.1 Source comparison (all agree; no change to the reference was needed)

| Point | llama.cpp | `eval_mtp` | Match |
|---|---|---|---|
| Hidden state fed in | `res->t_h_nextn` = the 4-stream residual `res_hc` after block 39, **before** the final mixer (`:566`), flattened to 8192 | `eval()` returns `H` before `compute_logits`; `eval_mtp` takes it as `h_prev` | yes (pre-final-mixer, all 4 streams) |
| Norm on h | one RMSNorm over all 8192 with `nextn.hnorm` [8192] (`build_norm(h, hnorm, ...)`, then reshape to [2048, 4]) | one `rmsnorm` over `hd` = 8192 | yes |
| Norm on the embedding | RMSNorm(tok_embd[x]) with `nextn.enorm` [2048], repeated to the 4 streams | same, copied to every stream | yes |
| Concatenation order | `ggml_concat(e_norm, h_norm, 0)`: embedding first, then h | `X = [en | hn_s]` | yes |
| Projection | `eh_proj` [4096 -> 2048] applied per stream, one matmul over hc*n rows | `matmul(eh_proj, X, 2E, ..., n*hc)` | yes |
| Block | HC-mix attn, QSA (block 40 own K/V, own indexer keys, k-pool ratio 4), HC-combine, HC-mix ffn, MoE with block-40 experts + shared expert, HC-combine; no PLE | `run_block(il=40, trunk=false)`; own `QsaState` for layer 40 | yes |
| Next draft step input | the block's `res_hc` after the last combine (before the head mixer) | `h_nextn_out` of `eval_mtp` = `H` after `run_block` | yes |
| Head | `nextn.hc_head_*` mixer, then the **trunk** `output.weight` | `compute_logits(mtp.head)` with the trunk `output` | yes |
| Position / pairing | token x_p with h of position p-1 at position p; predicts x_{p+1}; the first token of a sequence gets zeros (`pending_h` zero-init, `speculative.cpp:2318`); draft step i of a round sits at `pos0+i+1` | same convention; zeros at position 0 | yes |
| Draft choice | argmax of the draft logits (`cur_p->data[0]`, `p_min` = 0) | argmax | yes |
| Cache after a round | rejected draft cells are overwritten or removed (`seq_rm`) before the next catch-up | **new** `RefModel::truncate_mtp(n)` | see below |

Only addition to the reference: `RefModel::truncate_mtp`, `output_type_name`, `output_row_bytes` (`src/cpu/ref/model.{h,cpp}`). `truncate_mtp` drops K/V/indexer rows and the pooled blocks that are no longer complete. **Verified bit-exact:** running a 5-step speculative chain, truncating, and re-running the real step gives logits `memcmp`-identical to never having speculated, for 5 cache lengths crossing k-pool block boundaries (`maavo-ref ... --study-selfcheck`, report `bench/results/m5.1/selfcheck_truncate.json`).

### 1.2 Empirical check of the h pairing (`--study-ablate`, d1 = argmax of the first draft, compared with the trunk's greedy token)

300 positions on each of 16 sequences (4 teacher-forced corpus files, 12 greedy generations), IQ2_XXS, 4800 positions in all:

| variant of h given with token x_t | d1 == trunk argmax |
|---|---|
| **correct: h_{t-1}, pre-final-mixer, 4 streams** | **79.8%** (3829) |
| h_t (the token's own position; leaks the trunk's own next-token prediction) | 65.9% (3161) |
| h_{t-2} | 50.9% (2441) |
| stream 0 only, copied to all 4 | 50.5% (2426) |
| zero h | 4.9% (236) |

The correct pairing is the best on all 12 generated sequences and on 3 of the 4 corpus files. **Exception: German verse (Faust), where h_t scores 53.3% against 42.7%.** I read that as the leak of the trunk's own prediction on text where the MTP is weak, not as evidence for another convention (h_t carries the trunk's logits for x_{t+1} by construction); I did not prove it. Per-sequence numbers: `bench/results/m5.1/<model>/ablate_*.json`.

Verdict: the MTP path matches llama.cpp's graph and driver by reading, and the pairing is behaviourally right. What is **not** verified: numeric equality with llama.cpp's MTP logits, and the open item that zero `pending_h` matches training (spec open item 3).

## 2. What was built and run

New / changed (all mine; none in `src/kernels`, `src/gpu`, `src/engine`):
- `src/tools/ref/mtp_study.{h,cpp}` (new), options in `src/tools/ref/main.cpp`, `src/cpu/ref/model.{h,cpp}` (three small methods), **`CMakeLists.txt` one line**: `maavo-ref` now also compiles `mtp_study.cpp` (shared file, flagging it).
- `scripts/bench/m5_1_prep.py` (prompt/corpus token files), `m5_1_rank.py` (frequency rankings), `m5_1_run.sh`, `m5_1_all.sh` (drivers), `m5_1_summary.py` (tables), `bench/mtp_study/prompts/ml_{de,zh,sv}.txt` (three new multilingual chat prompts; `bench/prompts` is untouched because other scripts glob it).
- Results: `bench/results/m5.1/` (git-ignored; reports, per-position TSVs, logs). Trunk caches (856 MB for everything in `bench/results/m5.1`, caches included: token ids, h_nextn, trunk argmax) are in `bench/results/m5.1/<model>/cache/` and can be deleted. Build dir `build_m51/` (not covered by `.gitignore`).

How the study works (`mtp_study.h` has the definitions):
1. **Phase A (trunk).** Greedy generation from the prompt (or a teacher-forced pass), recording per position the token, the trunk `h_nextn` and the trunk argmax. Cached on disk.
2. **Phase B (MTP).** MTP cache is caught up over the prompt in batches. At each scored position p (x_p = last verified token): step 0 = MTP(x_p, h_{p-1}) at position p gives d1 (this is also the cache write llama.cpp's catch-up would do); steps 1..3 feed the previous draft token and the MTP's own previous h at positions p+1..p+3, then the MTP cache is truncated to p+1. A draft is accepted if it equals the trunk's greedy token, and acceptance is a prefix chain. L = number of leading accepted drafts (0..4); for k < 4, accepted = min(L, k). E[accepted+1] = 1 + mean(min(L,k)).
3. **Reduced heads.** Full logits are computed once per MTP step and the draft argmax is taken over the V highest-ranked tokens only (identical to a head restricted to those rows). Each V feeds back its **own** draft tokens, so every V runs its own chain (chains that agree are shared; the run reports `mtp_steps_run`).
4. **Greedy mode is exact** (the sequence is the trunk's own greedy output, so the truth for every draft is known; `gen_truth_inconsistent_positions` = 0 in all 24 gen reports). **Teacher-forced mode is a lower bound**: d_j is only counted while the corpus still follows the trunk's greedy path (otherwise the true target context is unknown and the chain is cut; the cut count is in every table).

### Inputs (exactly)
- Models: primary UD-IQ2_XXS (`~/ai/models/gguf/unsloth-qwen4/UD-IQ2_XXS/...00001-of-00002.gguf`; MTP block Q4_K, output head Q5_K 1408 B/row); secondary UD-IQ4_XS (HF cache snapshot `85a51187...`; MTP block Q5_K, output head Q6_K 1680 B/row). F32 CPU math, KV F32, 6 threads.
- **chat:** `bench/prompts/chat_{1,2,3}.txt`; **code:** `code_{1,2,3}.txt`; **math:** `math_{1,2,3}.txt`; **multilingual:** `bench/mtp_study/prompts/ml_{de,zh,sv}.txt` (the hash-table question in German, Chinese, Swedish). All rendered with the chat template, llama.cpp defaults (thinking on, reasoning effort high), so the generated text is mostly the thinking trace. Non-thinking replies were **not** measured.
- Generation: 720 tokens each (no end-of-generation token was hit), 716 scored positions per prompt, 2148 per task type on IQ2_XXS; IQ4_XS only chat_1, code_1, math_1, ml_de (716 each).
- Teacher-forced (IQ2_XXS): first 2100 tokens of each `bench/corpus` file (prose_en = Pride and Prejudice, code_cpp = this repo's C++, code_py, text_de = Faust, text_zh = Hong Lou Meng, text_sv = Strindberg), 2064 positions each (positions from 32). Plus code_cpp on IQ4_XS and two cross runs (section 4).

## 3. Acceptance tables

Full tables (all V, all k, the distribution of the number accepted for k = 1..4, per-step cumulative rates, ±1 standard error, and the bytes per emitted token) are appended in section 8. Standard errors treat positions as independent; they are not (neighbouring positions share context), so real uncertainty is larger.

Distribution of accepted drafts, full head, IQ2_XXS greedy, P(accepted = a) at k = 4:

| type | a=0 | a=1 | a=2 | a=3 | a=4 |
|---|---|---|---|---|---|
| chat | 23.0% | 22.3% | 17.5% | 10.9% | 26.3% |
| code | 19.2% | 18.2% | 15.6% | 10.8% | 36.0% |
| math | 6.6% | 8.9% | 9.0% | 9.3% | 66.2% |
| multilingual | 17.6% | 18.7% | 15.7% | 12.0% | 35.9% |

Teacher-forced corpus text (IQ2_XXS, full head, lower bound), E[acc+1] at k=1/2/3/4: code_cpp 1.946/2.772/3.486/4.104, code_py 1.826/2.417/2.854/3.175, prose_en 1.900/2.486/2.786/2.915, text_zh 1.612/1.804/1.840/1.851, text_de 1.400/1.521/1.557/1.566, text_sv 1.397/1.494/1.516/1.523. German and Swedish verse/prose are low partly because the chain is cut where the corpus leaves the trunk's greedy path (about half the positions there); treat them as floors. Pride and Prejudice is probably memorised by the model, so prose_en is optimistic. The multilingual greedy chat sets (1.82 to 3.30) are the better multilingual estimate.

## 4. Unresolved: deep-draft acceptance depends strongly on the model file

Same prompts, same code, only the file differs (greedy, full head, L = 0..4 counts out of 716):

| prompt | IQ2_XXS | IQ4_XS |
|---|---|---|
| chat_1 | 61 84 103 89 379 | 64 256 258 105 33 |
| code_1 | 122 116 108 82 288 | 105 285 226 71 29 |
| math_1 | 43 59 67 76 471 | 37 223 257 147 52 |
| ml_de | 83 103 97 93 340 | 83 267 262 80 24 |

P(L>=1) is about the same; IQ2_XXS keeps a flat 85 to 90% conditional acceptance on drafts 2 to 4, IQ4_XS decays to about 30 to 40% by draft 4. Checks done:
- Not text looping: the share of repeated 4-grams in the generated text is similar in both (e.g. math_1 0.251 vs 0.246, chat_1 0.148 vs 0.137).
- Not the trunk: **cross runs** on teacher-forced code_cpp (`bench/results/m5.1/cross/`): IQ2_XXS's MTP block + head run on the IQ4_XS trunk states gives L counts 96 235 203 216 1314 (IQ2-like, E[acc+1,k=4] 4.171); IQ4_XS's MTP block + head on the IQ2_XXS trunk states gives 108 693 796 339 128 (IQ4-like, 2.848). Native runs: 111 249 230 198 1276 (IQ2) and 101 685 768 356 154 (IQ4). So the behaviour follows the **MTP block / output head weights of the file**.
- Not the truncation logic (bit-exact self-check) and not a k=1 issue (k=1 matches).
- Not resolved: why. Candidates, none tested: a quantization effect in the 4-bit (Q4_K) vs 5-bit (Q5_K) MTP block or the Q5_K vs Q6_K head acting differently on the MTP's self-fed h; an error in our Q5_K/Q6_K handling that only shows when h is fed back (those types are validated on the trunk in M2.1, the MTP tensors specifically are not); or a real property of the weights. A llama.cpp MTP run on the IQ4_XS file would settle which side is right; it needs a built `llama-speculative` (not present in `ref/llama.cpp/build-cpuref`) and is a CPU job I did not start.

## 5. Reduced-vocabulary draft head

**Ranking.** The study compared token frequencies on the corpus and greedy outputs. Two rankings were used, both complete permutations of the vocabulary (ties and unseen tokens by token id, since BPE ids grow with merge order):
- `corpus` (main tables, `summary_iq2_corpusrank.md`): counts from the `bench/corpus` files **after** the first 2100 tokens of each (the teacher-forced segments are excluded, so held out from them); 29,632 tokens, **6,411 distinct tokens seen**.
- `mix` (`summary_iq2_mixrank.md`, greedy sets only): the corpus counts plus the generated tokens of **the other three task types** (leave-one-type-out), equal weight.

**Limit:** both rankings have seen only about 6.4K to 8K distinct tokens, so for V >= 8192 (V=16384, 32768) the tail of the head is partly token-id order, not measured frequency. A larger frequency corpus (and the real chat traffic) will rank those tails better; the V=4096 and 8192 results are the trustworthy ones. Coverage of the ranking's own data by the top-4096 tokens is 92% to 94%.

Bytes per draft step = output row bytes x V (row 1408 B Q5_K in the IQ2_XXS file, 1680 B Q6_K in IQ4_XS), plus the rest of the MTP block per step (dense tensors + 8 of 256 routed experts, from the file's `blk.40.*` sizes via `maavo-inspect`):

| V | head bytes IQ2_XXS | head bytes IQ4_XS |
|---|---|---|
| 4096 | 5.77 MB | 6.88 MB |
| 8192 | 11.5 MB | 13.8 MB |
| 16384 | 23.1 MB | 27.5 MB |
| 32768 | 46.1 MB | 55.1 MB |
| full 248320 | 349.6 MB | 417.2 MB |
| rest of the MTP block per step | 47.96 MB (33.81 dense + 14.16 experts) | 57.54 MB (40.24 dense + 17.30 experts) |

IQ4_XS: 417.2 + 57.5 = 474.7 MB, as in plan section 4.3. (This assumes the reduced head is a contiguous copy of V rows; that copy costs V x row bytes of extra VRAM.)

E[accepted+1] at k=4 by head size, IQ2_XXS greedy, corpus ranking (the mix ranking, appendix 8.2, is better at V=4096 by up to about 0.25, e.g. chat 2.455 and multilingual 3.031):

| V | chat | code | math | multilingual |
|---|---|---|---|---|
| 4096 | 2.200 | 2.091 | 3.036 | 2.408 |
| 32768 | 2.809 | 3.017 | 3.954 | 3.179 |
| full | 2.952 | 3.262 | 4.196 | 3.298 |

At k=1 the loss is small for V >= 8192 (chat 1.770 full vs 1.724 at 32768 vs 1.566 at 4096). The reduced head also changes the later drafts (it feeds its own wrong tokens back), which is why the k=4 loss is larger than the d1 loss; this is measured, not assumed. The share of positions where the draft-1 token equals the full-head draft-1 is 67 to 78% at V=4096 and 94 to 96% at V=32768 (tables, last column).

## 6. Run commands

```
cmake -S . -B build_m51 -DCMAKE_BUILD_TYPE=Release -DMAAVO_GPU=OFF
cmake --build build_m51 -j4 --target maavo-ref maavo-tokenize
python3 -I scripts/bench/m5_1_prep.py build_m51/maavo-tokenize <iq2 shard1> bench/results/m5.1/tokens
python3 -I scripts/bench/m5_1_rank.py corpus build_m51/maavo-tokenize <iq2 shard1> bench/results/m5.1/rank_corpus.i32
systemd-run --user --unit=maavo-m51-iq2b --collect --working-directory=$PWD \
    scripts/bench/m5_1_all.sh ud-iq2_xxs <iq2 shard1>        # tf, ablation, gen (6 threads)
# mix ranking per type + phase B again from the caches: bench/results/m5.1/rerank_mix.sh
# IQ4_XS (4 prompts): bench/results/m5.1/iq4_run.sh
python3 -I scripts/bench/m5_1_summary.py ud-iq2_xxs "" bench/results/m5.1/inspect_iq2.txt   # tables (suffix _rmix: mix ranking)
# single run:
build_m51/maavo-ref --model <shard1> --threads 6 --tokens <ids> --mtp-study gen --study-n 720 --study-v 4096,8192,16384,32768 \
    --study-rank <rank.i32> --study-cache <prefix> --study-tsv <out.tsv> --report <out.json>
#   other modes: --mtp-study tf --study-skip 32 | --study-ablate N | --study-selfcheck
```
Cost at 6 threads: trunk about 0.73 s/token (IQ2_XXS greedy, 520 to 545 s per 720 tokens), phase B 0.11 to 0.17 s per position (about 4.6 to 6 MTP steps per position for 5 heads, instead of 20 thanks to chain sharing). IQ4_XS phase B about 0.4 to 0.5 s per position. Teacher-forced trunk about 15 tokens/s with logits for every token.

## 7. Uncertain or not done

- Section 4 (file dependence) is unexplained; no llama.cpp MTP reference run exists.
- IQ4_XS: only 4 prompts (716 positions each) and one teacher-forced file; no mix-rank rerun. The 2000-position target per type was met for IQ2_XXS only.
- Only thinking-mode chat template output (the first 720 tokens, mostly reasoning). Non-thinking replies, long contexts (> 1000 tokens), temperature sampling and the sampling rules (top-k 20, penalties) were not studied: this is **greedy acceptance**. With sampling, acceptance under exact rejection sampling will be lower.
- Prompts: 3 per type, short; type-level numbers are dominated by those prompts (per-prompt reports are in `bench/results/m5.1/<model>/gen_*.json`).
- The end-of-generation id set was taken from spec 3.9/open item 6 (unconfirmed); it was never reached.
- Acceptance here is for the F32 reference on quantized weights, not for the GPU engine's int8-activation numerics; the engine's own acceptance may differ slightly (near-tie argmaxes flip).
- The "draft bytes per emitted token" tables use k x step bytes; real rounds also have a catch-up batch and the target's verify pass, which I did not model.
- Briefly (about one minute) two processes ran (6-thread run plus a 2-thread selfcheck), 8 threads in total.
- `scripts/bench/m5_1_*`, `bench/mtp_study/`, `build_m51/` are untracked new files; nothing is committed.

## 8. Appendix: generated tables

### 8.1 IQ2_XXS, corpus-held-out ranking (main)

MTP block per draft step excluding the output head: dense 33,807,360 B + 8 routed experts 14,155,776 B = 47,963,136 B

##### chat (gen): 2148 drafted positions (gen_chat_1, gen_chat_2, gen_chat_3)

| head V | head bytes/step | E[acc+1] k=1 | E[acc+1] k=2 | E[acc+1] k=3 | E[acc+1] k=4 | P(L>=1) | P(L>=2) | P(L>=3) | P(L>=4) | draft_1 = full |
|---|---|---|---|---|---|---|---|---|---|---|
| 4096 | 5.8 MB | 1.566 ±0.011 | 1.884 ±0.019 | 2.081 ±0.025 | 2.200 ±0.030 | 56.6% | 31.8% | 19.7% | 11.9% | 70.4% |
| 8192 | 11.5 MB | 1.623 ±0.010 | 2.007 ±0.019 | 2.258 ±0.026 | 2.429 ±0.032 | 62.3% | 38.4% | 25.2% | 17.1% | 77.9% |
| 16384 | 23.1 MB | 1.682 ±0.010 | 2.130 ±0.019 | 2.436 ±0.026 | 2.651 ±0.033 | 68.2% | 44.8% | 30.6% | 21.5% | 87.7% |
| 32768 | 46.1 MB | 1.724 ±0.010 | 2.222 ±0.018 | 2.565 ±0.026 | 2.809 ±0.033 | 72.4% | 49.8% | 34.3% | 24.4% | 93.7% |
| full 248320 | 349.6 MB | 1.770 ±0.009 | 2.318 ±0.018 | 2.689 ±0.026 | 2.952 ±0.033 | 77.0% | 54.7% | 37.2% | 26.3% | 100.0% |

Acceptance distribution of the full head, P(accepted = a) for a = 0..k (counts L=0..K: 493, 480, 376, 235, 564):

| k | a=0 | a=1 | a=2 | a=3 | a=4 | mean accepted | E[acc+1] |
|---|---|---|---|---|---|---|---|
| 1 | 23.0% | 77.0% |  |  |  | 0.770 | 1.770 |
| 2 | 23.0% | 22.3% | 54.7% |  |  | 1.318 | 2.318 |
| 3 | 23.0% | 22.3% | 17.5% | 37.2% |  | 1.689 | 2.689 |
| 4 | 23.0% | 22.3% | 17.5% | 10.9% | 26.3% | 1.952 | 2.952 |

Draft-side bytes read per emitted token = k x (head V bytes + 48.0 MB MTP block) / E[acc+1] (MB; trunk verify bytes not included):

| head V | bytes/draft step | k=1 | k=2 | k=3 | k=4 |
|---|---|---|---|---|---|
| 4096 | 53.7 MB | 34.3 | 57.1 | 77.5 | 97.7 |
| 8192 | 59.5 MB | 36.7 | 59.3 | 79.0 | 98.0 |
| 16384 | 71.0 MB | 42.2 | 66.7 | 87.5 | 107.2 |
| 32768 | 94.1 MB | 54.6 | 84.7 | 110.1 | 134.0 |
| full | 397.6 MB | 224.6 | 343.1 | 443.5 | 538.7 |

#### code (gen): 2148 drafted positions (gen_code_1, gen_code_2, gen_code_3)

| head V | head bytes/step | E[acc+1] k=1 | E[acc+1] k=2 | E[acc+1] k=3 | E[acc+1] k=4 | P(L>=1) | P(L>=2) | P(L>=3) | P(L>=4) | draft_1 = full |
|---|---|---|---|---|---|---|---|---|---|---|
| 4096 | 5.8 MB | 1.547 ±0.011 | 1.841 ±0.018 | 2.000 ±0.024 | 2.091 ±0.028 | 54.7% | 29.4% | 15.9% | 9.1% | 67.3% |
| 8192 | 11.5 MB | 1.619 ±0.010 | 1.987 ±0.019 | 2.202 ±0.025 | 2.337 ±0.030 | 61.9% | 36.8% | 21.5% | 13.5% | 76.1% |
| 16384 | 23.1 MB | 1.711 ±0.010 | 2.207 ±0.019 | 2.539 ±0.026 | 2.768 ±0.033 | 71.1% | 49.6% | 33.1% | 22.9% | 87.8% |
| 32768 | 46.1 MB | 1.764 ±0.009 | 2.324 ±0.018 | 2.723 ±0.026 | 3.017 ±0.034 | 76.4% | 56.0% | 39.9% | 29.4% | 94.5% |
| full 248320 | 349.6 MB | 1.808 ±0.009 | 2.433 ±0.017 | 2.902 ±0.026 | 3.262 ±0.034 | 80.8% | 62.5% | 46.9% | 36.0% | 100.0% |

Acceptance distribution of the full head, P(accepted = a) for a = 0..k (counts L=0..K: 413, 392, 336, 233, 774):

| k | a=0 | a=1 | a=2 | a=3 | a=4 | mean accepted | E[acc+1] |
|---|---|---|---|---|---|---|---|
| 1 | 19.2% | 80.8% |  |  |  | 0.808 | 1.808 |
| 2 | 19.2% | 18.2% | 62.5% |  |  | 1.433 | 2.433 |
| 3 | 19.2% | 18.2% | 15.6% | 46.9% |  | 1.902 | 2.902 |
| 4 | 19.2% | 18.2% | 15.6% | 10.8% | 36.0% | 2.262 | 3.262 |

Draft-side bytes read per emitted token = k x (head V bytes + 48.0 MB MTP block) / E[acc+1] (MB; trunk verify bytes not included):

| head V | bytes/draft step | k=1 | k=2 | k=3 | k=4 |
|---|---|---|---|---|---|
| 4096 | 53.7 MB | 34.7 | 58.4 | 80.6 | 102.8 |
| 8192 | 59.5 MB | 36.7 | 59.9 | 81.1 | 101.8 |
| 16384 | 71.0 MB | 41.5 | 64.4 | 83.9 | 102.7 |
| 32768 | 94.1 MB | 53.4 | 81.0 | 103.7 | 124.8 |
| full | 397.6 MB | 219.9 | 326.8 | 411.1 | 487.5 |

#### math (gen): 2148 drafted positions (gen_math_1, gen_math_2, gen_math_3)

| head V | head bytes/step | E[acc+1] k=1 | E[acc+1] k=2 | E[acc+1] k=3 | E[acc+1] k=4 | P(L>=1) | P(L>=2) | P(L>=3) | P(L>=4) | draft_1 = full |
|---|---|---|---|---|---|---|---|---|---|---|
| 4096 | 5.8 MB | 1.736 ±0.010 | 2.285 ±0.018 | 2.707 ±0.027 | 3.036 ±0.035 | 73.6% | 54.8% | 42.2% | 32.9% | 78.0% |
| 8192 | 11.5 MB | 1.791 ±0.009 | 2.416 ±0.018 | 2.910 ±0.026 | 3.303 ±0.035 | 79.1% | 62.4% | 49.4% | 39.2% | 84.5% |
| 16384 | 23.1 MB | 1.848 ±0.008 | 2.553 ±0.016 | 3.135 ±0.025 | 3.613 ±0.033 | 84.8% | 70.5% | 58.1% | 47.8% | 90.6% |
| 32768 | 46.1 MB | 1.899 ±0.007 | 2.686 ±0.014 | 3.369 ±0.022 | 3.954 ±0.031 | 89.9% | 78.7% | 68.3% | 58.5% | 96.0% |
| full 248320 | 349.6 MB | 1.934 ±0.005 | 2.779 ±0.012 | 3.534 ±0.020 | 4.196 ±0.028 | 93.4% | 84.5% | 75.5% | 66.2% | 100.0% |

Acceptance distribution of the full head, P(accepted = a) for a = 0..k (counts L=0..K: 142, 191, 194, 199, 1422):

| k | a=0 | a=1 | a=2 | a=3 | a=4 | mean accepted | E[acc+1] |
|---|---|---|---|---|---|---|---|
| 1 | 6.6% | 93.4% |  |  |  | 0.934 | 1.934 |
| 2 | 6.6% | 8.9% | 84.5% |  |  | 1.779 | 2.779 |
| 3 | 6.6% | 8.9% | 9.0% | 75.5% |  | 2.534 | 3.534 |
| 4 | 6.6% | 8.9% | 9.0% | 9.3% | 66.2% | 3.196 | 4.196 |

Draft-side bytes read per emitted token = k x (head V bytes + 48.0 MB MTP block) / E[acc+1] (MB; trunk verify bytes not included):

| head V | bytes/draft step | k=1 | k=2 | k=3 | k=4 |
|---|---|---|---|---|---|
| 4096 | 53.7 MB | 30.9 | 47.0 | 59.5 | 70.8 |
| 8192 | 59.5 MB | 33.2 | 49.3 | 61.3 | 72.1 |
| 16384 | 71.0 MB | 38.4 | 55.6 | 68.0 | 78.6 |
| 32768 | 94.1 MB | 49.6 | 70.1 | 83.8 | 95.2 |
| full | 397.6 MB | 205.6 | 286.2 | 337.6 | 379.1 |

#### multilingual de/zh/sv chat (gen): 2148 drafted positions (gen_ml_de, gen_ml_sv, gen_ml_zh)

| head V | head bytes/step | E[acc+1] k=1 | E[acc+1] k=2 | E[acc+1] k=3 | E[acc+1] k=4 | P(L>=1) | P(L>=2) | P(L>=3) | P(L>=4) | draft_1 = full |
|---|---|---|---|---|---|---|---|---|---|---|
| 4096 | 5.8 MB | 1.631 ±0.010 | 2.020 ±0.019 | 2.263 ±0.026 | 2.408 ±0.031 | 63.1% | 38.9% | 24.3% | 14.5% | 73.0% |
| 8192 | 11.5 MB | 1.703 ±0.010 | 2.193 ±0.019 | 2.538 ±0.027 | 2.778 ±0.034 | 70.3% | 49.1% | 34.5% | 24.0% | 82.2% |
| 16384 | 23.1 MB | 1.765 ±0.009 | 2.333 ±0.018 | 2.755 ±0.026 | 3.072 ±0.034 | 76.5% | 56.8% | 42.2% | 31.7% | 91.3% |
| 32768 | 46.1 MB | 1.790 ±0.009 | 2.389 ±0.017 | 2.841 ±0.026 | 3.179 ±0.034 | 79.0% | 59.9% | 45.2% | 33.8% | 94.5% |
| full 248320 | 349.6 MB | 1.824 ±0.008 | 2.460 ±0.017 | 2.939 ±0.025 | 3.298 ±0.033 | 82.4% | 63.6% | 47.9% | 35.9% | 100.0% |

Acceptance distribution of the full head, P(accepted = a) for a = 0..k (counts L=0..K: 379, 402, 338, 258, 771):

| k | a=0 | a=1 | a=2 | a=3 | a=4 | mean accepted | E[acc+1] |
|---|---|---|---|---|---|---|---|
| 1 | 17.6% | 82.4% |  |  |  | 0.824 | 1.824 |
| 2 | 17.6% | 18.7% | 63.6% |  |  | 1.460 | 2.460 |
| 3 | 17.6% | 18.7% | 15.7% | 47.9% |  | 1.939 | 2.939 |
| 4 | 17.6% | 18.7% | 15.7% | 12.0% | 35.9% | 2.298 | 3.298 |

Draft-side bytes read per emitted token = k x (head V bytes + 48.0 MB MTP block) / E[acc+1] (MB; trunk verify bytes not included):

| head V | bytes/draft step | k=1 | k=2 | k=3 | k=4 |
|---|---|---|---|---|---|
| 4096 | 53.7 MB | 32.9 | 53.2 | 71.2 | 89.3 |
| 8192 | 59.5 MB | 34.9 | 54.3 | 70.3 | 85.7 |
| 16384 | 71.0 MB | 40.2 | 60.9 | 77.3 | 92.5 |
| 32768 | 94.1 MB | 52.6 | 78.8 | 99.4 | 118.4 |
| full | 397.6 MB | 218.0 | 323.3 | 405.8 | 482.2 |

#### corpus code_cpp (tf): 2064 drafted positions (tf_code_cpp)

| head V | head bytes/step | E[acc+1] k=1 | E[acc+1] k=2 | E[acc+1] k=3 | E[acc+1] k=4 | P(L>=1) | P(L>=2) | P(L>=3) | P(L>=4) | draft_1 = full |
|---|---|---|---|---|---|---|---|---|---|---|
| 4096 | 5.8 MB | 1.861 ±0.008 | 2.563 ±0.016 | 3.131 ±0.025 | 3.601 ±0.034 | 86.1% | 70.2% | 56.8% | 47.0% | 90.4% |
| 8192 | 11.5 MB | 1.883 ±0.007 | 2.617 ±0.015 | 3.219 ±0.024 | 3.717 ±0.033 | 88.3% | 73.4% | 60.1% | 49.9% | 92.8% |
| 16384 | 23.1 MB | 1.914 ±0.006 | 2.690 ±0.014 | 3.343 ±0.022 | 3.893 ±0.031 | 91.4% | 77.6% | 65.3% | 55.1% | 96.4% |
| 32768 | 46.1 MB | 1.938 ±0.005 | 2.751 ±0.012 | 3.448 ±0.021 | 4.046 ±0.029 | 93.8% | 81.3% | 69.7% | 59.8% | 99.2% |
| full 248320 | 349.6 MB | 1.946 ±0.005 | 2.772 ±0.012 | 3.486 ±0.020 | 4.104 ±0.029 | 94.6% | 82.6% | 71.4% | 61.8% | 100.0% |

Acceptance distribution of the full head, P(accepted = a) for a = 0..k (counts L=0..K: 111, 249, 230, 198, 1276):

| k | a=0 | a=1 | a=2 | a=3 | a=4 | mean accepted | E[acc+1] |
|---|---|---|---|---|---|---|---|
| 1 | 5.4% | 94.6% |  |  |  | 0.946 | 1.946 |
| 2 | 5.4% | 12.1% | 82.6% |  |  | 1.772 | 2.772 |
| 3 | 5.4% | 12.1% | 11.1% | 71.4% |  | 2.486 | 3.486 |
| 4 | 5.4% | 12.1% | 11.1% | 9.6% | 61.8% | 3.104 | 4.104 |

Draft-side bytes read per emitted token = k x (head V bytes + 48.0 MB MTP block) / E[acc+1] (MB; trunk verify bytes not included):

| head V | bytes/draft step | k=1 | k=2 | k=3 | k=4 |
|---|---|---|---|---|---|
| 4096 | 53.7 MB | 28.9 | 41.9 | 51.5 | 59.7 |
| 8192 | 59.5 MB | 31.6 | 45.5 | 55.5 | 64.0 |
| 16384 | 71.0 MB | 37.1 | 52.8 | 63.8 | 73.0 |
| 32768 | 94.1 MB | 48.6 | 68.4 | 81.9 | 93.0 |
| full | 397.6 MB | 204.3 | 286.9 | 342.2 | 387.5 |

Chains cut because the corpus left the trunk's greedy path (lower bound): full head 216 of 2064 positions.

#### corpus code_py (tf): 2064 drafted positions (tf_code_py)

| head V | head bytes/step | E[acc+1] k=1 | E[acc+1] k=2 | E[acc+1] k=3 | E[acc+1] k=4 | P(L>=1) | P(L>=2) | P(L>=3) | P(L>=4) | draft_1 = full |
|---|---|---|---|---|---|---|---|---|---|---|
| 4096 | 5.8 MB | 1.698 ±0.010 | 2.135 ±0.019 | 2.421 ±0.026 | 2.607 ±0.032 | 69.8% | 43.7% | 28.6% | 18.7% | 82.2% |
| 8192 | 11.5 MB | 1.741 ±0.010 | 2.224 ±0.018 | 2.549 ±0.026 | 2.762 ±0.033 | 74.1% | 48.3% | 32.5% | 21.3% | 88.6% |
| 16384 | 23.1 MB | 1.788 ±0.009 | 2.319 ±0.018 | 2.693 ±0.026 | 2.951 ±0.033 | 78.8% | 53.1% | 37.4% | 25.8% | 94.8% |
| 32768 | 46.1 MB | 1.809 ±0.009 | 2.373 ±0.017 | 2.775 ±0.026 | 3.057 ±0.033 | 80.9% | 56.4% | 40.2% | 28.2% | 97.6% |
| full 248320 | 349.6 MB | 1.826 ±0.008 | 2.417 ±0.017 | 2.854 ±0.026 | 3.175 ±0.033 | 82.6% | 59.1% | 43.7% | 32.1% | 100.0% |

Acceptance distribution of the full head, P(accepted = a) for a = 0..k (counts L=0..K: 359, 485, 318, 239, 663):

| k | a=0 | a=1 | a=2 | a=3 | a=4 | mean accepted | E[acc+1] |
|---|---|---|---|---|---|---|---|
| 1 | 17.4% | 82.6% |  |  |  | 0.826 | 1.826 |
| 2 | 17.4% | 23.5% | 59.1% |  |  | 1.417 | 2.417 |
| 3 | 17.4% | 23.5% | 15.4% | 43.7% |  | 1.854 | 2.854 |
| 4 | 17.4% | 23.5% | 15.4% | 11.6% | 32.1% | 2.175 | 3.175 |

Draft-side bytes read per emitted token = k x (head V bytes + 48.0 MB MTP block) / E[acc+1] (MB; trunk verify bytes not included):

| head V | bytes/draft step | k=1 | k=2 | k=3 | k=4 |
|---|---|---|---|---|---|
| 4096 | 53.7 MB | 31.6 | 50.3 | 66.6 | 82.4 |
| 8192 | 59.5 MB | 34.2 | 53.5 | 70.0 | 86.2 |
| 16384 | 71.0 MB | 39.7 | 61.3 | 79.1 | 96.3 |
| 32768 | 94.1 MB | 52.0 | 79.3 | 101.7 | 123.1 |
| full | 397.6 MB | 217.7 | 329.0 | 417.9 | 500.8 |

Chains cut because the corpus left the trunk's greedy path (lower bound): full head 505 of 2064 positions.

#### corpus prose_en (tf): 2064 drafted positions (tf_prose_en)

| head V | head bytes/step | E[acc+1] k=1 | E[acc+1] k=2 | E[acc+1] k=3 | E[acc+1] k=4 | P(L>=1) | P(L>=2) | P(L>=3) | P(L>=4) | draft_1 = full |
|---|---|---|---|---|---|---|---|---|---|---|
| 4096 | 5.8 MB | 1.817 ±0.009 | 2.319 ±0.017 | 2.572 ±0.023 | 2.685 ±0.027 | 81.7% | 50.2% | 25.3% | 11.2% | 90.5% |
| 8192 | 11.5 MB | 1.838 ±0.008 | 2.364 ±0.016 | 2.628 ±0.023 | 2.745 ±0.027 | 83.8% | 52.6% | 26.4% | 11.7% | 93.2% |
| 16384 | 23.1 MB | 1.861 ±0.008 | 2.413 ±0.016 | 2.696 ±0.023 | 2.819 ±0.027 | 86.1% | 55.2% | 28.2% | 12.4% | 96.0% |
| 32768 | 46.1 MB | 1.881 ±0.007 | 2.449 ±0.015 | 2.740 ±0.022 | 2.866 ±0.026 | 88.1% | 56.8% | 29.1% | 12.6% | 98.0% |
| full 248320 | 349.6 MB | 1.900 ±0.007 | 2.486 ±0.015 | 2.786 ±0.022 | 2.915 ±0.026 | 90.0% | 58.6% | 30.0% | 12.9% | 100.0% |

Acceptance distribution of the full head, P(accepted = a) for a = 0..k (counts L=0..K: 207, 647, 591, 353, 266):

| k | a=0 | a=1 | a=2 | a=3 | a=4 | mean accepted | E[acc+1] |
|---|---|---|---|---|---|---|---|
| 1 | 10.0% | 90.0% |  |  |  | 0.900 | 1.900 |
| 2 | 10.0% | 31.3% | 58.6% |  |  | 1.486 | 2.486 |
| 3 | 10.0% | 31.3% | 28.6% | 30.0% |  | 1.786 | 2.786 |
| 4 | 10.0% | 31.3% | 28.6% | 17.1% | 12.9% | 1.915 | 2.915 |

Draft-side bytes read per emitted token = k x (head V bytes + 48.0 MB MTP block) / E[acc+1] (MB; trunk verify bytes not included):

| head V | bytes/draft step | k=1 | k=2 | k=3 | k=4 |
|---|---|---|---|---|---|
| 4096 | 53.7 MB | 29.6 | 46.3 | 62.7 | 80.1 |
| 8192 | 59.5 MB | 32.4 | 50.3 | 67.9 | 86.7 |
| 16384 | 71.0 MB | 38.2 | 58.9 | 79.0 | 100.8 |
| 32768 | 94.1 MB | 50.0 | 76.8 | 103.0 | 131.3 |
| full | 397.6 MB | 209.3 | 319.9 | 428.2 | 545.6 |

Chains cut because the corpus left the trunk's greedy path (lower bound): full head 69 of 2064 positions.

#### corpus text_de (tf): 2064 drafted positions (tf_text_de)

| head V | head bytes/step | E[acc+1] k=1 | E[acc+1] k=2 | E[acc+1] k=3 | E[acc+1] k=4 | P(L>=1) | P(L>=2) | P(L>=3) | P(L>=4) | draft_1 = full |
|---|---|---|---|---|---|---|---|---|---|---|
| 4096 | 5.8 MB | 1.366 ±0.011 | 1.463 ±0.015 | 1.485 ±0.016 | 1.489 ±0.016 | 36.6% | 9.6% | 2.2% | 0.4% | 88.2% |
| 8192 | 11.5 MB | 1.377 ±0.011 | 1.483 ±0.015 | 1.512 ±0.017 | 1.520 ±0.017 | 37.7% | 10.6% | 2.9% | 0.8% | 92.4% |
| 16384 | 23.1 MB | 1.383 ±0.011 | 1.491 ±0.015 | 1.523 ±0.017 | 1.532 ±0.018 | 38.3% | 10.8% | 3.1% | 0.9% | 95.5% |
| 32768 | 46.1 MB | 1.386 ±0.011 | 1.494 ±0.015 | 1.526 ±0.017 | 1.535 ±0.018 | 38.6% | 10.8% | 3.1% | 0.9% | 97.3% |
| full 248320 | 349.6 MB | 1.400 ±0.011 | 1.521 ±0.015 | 1.557 ±0.018 | 1.566 ±0.018 | 40.0% | 12.1% | 3.6% | 1.0% | 100.0% |

Acceptance distribution of the full head, P(accepted = a) for a = 0..k (counts L=0..K: 1239, 575, 176, 54, 20):

| k | a=0 | a=1 | a=2 | a=3 | a=4 | mean accepted | E[acc+1] |
|---|---|---|---|---|---|---|---|
| 1 | 60.0% | 40.0% |  |  |  | 0.400 | 1.400 |
| 2 | 60.0% | 27.9% | 12.1% |  |  | 0.521 | 1.521 |
| 3 | 60.0% | 27.9% | 8.5% | 3.6% |  | 0.557 | 1.557 |
| 4 | 60.0% | 27.9% | 8.5% | 2.6% | 1.0% | 0.566 | 1.566 |

Draft-side bytes read per emitted token = k x (head V bytes + 48.0 MB MTP block) / E[acc+1] (MB; trunk verify bytes not included):

| head V | bytes/draft step | k=1 | k=2 | k=3 | k=4 |
|---|---|---|---|---|---|
| 4096 | 53.7 MB | 39.3 | 73.5 | 108.5 | 144.3 |
| 8192 | 59.5 MB | 43.2 | 80.3 | 118.1 | 156.6 |
| 16384 | 71.0 MB | 51.4 | 95.3 | 139.9 | 185.5 |
| 32768 | 94.1 MB | 67.9 | 126.0 | 185.0 | 245.2 |
| full | 397.6 MB | 284.1 | 522.9 | 766.2 | 1015.3 |

Chains cut because the corpus left the trunk's greedy path (lower bound): full head 224 of 2064 positions.

#### corpus text_sv (tf): 2064 drafted positions (tf_text_sv)

| head V | head bytes/step | E[acc+1] k=1 | E[acc+1] k=2 | E[acc+1] k=3 | E[acc+1] k=4 | P(L>=1) | P(L>=2) | P(L>=3) | P(L>=4) | draft_1 = full |
|---|---|---|---|---|---|---|---|---|---|---|
| 4096 | 5.8 MB | 1.356 ±0.011 | 1.429 ±0.014 | 1.442 ±0.015 | 1.445 ±0.015 | 35.6% | 7.3% | 1.3% | 0.3% | 90.5% |
| 8192 | 11.5 MB | 1.372 ±0.011 | 1.452 ±0.014 | 1.467 ±0.015 | 1.471 ±0.016 | 37.2% | 8.0% | 1.5% | 0.4% | 94.5% |
| 16384 | 23.1 MB | 1.380 ±0.011 | 1.466 ±0.014 | 1.484 ±0.015 | 1.489 ±0.016 | 38.0% | 8.6% | 1.8% | 0.5% | 96.6% |
| 32768 | 46.1 MB | 1.384 ±0.011 | 1.472 ±0.014 | 1.491 ±0.016 | 1.497 ±0.016 | 38.4% | 8.8% | 1.9% | 0.5% | 98.1% |
| full 248320 | 349.6 MB | 1.397 ±0.011 | 1.494 ±0.015 | 1.516 ±0.016 | 1.523 ±0.017 | 39.7% | 9.7% | 2.3% | 0.6% | 100.0% |

Acceptance distribution of the full head, P(accepted = a) for a = 0..k (counts L=0..K: 1245, 619, 153, 34, 13):

| k | a=0 | a=1 | a=2 | a=3 | a=4 | mean accepted | E[acc+1] |
|---|---|---|---|---|---|---|---|
| 1 | 60.3% | 39.7% |  |  |  | 0.397 | 1.397 |
| 2 | 60.3% | 30.0% | 9.7% |  |  | 0.494 | 1.494 |
| 3 | 60.3% | 30.0% | 7.4% | 2.3% |  | 0.516 | 1.516 |
| 4 | 60.3% | 30.0% | 7.4% | 1.6% | 0.6% | 0.523 | 1.523 |

Draft-side bytes read per emitted token = k x (head V bytes + 48.0 MB MTP block) / E[acc+1] (MB; trunk verify bytes not included):

| head V | bytes/draft step | k=1 | k=2 | k=3 | k=4 |
|---|---|---|---|---|---|
| 4096 | 53.7 MB | 39.6 | 75.2 | 111.8 | 148.7 |
| 8192 | 59.5 MB | 43.4 | 82.0 | 121.7 | 161.7 |
| 16384 | 71.0 MB | 51.5 | 96.9 | 143.6 | 190.8 |
| 32768 | 94.1 MB | 68.0 | 127.8 | 189.3 | 251.5 |
| full | 397.6 MB | 284.6 | 532.4 | 786.6 | 1044.4 |

Chains cut because the corpus left the trunk's greedy path (lower bound): full head 384 of 2064 positions.

#### corpus text_zh (tf): 2064 drafted positions (tf_text_zh)

| head V | head bytes/step | E[acc+1] k=1 | E[acc+1] k=2 | E[acc+1] k=3 | E[acc+1] k=4 | P(L>=1) | P(L>=2) | P(L>=3) | P(L>=4) | draft_1 = full |
|---|---|---|---|---|---|---|---|---|---|---|
| 4096 | 5.8 MB | 1.484 ±0.011 | 1.613 ±0.015 | 1.632 ±0.017 | 1.638 ±0.017 | 48.4% | 12.9% | 1.9% | 0.5% | 69.2% |
| 8192 | 11.5 MB | 1.531 ±0.011 | 1.680 ±0.016 | 1.705 ±0.017 | 1.713 ±0.018 | 53.1% | 15.0% | 2.5% | 0.8% | 79.4% |
| 16384 | 23.1 MB | 1.530 ±0.011 | 1.680 ±0.016 | 1.705 ±0.017 | 1.713 ±0.018 | 53.0% | 15.0% | 2.5% | 0.8% | 79.6% |
| 32768 | 46.1 MB | 1.531 ±0.011 | 1.680 ±0.016 | 1.705 ±0.017 | 1.713 ±0.018 | 53.1% | 14.9% | 2.5% | 0.8% | 79.7% |
| full 248320 | 349.6 MB | 1.612 ±0.011 | 1.804 ±0.016 | 1.840 ±0.018 | 1.851 ±0.019 | 61.2% | 19.1% | 3.6% | 1.1% | 100.0% |

Acceptance distribution of the full head, P(accepted = a) for a = 0..k (counts L=0..K: 800, 869, 320, 53, 22):

| k | a=0 | a=1 | a=2 | a=3 | a=4 | mean accepted | E[acc+1] |
|---|---|---|---|---|---|---|---|
| 1 | 38.8% | 61.2% |  |  |  | 0.612 | 1.612 |
| 2 | 38.8% | 42.1% | 19.1% |  |  | 0.804 | 1.804 |
| 3 | 38.8% | 42.1% | 15.5% | 3.6% |  | 0.840 | 1.840 |
| 4 | 38.8% | 42.1% | 15.5% | 2.6% | 1.1% | 0.851 | 1.851 |

Draft-side bytes read per emitted token = k x (head V bytes + 48.0 MB MTP block) / E[acc+1] (MB; trunk verify bytes not included):

| head V | bytes/draft step | k=1 | k=2 | k=3 | k=4 |
|---|---|---|---|---|---|
| 4096 | 53.7 MB | 36.2 | 66.6 | 98.8 | 131.2 |
| 8192 | 59.5 MB | 38.9 | 70.8 | 104.7 | 138.9 |
| 16384 | 71.0 MB | 46.4 | 84.6 | 125.0 | 165.9 |
| 32768 | 94.1 MB | 61.5 | 112.0 | 165.6 | 219.8 |
| full | 397.6 MB | 246.6 | 440.8 | 648.2 | 859.3 |

Chains cut because the corpus left the trunk's greedy path (lower bound): full head 95 of 2064 positions.



### 8.2 IQ2_XXS, mix ranking, greedy sets (leave-one-type-out)

MTP block per draft step excluding the output head: dense 33,807,360 B + 8 routed experts 14,155,776 B = 47,963,136 B

##### chat (gen): 2148 drafted positions (gen_chat_1, gen_chat_2, gen_chat_3)

| head V | head bytes/step | E[acc+1] k=1 | E[acc+1] k=2 | E[acc+1] k=3 | E[acc+1] k=4 | P(L>=1) | P(L>=2) | P(L>=3) | P(L>=4) | draft_1 = full |
|---|---|---|---|---|---|---|---|---|---|---|
| 4096 | 5.8 MB | 1.611 ±0.011 | 1.999 ±0.019 | 2.264 ±0.026 | 2.455 ±0.033 | 61.1% | 38.8% | 26.5% | 19.1% | 75.5% |
| 8192 | 11.5 MB | 1.635 ±0.010 | 2.047 ±0.019 | 2.332 ±0.027 | 2.535 ±0.033 | 63.5% | 41.2% | 28.4% | 20.3% | 79.7% |
| 16384 | 23.1 MB | 1.689 ±0.010 | 2.149 ±0.019 | 2.463 ±0.026 | 2.686 ±0.033 | 68.9% | 45.9% | 31.5% | 22.3% | 88.5% |
| 32768 | 46.1 MB | 1.725 ±0.010 | 2.226 ±0.018 | 2.573 ±0.026 | 2.820 ±0.033 | 72.5% | 50.1% | 34.6% | 24.8% | 93.9% |
| full 248320 | 349.6 MB | 1.770 ±0.009 | 2.318 ±0.018 | 2.689 ±0.026 | 2.952 ±0.033 | 77.0% | 54.7% | 37.2% | 26.3% | 100.0% |

Acceptance distribution of the full head, P(accepted = a) for a = 0..k (counts L=0..K: 493, 480, 376, 235, 564):

| k | a=0 | a=1 | a=2 | a=3 | a=4 | mean accepted | E[acc+1] |
|---|---|---|---|---|---|---|---|
| 1 | 23.0% | 77.0% |  |  |  | 0.770 | 1.770 |
| 2 | 23.0% | 22.3% | 54.7% |  |  | 1.318 | 2.318 |
| 3 | 23.0% | 22.3% | 17.5% | 37.2% |  | 1.689 | 2.689 |
| 4 | 23.0% | 22.3% | 17.5% | 10.9% | 26.3% | 1.952 | 2.952 |

Draft-side bytes read per emitted token = k x (head V bytes + 48.0 MB MTP block) / E[acc+1] (MB; trunk verify bytes not included):

| head V | bytes/draft step | k=1 | k=2 | k=3 | k=4 |
|---|---|---|---|---|---|
| 4096 | 53.7 MB | 33.4 | 53.8 | 71.2 | 87.5 |
| 8192 | 59.5 MB | 36.4 | 58.1 | 76.5 | 93.9 |
| 16384 | 71.0 MB | 42.1 | 66.1 | 86.5 | 105.8 |
| 32768 | 94.1 MB | 54.6 | 84.5 | 109.7 | 133.5 |
| full | 397.6 MB | 224.6 | 343.1 | 443.5 | 538.7 |

#### code (gen): 2148 drafted positions (gen_code_1, gen_code_2, gen_code_3)

| head V | head bytes/step | E[acc+1] k=1 | E[acc+1] k=2 | E[acc+1] k=3 | E[acc+1] k=4 | P(L>=1) | P(L>=2) | P(L>=3) | P(L>=4) | draft_1 = full |
|---|---|---|---|---|---|---|---|---|---|---|
| 4096 | 5.8 MB | 1.572 ±0.011 | 1.899 ±0.019 | 2.090 ±0.025 | 2.208 ±0.030 | 57.2% | 32.7% | 19.1% | 11.8% | 71.3% |
| 8192 | 11.5 MB | 1.629 ±0.010 | 2.019 ±0.019 | 2.257 ±0.026 | 2.406 ±0.031 | 62.9% | 39.0% | 23.8% | 14.9% | 77.4% |
| 16384 | 23.1 MB | 1.713 ±0.010 | 2.211 ±0.019 | 2.545 ±0.026 | 2.774 ±0.033 | 71.3% | 49.8% | 33.4% | 23.0% | 87.9% |
| 32768 | 46.1 MB | 1.766 ±0.009 | 2.331 ±0.018 | 2.734 ±0.026 | 3.030 ±0.034 | 76.6% | 56.4% | 40.3% | 29.6% | 94.7% |
| full 248320 | 349.6 MB | 1.808 ±0.009 | 2.433 ±0.017 | 2.902 ±0.026 | 3.262 ±0.034 | 80.8% | 62.5% | 46.9% | 36.0% | 100.0% |

Acceptance distribution of the full head, P(accepted = a) for a = 0..k (counts L=0..K: 413, 392, 336, 233, 774):

| k | a=0 | a=1 | a=2 | a=3 | a=4 | mean accepted | E[acc+1] |
|---|---|---|---|---|---|---|---|
| 1 | 19.2% | 80.8% |  |  |  | 0.808 | 1.808 |
| 2 | 19.2% | 18.2% | 62.5% |  |  | 1.433 | 2.433 |
| 3 | 19.2% | 18.2% | 15.6% | 46.9% |  | 1.902 | 2.902 |
| 4 | 19.2% | 18.2% | 15.6% | 10.8% | 36.0% | 2.262 | 3.262 |

Draft-side bytes read per emitted token = k x (head V bytes + 48.0 MB MTP block) / E[acc+1] (MB; trunk verify bytes not included):

| head V | bytes/draft step | k=1 | k=2 | k=3 | k=4 |
|---|---|---|---|---|---|
| 4096 | 53.7 MB | 34.2 | 56.6 | 77.1 | 97.3 |
| 8192 | 59.5 MB | 36.5 | 58.9 | 79.1 | 98.9 |
| 16384 | 71.0 MB | 41.5 | 64.3 | 83.7 | 102.4 |
| 32768 | 94.1 MB | 53.3 | 80.8 | 103.3 | 124.2 |
| full | 397.6 MB | 219.9 | 326.8 | 411.1 | 487.5 |

#### math (gen): 2148 drafted positions (gen_math_1, gen_math_2, gen_math_3)

| head V | head bytes/step | E[acc+1] k=1 | E[acc+1] k=2 | E[acc+1] k=3 | E[acc+1] k=4 | P(L>=1) | P(L>=2) | P(L>=3) | P(L>=4) | draft_1 = full |
|---|---|---|---|---|---|---|---|---|---|---|
| 4096 | 5.8 MB | 1.754 ±0.009 | 2.337 ±0.018 | 2.797 ±0.027 | 3.162 ±0.035 | 75.4% | 58.3% | 46.0% | 36.5% | 80.4% |
| 8192 | 11.5 MB | 1.805 ±0.009 | 2.449 ±0.017 | 2.967 ±0.026 | 3.382 ±0.035 | 80.5% | 64.4% | 51.8% | 41.5% | 85.9% |
| 16384 | 23.1 MB | 1.850 ±0.008 | 2.559 ±0.016 | 3.145 ±0.025 | 3.626 ±0.033 | 85.0% | 70.9% | 58.6% | 48.0% | 90.7% |
| 32768 | 46.1 MB | 1.900 ±0.006 | 2.689 ±0.014 | 3.374 ±0.022 | 3.962 ±0.031 | 90.0% | 78.9% | 68.5% | 58.8% | 96.1% |
| full 248320 | 349.6 MB | 1.934 ±0.005 | 2.779 ±0.012 | 3.534 ±0.020 | 4.196 ±0.028 | 93.4% | 84.5% | 75.5% | 66.2% | 100.0% |

Acceptance distribution of the full head, P(accepted = a) for a = 0..k (counts L=0..K: 142, 191, 194, 199, 1422):

| k | a=0 | a=1 | a=2 | a=3 | a=4 | mean accepted | E[acc+1] |
|---|---|---|---|---|---|---|---|
| 1 | 6.6% | 93.4% |  |  |  | 0.934 | 1.934 |
| 2 | 6.6% | 8.9% | 84.5% |  |  | 1.779 | 2.779 |
| 3 | 6.6% | 8.9% | 9.0% | 75.5% |  | 2.534 | 3.534 |
| 4 | 6.6% | 8.9% | 9.0% | 9.3% | 66.2% | 3.196 | 4.196 |

Draft-side bytes read per emitted token = k x (head V bytes + 48.0 MB MTP block) / E[acc+1] (MB; trunk verify bytes not included):

| head V | bytes/draft step | k=1 | k=2 | k=3 | k=4 |
|---|---|---|---|---|---|
| 4096 | 53.7 MB | 30.6 | 46.0 | 57.6 | 68.0 |
| 8192 | 59.5 MB | 33.0 | 48.6 | 60.2 | 70.4 |
| 16384 | 71.0 MB | 38.4 | 55.5 | 67.8 | 78.4 |
| 32768 | 94.1 MB | 49.5 | 70.0 | 83.7 | 95.0 |
| full | 397.6 MB | 205.6 | 286.2 | 337.6 | 379.1 |

#### multilingual de/zh/sv chat (gen): 2148 drafted positions (gen_ml_de, gen_ml_sv, gen_ml_zh)

| head V | head bytes/step | E[acc+1] k=1 | E[acc+1] k=2 | E[acc+1] k=3 | E[acc+1] k=4 | P(L>=1) | P(L>=2) | P(L>=3) | P(L>=4) | draft_1 = full |
|---|---|---|---|---|---|---|---|---|---|---|
| 4096 | 5.8 MB | 1.748 ±0.009 | 2.304 ±0.018 | 2.721 ±0.027 | 3.031 ±0.034 | 74.8% | 55.6% | 41.7% | 31.1% | 87.9% |
| 8192 | 11.5 MB | 1.765 ±0.009 | 2.343 ±0.018 | 2.777 ±0.027 | 3.100 ±0.034 | 76.5% | 57.8% | 43.4% | 32.3% | 91.1% |
| 16384 | 23.1 MB | 1.781 ±0.009 | 2.371 ±0.018 | 2.814 ±0.026 | 3.143 ±0.034 | 78.1% | 59.0% | 44.3% | 33.0% | 93.4% |
| 32768 | 46.1 MB | 1.792 ±0.009 | 2.396 ±0.017 | 2.854 ±0.026 | 3.195 ±0.034 | 79.2% | 60.4% | 45.8% | 34.1% | 95.0% |
| full 248320 | 349.6 MB | 1.824 ±0.008 | 2.460 ±0.017 | 2.939 ±0.025 | 3.298 ±0.033 | 82.4% | 63.6% | 47.9% | 35.9% | 100.0% |

Acceptance distribution of the full head, P(accepted = a) for a = 0..k (counts L=0..K: 379, 402, 338, 258, 771):

| k | a=0 | a=1 | a=2 | a=3 | a=4 | mean accepted | E[acc+1] |
|---|---|---|---|---|---|---|---|
| 1 | 17.6% | 82.4% |  |  |  | 0.824 | 1.824 |
| 2 | 17.6% | 18.7% | 63.6% |  |  | 1.460 | 2.460 |
| 3 | 17.6% | 18.7% | 15.7% | 47.9% |  | 1.939 | 2.939 |
| 4 | 17.6% | 18.7% | 15.7% | 12.0% | 35.9% | 2.298 | 3.298 |

Draft-side bytes read per emitted token = k x (head V bytes + 48.0 MB MTP block) / E[acc+1] (MB; trunk verify bytes not included):

| head V | bytes/draft step | k=1 | k=2 | k=3 | k=4 |
|---|---|---|---|---|---|
| 4096 | 53.7 MB | 30.7 | 46.6 | 59.2 | 70.9 |
| 8192 | 59.5 MB | 33.7 | 50.8 | 64.3 | 76.8 |
| 16384 | 71.0 MB | 39.9 | 59.9 | 75.7 | 90.4 |
| 32768 | 94.1 MB | 52.5 | 78.5 | 98.9 | 117.8 |
| full | 397.6 MB | 218.0 | 323.3 | 405.8 | 482.2 |



### 8.3 IQ4_XS (one prompt per type: chat_1, code_1, math_1, ml_de; plus teacher-forced code_cpp), corpus ranking

MTP block per draft step excluding the output head: dense 40,238,080 B + 8 routed experts 17,301,504 B = 57,539,584 B

#### chat (gen): 716 drafted positions (gen_chat_1)

| head V | head bytes/step | E[acc+1] k=1 | E[acc+1] k=2 | E[acc+1] k=3 | E[acc+1] k=4 | P(L>=1) | P(L>=2) | P(L>=3) | P(L>=4) | draft_1 = full |
|---|---|---|---|---|---|---|---|---|---|---|
| 4096 | 6.9 MB | 1.733 ±0.017 | 2.103 ±0.030 | 2.216 ±0.036 | 2.242 ±0.038 | 73.3% | 37.0% | 11.3% | 2.5% | 78.8% |
| 8192 | 13.8 MB | 1.803 ±0.015 | 2.251 ±0.029 | 2.405 ±0.036 | 2.447 ±0.039 | 80.3% | 44.8% | 15.4% | 4.2% | 86.0% |
| 16384 | 27.5 MB | 1.859 ±0.013 | 2.367 ±0.027 | 2.546 ±0.035 | 2.594 ±0.039 | 85.9% | 50.8% | 17.9% | 4.7% | 93.0% |
| 32768 | 55.1 MB | 1.891 ±0.012 | 2.425 ±0.025 | 2.606 ±0.034 | 2.655 ±0.037 | 89.1% | 53.4% | 18.2% | 4.9% | 96.8% |
| full 248320 | 417.2 MB | 1.911 ±0.011 | 2.464 ±0.024 | 2.656 ±0.033 | 2.703 ±0.037 | 91.1% | 55.3% | 19.3% | 4.6% | 100.0% |

Acceptance distribution of the full head, P(accepted = a) for a = 0..k (counts L=0..K: 64, 256, 258, 105, 33):

| k | a=0 | a=1 | a=2 | a=3 | a=4 | mean accepted | E[acc+1] |
|---|---|---|---|---|---|---|---|
| 1 | 8.9% | 91.1% |  |  |  | 0.911 | 1.911 |
| 2 | 8.9% | 35.8% | 55.3% |  |  | 1.464 | 2.464 |
| 3 | 8.9% | 35.8% | 36.0% | 19.3% |  | 1.656 | 2.656 |
| 4 | 8.9% | 35.8% | 36.0% | 14.7% | 4.6% | 1.703 | 2.703 |

Draft-side bytes read per emitted token = k x (head V bytes + 57.5 MB MTP block) / E[acc+1] (MB; trunk verify bytes not included):

| head V | bytes/draft step | k=1 | k=2 | k=3 | k=4 |
|---|---|---|---|---|---|
| 4096 | 64.4 MB | 37.2 | 61.3 | 87.2 | 115.0 |
| 8192 | 71.3 MB | 39.5 | 63.3 | 88.9 | 116.6 |
| 16384 | 85.1 MB | 45.8 | 71.9 | 100.2 | 131.2 |
| 32768 | 112.6 MB | 59.5 | 92.9 | 129.6 | 169.6 |
| full | 474.7 MB | 248.5 | 385.4 | 536.1 | 702.6 |

#### code (gen): 716 drafted positions (gen_code_1)

| head V | head bytes/step | E[acc+1] k=1 | E[acc+1] k=2 | E[acc+1] k=3 | E[acc+1] k=4 | P(L>=1) | P(L>=2) | P(L>=3) | P(L>=4) | draft_1 = full |
|---|---|---|---|---|---|---|---|---|---|---|
| 4096 | 6.9 MB | 1.615 ±0.018 | 1.894 ±0.030 | 1.961 ±0.035 | 1.975 ±0.036 | 61.5% | 27.9% | 6.7% | 1.4% | 71.2% |
| 8192 | 13.8 MB | 1.676 ±0.017 | 2.000 ±0.030 | 2.095 ±0.036 | 2.122 ±0.038 | 67.6% | 32.4% | 9.5% | 2.7% | 78.4% |
| 16384 | 27.5 MB | 1.767 ±0.016 | 2.168 ±0.029 | 2.281 ±0.035 | 2.316 ±0.038 | 76.7% | 40.1% | 11.3% | 3.5% | 88.8% |
| 32768 | 55.1 MB | 1.818 ±0.014 | 2.254 ±0.028 | 2.384 ±0.035 | 2.426 ±0.038 | 81.8% | 43.6% | 13.0% | 4.2% | 95.4% |
| full 248320 | 417.2 MB | 1.853 ±0.013 | 2.309 ±0.027 | 2.448 ±0.034 | 2.489 ±0.037 | 85.3% | 45.5% | 14.0% | 4.1% | 100.0% |

Acceptance distribution of the full head, P(accepted = a) for a = 0..k (counts L=0..K: 105, 285, 226, 71, 29):

| k | a=0 | a=1 | a=2 | a=3 | a=4 | mean accepted | E[acc+1] |
|---|---|---|---|---|---|---|---|
| 1 | 14.7% | 85.3% |  |  |  | 0.853 | 1.853 |
| 2 | 14.7% | 39.8% | 45.5% |  |  | 1.309 | 2.309 |
| 3 | 14.7% | 39.8% | 31.6% | 14.0% |  | 1.448 | 2.448 |
| 4 | 14.7% | 39.8% | 31.6% | 9.9% | 4.1% | 1.489 | 2.489 |

Draft-side bytes read per emitted token = k x (head V bytes + 57.5 MB MTP block) / E[acc+1] (MB; trunk verify bytes not included):

| head V | bytes/draft step | k=1 | k=2 | k=3 | k=4 |
|---|---|---|---|---|---|
| 4096 | 64.4 MB | 39.9 | 68.0 | 98.6 | 130.5 |
| 8192 | 71.3 MB | 42.5 | 71.3 | 102.1 | 134.4 |
| 16384 | 85.1 MB | 48.1 | 78.5 | 111.9 | 146.9 |
| 32768 | 112.6 MB | 61.9 | 99.9 | 141.7 | 185.6 |
| full | 474.7 MB | 256.1 | 411.2 | 581.7 | 763.0 |

#### math (gen): 716 drafted positions (gen_math_1)

| head V | head bytes/step | E[acc+1] k=1 | E[acc+1] k=2 | E[acc+1] k=3 | E[acc+1] k=4 | P(L>=1) | P(L>=2) | P(L>=3) | P(L>=4) | draft_1 = full |
|---|---|---|---|---|---|---|---|---|---|---|
| 4096 | 6.9 MB | 1.810 ±0.015 | 2.313 ±0.029 | 2.489 ±0.037 | 2.531 ±0.040 | 81.0% | 50.3% | 17.6% | 4.2% | 83.0% |
| 8192 | 13.8 MB | 1.832 ±0.014 | 2.348 ±0.028 | 2.536 ±0.037 | 2.587 ±0.040 | 83.2% | 51.5% | 18.9% | 5.0% | 85.3% |
| 16384 | 27.5 MB | 1.870 ±0.013 | 2.422 ±0.027 | 2.635 ±0.036 | 2.694 ±0.040 | 87.0% | 55.2% | 21.4% | 5.9% | 90.5% |
| 32768 | 55.1 MB | 1.927 ±0.010 | 2.550 ±0.023 | 2.818 ±0.034 | 2.890 ±0.039 | 92.7% | 62.3% | 26.8% | 7.1% | 96.8% |
| full 248320 | 417.2 MB | 1.948 ±0.008 | 2.585 ±0.022 | 2.863 ±0.033 | 2.936 ±0.038 | 94.8% | 63.7% | 27.8% | 7.3% | 100.0% |

Acceptance distribution of the full head, P(accepted = a) for a = 0..k (counts L=0..K: 37, 223, 257, 147, 52):

| k | a=0 | a=1 | a=2 | a=3 | a=4 | mean accepted | E[acc+1] |
|---|---|---|---|---|---|---|---|
| 1 | 5.2% | 94.8% |  |  |  | 0.948 | 1.948 |
| 2 | 5.2% | 31.1% | 63.7% |  |  | 1.585 | 2.585 |
| 3 | 5.2% | 31.1% | 35.9% | 27.8% |  | 1.863 | 2.863 |
| 4 | 5.2% | 31.1% | 35.9% | 20.5% | 7.3% | 1.936 | 2.936 |

Draft-side bytes read per emitted token = k x (head V bytes + 57.5 MB MTP block) / E[acc+1] (MB; trunk verify bytes not included):

| head V | bytes/draft step | k=1 | k=2 | k=3 | k=4 |
|---|---|---|---|---|---|
| 4096 | 64.4 MB | 35.6 | 55.7 | 77.7 | 101.8 |
| 8192 | 71.3 MB | 38.9 | 60.7 | 84.3 | 110.3 |
| 16384 | 85.1 MB | 45.5 | 70.2 | 96.8 | 126.3 |
| 32768 | 112.6 MB | 58.4 | 88.3 | 119.8 | 155.9 |
| full | 474.7 MB | 243.7 | 367.3 | 497.4 | 646.8 |

#### multilingual de/zh/sv chat (gen): 716 drafted positions (gen_ml_de)

| head V | head bytes/step | E[acc+1] k=1 | E[acc+1] k=2 | E[acc+1] k=3 | E[acc+1] k=4 | P(L>=1) | P(L>=2) | P(L>=3) | P(L>=4) | draft_1 = full |
|---|---|---|---|---|---|---|---|---|---|---|
| 4096 | 6.9 MB | 1.697 ±0.017 | 2.039 ±0.030 | 2.127 ±0.035 | 2.142 ±0.037 | 69.7% | 34.2% | 8.8% | 1.5% | 75.3% |
| 8192 | 13.8 MB | 1.775 ±0.016 | 2.189 ±0.029 | 2.303 ±0.035 | 2.324 ±0.037 | 77.5% | 41.3% | 11.5% | 2.1% | 85.1% |
| 16384 | 27.5 MB | 1.825 ±0.014 | 2.285 ±0.028 | 2.412 ±0.034 | 2.441 ±0.037 | 82.5% | 45.9% | 12.7% | 2.9% | 91.8% |
| 32768 | 55.1 MB | 1.851 ±0.013 | 2.334 ±0.027 | 2.472 ±0.034 | 2.503 ±0.036 | 85.1% | 48.3% | 13.8% | 3.1% | 95.3% |
| full 248320 | 417.2 MB | 1.884 ±0.012 | 2.395 ±0.026 | 2.541 ±0.033 | 2.574 ±0.035 | 88.4% | 51.1% | 14.5% | 3.4% | 100.0% |

Acceptance distribution of the full head, P(accepted = a) for a = 0..k (counts L=0..K: 83, 267, 262, 80, 24):

| k | a=0 | a=1 | a=2 | a=3 | a=4 | mean accepted | E[acc+1] |
|---|---|---|---|---|---|---|---|
| 1 | 11.6% | 88.4% |  |  |  | 0.884 | 1.884 |
| 2 | 11.6% | 37.3% | 51.1% |  |  | 1.395 | 2.395 |
| 3 | 11.6% | 37.3% | 36.6% | 14.5% |  | 1.541 | 2.541 |
| 4 | 11.6% | 37.3% | 36.6% | 11.2% | 3.4% | 1.574 | 2.574 |

Draft-side bytes read per emitted token = k x (head V bytes + 57.5 MB MTP block) / E[acc+1] (MB; trunk verify bytes not included):

| head V | bytes/draft step | k=1 | k=2 | k=3 | k=4 |
|---|---|---|---|---|---|
| 4096 | 64.4 MB | 38.0 | 63.2 | 90.9 | 120.3 |
| 8192 | 71.3 MB | 40.2 | 65.2 | 92.9 | 122.7 |
| 16384 | 85.1 MB | 46.6 | 74.5 | 105.8 | 139.4 |
| 32768 | 112.6 MB | 60.8 | 96.5 | 136.6 | 179.9 |
| full | 474.7 MB | 252.0 | 396.4 | 560.6 | 737.7 |

#### corpus code_cpp (tf): 2064 drafted positions (tf_code_cpp)

| head V | head bytes/step | E[acc+1] k=1 | E[acc+1] k=2 | E[acc+1] k=3 | E[acc+1] k=4 | P(L>=1) | P(L>=2) | P(L>=3) | P(L>=4) | draft_1 = full |
|---|---|---|---|---|---|---|---|---|---|---|
| 4096 | 6.9 MB | 1.862 ±0.008 | 2.404 ±0.016 | 2.623 ±0.021 | 2.688 ±0.024 | 86.2% | 54.1% | 21.9% | 6.6% | 89.6% |
| 32768 | 55.1 MB | 1.942 ±0.005 | 2.552 ±0.013 | 2.793 ±0.019 | 2.866 ±0.022 | 94.2% | 61.0% | 24.1% | 7.3% | 98.8% |
| full 248320 | 417.2 MB | 1.951 ±0.005 | 2.570 ±0.013 | 2.817 ±0.019 | 2.892 ±0.022 | 95.1% | 61.9% | 24.7% | 7.5% | 100.0% |

Acceptance distribution of the full head, P(accepted = a) for a = 0..k (counts L=0..K: 101, 685, 768, 356, 154):

| k | a=0 | a=1 | a=2 | a=3 | a=4 | mean accepted | E[acc+1] |
|---|---|---|---|---|---|---|---|
| 1 | 4.9% | 95.1% |  |  |  | 0.951 | 1.951 |
| 2 | 4.9% | 33.2% | 61.9% |  |  | 1.570 | 2.570 |
| 3 | 4.9% | 33.2% | 37.2% | 24.7% |  | 1.817 | 2.817 |
| 4 | 4.9% | 33.2% | 37.2% | 17.2% | 7.5% | 1.892 | 2.892 |

Draft-side bytes read per emitted token = k x (head V bytes + 57.5 MB MTP block) / E[acc+1] (MB; trunk verify bytes not included):

| head V | bytes/draft step | k=1 | k=2 | k=3 | k=4 |
|---|---|---|---|---|---|
| 4096 | 64.4 MB | 34.6 | 53.6 | 73.7 | 95.8 |
| 32768 | 112.6 MB | 58.0 | 88.2 | 120.9 | 157.1 |
| full | 474.7 MB | 243.3 | 369.4 | 505.5 | 656.6 |

Chains cut because the corpus left the trunk's greedy path (lower bound): full head 128 of 2064 positions.


