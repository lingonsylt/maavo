# Task M5.2 report: greedy speculative decoding with the native MTP block on the GPU

Status: **done.** The MTP block runs on the GPU in its own persistent kernel (`decode_mtp`), the window pass exposes the hidden states, the speculative loop (fixed k = 1..3 and adaptive) is exact on all 12 prompts and measured on all four task types. Nothing committed; `docs/archive/MASTER_PLAN.md` untouched; `src/platform/windows` untouched.

Conditions of every number below: Strata stopped, GPU otherwise idle, UD-IQ2_XXS, all experts in VRAM, 60 workgroups of 256 threads, cooperative launch, chat template with thinking on, greedy, **256 generated tokens per run, 3 timed runs after 1 warm-up run per cell**, decode time only (the first token comes from the prefill and is not counted in tok/s; prefill is excluded). Wall time is host wall time around the synchronous calls. The runs were launched with `systemd-run --user` (`scripts/bench/m52_*.sh`); raw outputs are in `bench/results/m5.2/`, the tables below are produced from them by `scripts/bench/m52_summary.py` (`bench/results/m5.2/summary.md` holds every table, including the per-prompt ones). Greedy only: sampling was not studied. All prompts are short (< 100 tokens) and the generated text is mostly the thinking trace, as in M5.1.

## 1. Result in one paragraph

Speculative decoding with the native MTP is **exact** (token for token equal to plain greedy; ctest `gpu_spec`, plus 768 further comparisons in the measurement runs, zero mismatches). Plain decode is 118.0 to 118.4 tok/s. With the best head size measured (V = 32768) and the adaptive k, per task type: **chat +19.6 %, code +21.5 %, multilingual +22.0 %, math +49.5 %**; with the default V = 8192 and adaptive k: chat +13.8 %, code +14.5 %, multilingual +12.5 %, math +38.2 % (ratios of the type means, section 4.2). The draft is cheap (about 0.25 ms per MTP step, 0.4 to 1.8 ms per call at V <= 32768, 3 to 10 % of a round); what limits the gain is the **verify pass** (N = 2: 11.06 ms against 8.40 ms for N = 1) together with a first-draft acceptance of 0.53 to 0.67 on non-math text (V = 8192 .. 32768, in the loop). For non-math text fixed k = 1 is the best fixed choice; k = 2 and 3 pay off on math (and on one multilingual prompt). The GPU draft reproduces the CPU F32 acceptance of M5.1 to within 0.005 in E[accepted + 1].

## 2. What was built

| piece | where | notes |
|---|---|---|
| MTP draft kernel | `src/kernels/hip/decode_mtp.hip`, `mtp_params.h` | separate code object `decode_mtp`, same 60 x 256 cooperative persistent grid and the same grid barrier as the window kernel |
| shared kernel code | `src/kernels/hip/window_common.h` (new) | lines 19..1598 of the old `decode_window.hip`, moved verbatim (helpers, barrier, phases, tiles); `decode_window.hip` keeps only the window kernel and its entry points. **The trunk disassembly is identical before and after the split** (`llvm-objdump` diff of the unbundled code objects), so the trunk kernels are bit-identical and unchanged in speed (plain 118.0..118.4 tok/s, as M3.7's 119.1 at N = 1 with the engine's own loop) |
| engine | `src/engine/engine.{h,cpp}` | `EngineOptions::{mtp, mtp_vocab, mtp_vocab_list}`; `mtp_draft`, `mtp_keep_hidden`, `mtp_past`, `mtp_head_rows`; block 40 bound as a 41st layer (own experts, own KV and indexer cache); eh_proj, enorm, hnorm, nextn.hc_head |
| speculative loop | `src/engine/spec.{h,cpp}` | `prefill_window`, `generate_plain` (N = 1 window passes, the reference), `generate_spec` (fixed k or adaptive), statistics |
| tool | `src/tools/run/main.cpp` | `--spec 1,2,3,a --runs R --mtp-vocab V --mtp-list FILE [--prof]` (plain vs speculative with the exactness check and the tables), `--mtp-study FILE --study-from P` (teacher-forced acceptance) |
| tests | `tests/test_gpu_spec.cpp`, ctest `gpu_spec` | exactness, reduced head (k = 1, 2, 3, adaptive on 12 prompts, 192 tokens) and full head (adaptive and k = 3 on 12 prompts, 96 tokens). Whole suite: 11 of 11 ctests pass (`bench/results/m5.2/ctest_all.txt`) |
| draft vocabulary | `config/draft_vocab_corpus.i32` (+ `.md`) | see 3.3 |
| scripts | `scripts/bench/m52_{spec,study,all,vsweep}.sh`, `m52_summary.py` | |

### 2.1 MTP semantics and kernel

MTP position p takes the token x_p and the trunk hidden state h_{p-1} (the 4-stream residual before the final mixer; zeros at position 0) and predicts x_{p+1}. Per stream s: `[RMSNorm(emb(x_p)) * enorm | RMSNorm_8192(h) * hnorm slice s] -> eh_proj (4096 -> 2048)` gives the block-40 input residual (phases `mtp: embedding norm + h norm + quantize`, `mtp: eh_proj`); then the block (hyper-connection attention half, QSA with the indexer, hyper-connection FFN half, MoE with 8 of 256 routed experts plus the shared expert); then the `nextn.hc_head` mixer and the draft head. Chained steps feed the previous draft token and the MTP block's own post-block residual as h. Per step 21 barriers (63 for a 3-step call).

- The kernel is one launch per call: `ncatch` catch-up steps (tokens whose true hidden state is known), then `nd - 1` chained steps; the head runs on the last catch-up step and on every chained step. The draft argmax over the head rows is taken on the device (lowest row on ties, rows sorted by token id so that this equals the lowest token id, like the full head); the chosen token's F32 embedding row comes from a gathered table in VRAM, so **no host round trip between draft steps** with a reduced head. The host sees the drafts once, after the launch.
- Reduced draft head: the top-V token ids of the frequency list, sorted ascending, gathered once at load time into contiguous rows of the Q5_K output head (1408 B per row in this file) and into an F32 embedding table; the id map stays on the device. Build cost at load only.
- Full vocabulary (`--mtp-vocab 0`): the kernel uses the output head as is (no copy); chaining is host-driven (one launch per draft step, the next embedding row is dequantized on the host), so a call with nd drafts costs nd launches.
- Window pass hidden states: no change to the trunk kernels was needed. After a window pass with the head, the residual of position i sits in the ping-pong buffer `Hb[parity][i]`; the parity is a compile-time function of the layer structure (`win_hcur`). A wrong parity would have broken acceptance; the teacher-forced agreement with the CPU in 4.4 confirms it. `mtp_keep_hidden(i)` copies a slot to the persistent "previous hidden" buffer (used across prefill windows).
- Weights: the MTP block is Q4_K in the IQ2_XXS file (MoE kind 5 in the kernel, Q5_K = kind 1 for the IQ4_XS file, chosen from the tensor types; unsupported types throw). The kernel's own scratch is separate from the trunk's (`make_window_scratch`), its own KV/indexer cache is the 41st layer's state.
- Resources of `decode_mtp`: 256 VGPRs, 200 B/lane scratch, 23280 B LDS (the trunk window kernel has the same character). Compiles standalone in about 7 s.
- VRAM of the MTP: 543 MiB at V = 8192, 618 MiB at 16384, 768 MiB at 32768, 468 MiB with the full head (engine log line "VRAM about", `EngineStats::vram_mtp_bytes`; it counts the block's experts, the dense tensors, the gathered rows, the F32 embedding table and the scratch).

### 2.2 The speculative loop (`generate_spec`)

State: trunk evaluated up to P (n_past = P), the pending token t (already emitted, not yet evaluated), and a catch-up list for the MTP.

1. `mtp_draft(pos0, ctoks, hsel, ncatch, k, drafts)`: catch up the MTP over the list (the pending token with h_{P-1}, plus after a partial acceptance the accepted drafts with their true hidden states), then k drafts.
2. `eval_window([t, d1..dk], N = k + 1)` verify pass, with the head, argmax only.
3. Accept the longest prefix with `argmax[j] == d_{j+1}`, emit the accepted drafts and the bonus token `argmax[m]`; `rollback(P + m + 1)` of the trunk when m < k (the 5-slot snapshot ring of M3.4; host-side only, prints as 0.000 ms per round in the outputs).
4. MTP cache: positions P + 1 .. P + m + 1 are recomputed in the next call with the true hidden states of window slots 0..m (`hsel = 0..m`); `mtp_draft` accepts `pos0 <= mtp_past()` for that. The positions written by the chained steps with the MTP's own hidden state are simply overwritten (entries above the current position are never read).
5. Stop rules identical to the plain loop (EOG not emitted, at most max_new tokens), so the outputs are comparable.

Prefill runs in windows of 4 (window pass with head, `prefill_window`), with one MTP catch-up call per window. It is not optimised and not part of any tok/s number.

**Adaptive k** (1..3): conditional acceptance a_j of draft position j = (decayed accepted + 2 x 0.62) / (decayed reached + 2), counts decayed by 0.98 per round; expected tokens per round E_k = 1 + sum_{j<=k} prod_{i<=j} a_i; costs are running means of the measured host wall times of the draft call (per k) and the verify pass (per N) (priors for T_verify: the M3.7 table, replaced by the first measurement). Chooses the k with the largest E_k / (T_verify(k+1) + T_draft(k)); every draft length is tried once at the start and every 16th round drafts k = 3 regardless, because the acceptance of the deeper positions is only observed in rounds that draft that deep. Fixed-k mode is `SpecConfig::k`.

## 3. Draft vocabulary list

### 3.1 Source

`config/draft_vocab_corpus.i32`: the first 32768 entries of `bench/results/m5.1/rank_corpus.i32` (little-endian int32 token ids, most frequent first). That ranking is the M5.1 "corpus" ranking: counts of the tokens of the `bench/corpus` files after the first 2100 tokens of each file, **29,632 tokens, 6,411 distinct** (`rank_corpus.i32.json`); ties and ids never seen are ordered by token id. So **only the first 6,411 entries are measured frequencies**; the rest of the list is in token-id order, which means V = 8192 is "all seen tokens plus the lowest-id unseen ones", and V = 16384 / 32768 add more low ids. The engine takes the first V entries and sorts them by id. The list is not tuned on the benchmark prompts of this task (the M5.1 greedy generations of those prompts were not used for the ranking; the M5.1 mix ranking, which is better at V = 4096, was not used).

### 3.2 Why V matters

The full head accepts more (a draft that is out of the reduced vocabulary can never be right). The cost is the head's bytes per step: 11.5 MB (V = 8192), 23 MB, 46 MB (32768), 350 MB (full) of Q5_K rows. Measured `head: output gemv` per step: 22.4, (not profiled), 97.1 and 669.5 microseconds, that is 515, 475 and 522 GB/s.

## 4. Results

### 4.1 Exactness

- ctest `gpu_spec` (passes, 147 s): reduced head V = 8192, 9 maavo-run prompts + `ml_{de,zh,sv}`, 192 tokens, fixed k = 1, 2, 3 and adaptive, each against the plain greedy output; full head (host-driven chaining), 12 prompts, 96 tokens, k = 3 and adaptive. Zero mismatches.
- Measurement runs: every speculative run of every cell (4 head sizes x 12 prompts x 4 modes x 4 runs including warm-up) was compared with the plain output; `grep MISMATCH bench/results/m5.2/*/*.txt` is empty, every file ends with "exactness: all speculative outputs equal the plain greedy output" (48 files).
- Why it holds: the window pass gives bit-identical logits to sequential N = 1 passes (M3.4/M3.5, `gpu_window`), accepted tokens are exactly the verified argmaxes, and the rollback restores the recurrent state (M3.4).

### 4.2 tok/s per task type (median of the 3 timed runs per prompt, then mean over the 3 prompts of a type; speed-up in brackets = ratio of the means to plain)

**V = 8192 (default)**

| type | plain | k=1 | k=2 | k=3 | adaptive |
|---|---|---|---|---|---|
| chat | 118.36 | 137.13 (1.159x) | 122.48 (1.035x) | 109.89 (0.928x) | 134.66 (1.138x) |
| code | 118.06 | 137.78 (1.167x) | 127.75 (1.082x) | 118.30 (1.002x) | 135.18 (1.145x) |
| math | 118.06 | 158.47 (1.342x) | 162.35 (1.375x) | 163.23 (1.383x) | 163.18 (1.382x) |
| multilingual | 118.26 | 135.53 (1.146x) | 123.82 (1.047x) | 111.17 (0.940x) | 133.05 (1.125x) |

**V = 32768 (best measured)**

| type | plain | k=1 | k=2 | k=3 | adaptive |
|---|---|---|---|---|---|
| chat | 118.27 | 143.73 (1.215x) | 137.41 (1.162x) | 127.02 (1.074x) | 141.48 (1.196x) |
| code | 118.00 | 145.46 (1.233x) | 141.45 (1.199x) | 133.15 (1.128x) | 143.33 (1.215x) |
| math | 118.06 | 164.48 (1.393x) | 175.49 (1.486x) | 181.15 (1.534x) | 176.49 (1.495x) |
| multilingual | 118.25 | 143.24 (1.211x) | 132.30 (1.119x) | 125.75 (1.063x) | 144.26 (1.220x) |

**Full vocabulary head**

| type | plain | k=1 | k=2 | k=3 | adaptive |
|---|---|---|---|---|---|
| chat | 118.28 | 141.20 (1.194x) | 131.92 (1.115x) | 121.18 (1.025x) | 138.65 (1.172x) |
| code | 118.05 | 140.81 (1.193x) | 134.60 (1.140x) | 127.24 (1.078x) | 139.28 (1.180x) |
| math | 118.04 | 158.44 (1.342x) | 165.90 (1.405x) | 171.63 (1.454x) | 161.88 (1.371x) |
| multilingual | 118.27 | 142.10 (1.201x) | 131.17 (1.109x) | 122.54 (1.036x) | 139.52 (1.180x) |

V = 16384: see `bench/results/m5.2/summary.md` (between the two: chat 1.191 / 1.104 / 1.014, code 1.213 / 1.170 / 1.106, math 1.382 / 1.459 / 1.479, multilingual 1.200 / 1.115 / 1.028 at k = 1 / 2 / 3, adaptive 1.158 / 1.196 / 1.412 / 1.171).

Per prompt (V = 32768; the others are in `summary.md`):

| prompt | plain | k=1 | k=2 | k=3 | adaptive | best fixed speed-up |
|---|---|---|---|---|---|---|
| chat_1 | 118.39 | 153.69 (1.298) | 150.47 (1.271) | 142.95 (1.207) | 150.86 (1.274) | 1.298 |
| chat_2 | 118.23 | 134.12 (1.134) | 119.72 (1.013) | 105.18 (0.890) | 131.90 (1.116) | 1.134 |
| chat_3 | 118.20 | 143.38 (1.213) | 142.05 (1.202) | 132.93 (1.125) | 141.69 (1.199) | 1.213 |
| code_1 | 118.04 | 152.52 (1.292) | 147.41 (1.249) | 144.23 (1.222) | 149.91 (1.270) | 1.292 |
| code_2 | 117.97 | 140.16 (1.188) | 136.62 (1.158) | 121.77 (1.032) | 139.25 (1.180) | 1.188 |
| code_3 | 118.00 | 143.70 (1.218) | 140.32 (1.189) | 133.46 (1.131) | 140.83 (1.193) | 1.218 |
| math_1 | 117.82 | 166.17 (1.410) | 177.35 (1.505) | 184.83 (1.569) | 176.25 (1.496) | 1.569 |
| math_2 | 118.18 | 160.77 (1.360) | 170.25 (1.441) | 169.73 (1.436) | 170.26 (1.441) | 1.441 |
| math_3 | 118.17 | 166.51 (1.409) | 178.87 (1.514) | 188.90 (1.599) | 182.97 (1.548) | 1.599 |
| ml_de | 118.31 | 155.75 (1.316) | 156.48 (1.323) | 158.55 (1.340) | 165.75 (1.401) | 1.340 |
| ml_zh | 118.20 | 134.66 (1.139) | 118.65 (1.004) | 109.54 (0.927) | 131.53 (1.113) | 1.139 |
| ml_sv | 118.24 | 139.32 (1.178) | 121.77 (1.030) | 109.16 (0.923) | 135.51 (1.146) | 1.178 |

Reading:
- Run-to-run spread is small (min..max of the 3 timed runs mostly within 0.3 tok/s, see the `.txt` files); the differences between **prompts** are large: at V = 32768, k = 1, chat_2 gains 13 %, ml_zh 14 %, while chat_1 and code_1 gain 29 to 30 % and math 36 to 41 %; at k = 3 chat_2 (0.890x), ml_zh (0.927x) and ml_sv (0.923x) fall below plain. Type means hide this; three prompts per type is a small sample.
- **Fixed k = 1 is the best fixed choice for chat, code and multilingual** at every V (type means); k = 2 and 3 are better only for math, and for ml_de at V = 32768 (k = 3: 1.340x, k = 1: 1.316x). The adaptive mode is **never below plain on any of the 12 prompts at any V** (lowest 1.035x, ml_zh at V = 8192), and is 0 to 3.3 % below the best fixed k on every prompt at V = 8192, up to 4.6 % (V = 32768), 7.8 % (V = 16384), 6.9 % (full) on some math prompts; it beats the best fixed k on ml_de at V = 32768 (+4.5 %) and equals it on code_1 at V = 8192. Fixed k = 3 loses against plain on 3 to 5 prompts per head size (e.g. chat_2 0.804x, ml_zh 0.810x at V = 8192).

### 4.3 Acceptance

In the speculative loop (accepted / reached of draft position j given the previous ones accepted, fixed k = 3, all timed runs; the first 256 generated tokens of each prompt):

V = 8192:

| type | j=1 | j=2 | j=3 | tokens per round (k=3) |
|---|---|---|---|---|
| chat | 0.575 (675/1173) | 0.436 (294/675) | 0.571 (168/294) | 1.982 |
| code | 0.601 (642/1068) | 0.593 (381/642) | 0.559 (213/381) | 2.154 |
| math | 0.826 (639/774) | 0.784 (501/639) | 0.778 (390/501) | 2.983 |
| multilingual | 0.527 (615/1167) | 0.541 (333/615) | 0.586 (195/333) | 2.015 |

V = 32768:

| type | j=1 | j=2 | j=3 | tokens per round (k=3) |
|---|---|---|---|---|
| chat | 0.668 (669/1002) | 0.601 (402/669) | 0.582 (234/402) | 2.337 |
| code | 0.666 (621/933) | 0.715 (444/621) | 0.696 (309/444) | 2.472 |
| math | 0.925 (630/681) | 0.852 (537/630) | 0.855 (459/537) | 3.379 |
| multilingual | 0.635 (648/1020) | 0.597 (387/648) | 0.636 (246/387) | 2.327 |

Full head:

| type | j=1 | j=2 | j=3 | tokens per round (k=3) |
|---|---|---|---|---|
| chat | 0.707 (672/951) | 0.647 (435/672) | 0.586 (255/435) | 2.461 |
| code | 0.705 (624/885) | 0.750 (468/624) | 0.705 (330/468) | 2.602 |
| math | 0.945 (615/651) | 0.893 (549/615) | 0.896 (492/549) | 3.527 |
| multilingual | 0.722 (678/939) | 0.628 (426/678) | 0.606 (258/426) | 2.499 |

**Teacher-forced on the M5.1 sequences, GPU draft against the CPU F32 reference.** The M5.1 greedy sequences (prompt + 720 generated tokens, cached in `bench/results/m5.1/ud-iq2_xxs/cache/gen_*.ids`) are replayed on the GPU one position at a time (`maavo-run --mtp-study`, 716 scored positions per prompt, first scored position = first generated token, as in M5.1), 3 drafts per position; E[accepted + 1] = 1 + mean(min(L, k)), CPU numbers from the M5.1 json files (`hist_accepted_leading`, L capped at 3):

| type | head | CPU F32 k=1/2/3 | GPU k=1/2/3 | positions CPU / GPU |
|---|---|---|---|---|
| chat | V=8192 | 1.623/2.007/2.258 | 1.622/2.004/2.255 | 2148 / 2148 |
| chat | full | 1.770/2.318/2.689 | 1.771/2.316/2.685 | 2148 / 2148 |
| code | V=8192 | 1.619/1.987/2.202 | 1.618/1.984/2.197 | 2148 / 2148 |
| code | full | 1.808/2.433/2.902 | 1.807/2.431/2.899 | 2148 / 2148 |
| math | V=8192 | 1.791/2.416/2.910 | 1.791/2.417/2.912 | 2148 / 2148 |
| math | full | 1.934/2.779/3.534 | 1.933/2.779/3.533 | 2148 / 2148 |
| multilingual | V=8192 | 1.703/2.193/2.538 | 1.703/2.193/2.540 | 2148 / 2148 |
| multilingual | full | 1.824/2.460/2.939 | 1.824/2.460/2.939 | 2148 / 2148 |

The GPU engine (int8 activations, F16 KV) reproduces the CPU F32 study to within 0.005 in E for every cell (2148 positions per type); the draft step, the hidden-state hand-over and the reduced head are therefore consistent with the reference. The GPU trunk's argmax equalled the sequence's next token (the CPU F32 greedy token) at 710 to 719 of the 719 positions after the prompt of each sequence (per-prompt numbers in the study files `bench/results/m5.2/study_*/*.txt`: mismatches 0 to 9, all teacher-forced, so no divergence follows).

The in-loop acceptance (tables above) is lower than the teacher-forced one (e.g. chat, V = 8192, j = 1: 0.575 in the loop, about 0.62 teacher-forced). Not investigated; possible reasons (not verified): the loop covers only the first 256 generated tokens, which is the start of the reasoning trace, and rounds start right after a mismatch, which is not a uniform sample of positions.

### 4.4 Costs (host wall time, fixed-k runs of all prompts; `summary.md` has all heads)

Verify pass (the same for every head, V = 8192 numbers): N = 2: 11.058 ms, N = 3: 14.312 ms, N = 4: 16.962 ms (M3.7 kernel time: 11.036 / 14.349 / 17.058; N = 1: 8.399 ms in M3.7; plain here runs at 118.0 to 118.4 tok/s through `eval_window`).

MTP draft call (V = 8192 / V = 32768 / full): ncatch = 1, nd = 1: 0.376 / 0.443 / 1.009 ms; ncatch = 1, nd = 3: 0.911 / 1.213 / 3.044 ms; ncatch = 4, nd = 3: 1.534 / 1.829 / 3.661 ms. Per step about 0.2 to 0.3 ms at V = 8192 (each extra catch-up or chained step adds about 0.23 to 0.29 ms); the launch + result copy overhead is about 0.13 ms per call (host wall 0.873 ms against 0.741 ms of kernel phase time in the 3-step profile).

A round at k = 1, V = 8192 costs 11.06 + 0.38 to 0.59 = about 11.4 to 11.6 ms for 1.45 to 1.9 tokens (plain: 8.40 ms per token, M3.7), so the break-even first-draft acceptance is about 0.36 (1.31 tokens per N = 2 pass without the draft, about 1.36 with it); the first-draft acceptance measured in the loop on non-math is 0.53 to 0.72 depending on V, on math 0.83 to 0.95.

### 4.5 Draft kernel profile

`maavo-run --spec 3 --prof` repeats one call (1 catch-up token, 3 drafts: 3 steps, 63 barriers) 36 times at the end of a chat prompt; phase time = time between consecutive barriers seen by WG 0, mean of the calls (`bench/results/m5.2/profile_v{8192,32768,0}.txt`). V = 8192, microseconds per call (3 steps), phase total 741.0 us, host wall 0.873 ms:

| phase | us per call | us per step |
|---|---:|---:|
| hc attn: prep streams / down / up+mix+quant | 22.9 / 26.1 / 27.0 | 25.3 |
| qsa: q/k/v/idx gemv | 79.7 | 26.6 |
| qsa: prep+pool / attention / o gemv | 11.6 / 24.9 / 30.8 | 22.4 |
| hc ffn: prep / down / up+mix+quant | 19.9 / 19.1 / 23.0 | 20.7 |
| moe: router | 13.6 | 4.5 |
| moe: top-8 + shared gate/up | 25.6 | 8.5 |
| moe: gate/up+swiglu | 72.7 | 24.2 |
| moe: quantize hidden | 13.5 | 4.5 |
| moe: down+combine (+shared down) | 61.9 | 20.6 |
| head: prep / hc down / hc up+mix+quant | 23.3 / 17.8 / 24.7 | 22.0 |
| head: output gemv (8192 rows) | 67.2 | 22.4 |
| mtp: embedding norm + h norm + quantize | 46.3 | 15.4 |
| mtp: eh_proj (4 streams) | 96.2 | 32.1 |

V = 32768: phase total 1113.1 us, host wall 1.246 ms, `head: output gemv` 291.4 us (97.1 per step). Full head: 3 launches, phase total 2855.0 us, wall 3.254 ms, `head: output gemv` 2008.5 us (669.5 per step).

Reading (the profile run records phase stamps, so it is not the production run): a step is 21 barrier-separated phases of 4 to 32 microseconds, about 250 us per step. A bytes roofline of the step was **not computed**, so how much of this is latency and how much bandwidth is not established here; the phases that move almost no data (the 9 hyper-connection phases, 68 us per step; router and quantize phases, 9 us) are latency by construction. The largest single phases are `mtp: eh_proj` (32 us per step: 4 jobs, one per stream, of a 4096 -> 2048 matrix), `qsa: q/k/v/idx gemv` (27 us), `moe: gate/up+swiglu` (24 us), the head gemv (22 us at V = 8192) and `moe: down+combine` (21 us).

## 5. Findings and caveats

1. **The speed-up is limited by the verify pass and the first-draft acceptance, not by the draft.** Draft share of a round (host wall times of section 4.4): 3 to 5 % at k = 1 and 5 to 8 % at k = 3 with V = 8192; with the full head 8 to 10 % at k = 1 and 15 to 18 % at k = 3. Verify at N = 2 costs 31 % more than N = 1 for one extra token.
2. **Head size is a real lever, and V = 32768 is the best of the four measured sizes**: going from V = 8192 to 32768 costs +0.07 ms (1 draft step) to +0.10 ms per step (3 steps) and raises first-draft acceptance by 6 to 11 points (chat .575 -> .668, code .601 -> .666, math .826 -> .925, multilingual .527 -> .635). The full head accepts more (0.71 to 0.95) but its draft call costs 2.4 to 3.3 x the V = 8192 call, and **V = 32768 is ahead of the full head in every cell of the per-type tables** (e.g. math k = 3: 1.534x against 1.454x, adaptive: 1.495x against 1.371x). The list is a corpus ranking of limited size (3.1), so a larger or better list could move the optimum.
3. **Adaptive k** works as a safety net (never below plain on any prompt at any V, whereas fixed k = 3 loses about 19 to 20 % on chat_2 and ml_zh at V = 8192) but on non-math text it is 0 to 3 % below fixed k = 1 (per-prompt gaps in 4.2).
4. The MTP cache after a partial acceptance is fixed by recomputing the accepted positions with the true hidden states (what the CPU study did); the catch-up makes calls 0.2 to 0.3 ms longer per extra token.
5. Only greedy, thinking-on chat, short prompts, 256 generated tokens; the longest sequence run through the MTP was 759 positions (study). The window kernel is limited to `start_pos + n <= 2048` (M3.4, no indexer top-k path); the MTP kernel shares that code and has the same limit by construction (its indexer branch for longer contexts, `idx_top_blocks`, was **not exercised**).
6. UD-IQ4_XS was not checked (not required). The kernel selects the Q5_K MoE kind for it, but that path has **not been run**.
7. Prefill is not optimised (4-token windows with head and one MTP launch per window) and was not timed.
8. The draft-vocabulary list is derived from 29,632 corpus tokens; only 6,411 ids are measured. A better ranking (more text, a mix by type, as in M5.1's mix ranking) could raise V = 8192 acceptance; not tried.

## 6. Next leaks and proposals for the plan

1. **Verify cost** (the biggest lever): the N = 2 pass is +2.66 ms over N = 1, N = 3 +5.9, N = 4 +8.6 (union of experts grows with N, M3.6). Anything that makes the window pass cheaper per extra token raises the gain for every acceptance level (break-even first-draft acceptance at k = 1 is now about 0.37).
2. **Default V = 32768 instead of 8192** (`--mtp-vocab 32768`; `config/draft_vocab_corpus.i32` already holds 32768 ids): +0.07 to +0.10 ms per draft step, +225 MiB VRAM, adaptive speed-up +6 to +10 points on chat, code and multilingual and +11 on math (section 4.2). The code default is still 8192 as specified; this choice remains open.
3. **Adaptive as the default overall**; fixed k = 1 is slightly better on non-math. A longer probe interval or a type-aware prior would close part of the gap; using the draft's own confidence (logit margin of the head) to choose k per round is a possible improvement. Neither was tried.
4. **Draft step latency** (0.25 ms per step, 21 barriers): merge phases (the 3 hyper-connection phases per half), give `mtp: eh_proj` more than 4 jobs (4 streams x RPW = 2 leave most of the 60 workgroups idle). Not estimated; the gain is bounded by the draft's share of a round (3 to 5 % at k = 1, V = 8192), so it is a small lever next to items 1 and 2.
5. **A second candidate per position or a tiny tree** (e.g. top-2 for the first draft, verified in the same N = 3 window as two branches) could convert the non-math 40 % first-draft misses; it needs a branch-aware window attention and recurrent state handling and was not explored.

## 7. Files

New: `src/kernels/hip/{decode_mtp.hip,mtp_params.h,window_common.h}`, `src/engine/spec.{h,cpp}`, `tests/test_gpu_spec.cpp`, `config/draft_vocab_corpus.{i32,md}`, `scripts/bench/m52_{spec,study,all,vsweep}.sh`, `scripts/bench/m52_summary.py`, `bench/results/m5.2/`. Modified: `src/kernels/hip/decode_window.hip` (now only the kernel and entry points; helpers moved to `window_common.h`), `src/engine/engine.{h,cpp}`, `src/tools/run/main.cpp`, `cmake/maavo_gpu.cmake` (kernel list), `CMakeLists.txt` (spec.cpp, test, `gpu_spec`, tokenizer link for the GPU tests). No shared-code `#ifdef`, no Windows file touched.
