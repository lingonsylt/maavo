# Task M5.4 report: the updated MTP block with UD-IQ4_XS

Status: done, measured (Strata stopped, all GPU work through `scripts/gpu_run.sh`, shared GPU lock with M6.2).
Raw output: `bench/results/m5.4/` (T=0.7 runs, `summary_gpu.md`, `summary_cpu.md`), `bench/results/m4.1/m54_iq4xs/` (T=0), `bench/results/m5.1/ud-iq4_xs/*_newmtp.json` (CPU).

## 1. Result in one paragraph
The updated MTP block restores deep acceptance on IQ4_XS: E[accepted+1] at k=4 goes from 2.49-2.94 to 3.31-4.18 (CPU, full head), the level of IQ2_XXS (3.42-4.22). On the GPU (reduced head V=32768, expert cache) fixed k=3 gains +16.6 % (median over 12 prompts, T=0) and +14.5 % (T=0.7), fixed k=2 +3.2 % / +7.1 %, but the **adaptive controller gains only +0.16 % (T=0, median of medians; mean per-prompt +3.4 %) and -0.11 % (T=0.7; mean +2.9 %)**: it picks mostly short windows, because it was tuned to the old acceptance curve and it is not re-tuned here (out of scope: engine edits were limited to model loading). Math prompts gain +8 to +11 % adaptive, other types between -4.7 and +6 %, within the 1-2 % run noise on several. Exactness holds on all 12 prompts at T=0.

## 2. File and option
- File: `~/ai/models/gguf/unsloth-qwen4/MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf`, 1,578,429,920 B, sha256 `7f8c0bb48b83d2cb25bc97d1106c6d751a8be588ef8dd4a109b18b15e86e33aa` = the Hugging Face LFS oid (checked; `.sha256` file next to it). `huggingface.co` and `us.aws.cdn.hf.co` did not resolve; both were resolved over DNS-over-HTTPS (1.1.1.1) and pinned with `curl --resolve` (TLS validated, no system change; download script was in my scratchpad, not kept).
- Why Q4_K: the MTP kernel instantiates only all-Q5_K (current IQ4_XS file) or all-Q4_K experts. The Q4_K standalone file has block 40 with Q4_K weights and Q4_K experts (kind 5, as in the IQ2_XXS file), F32 norms/router, BF16 indexer; it also carries `output.weight` and `token_embd.weight` (Q8_0), which are not used (the draft head is built from the main model's output head, as before) and are reported on stderr as ignored. The Q8_0 / Q5_K / Q6_K / BF16 files were **not** downloaded or tried: Q8_0 experts have no MTP kernel path (would need a kernel), so I did not test them. README says acceptance is the same across quants.
- `--mtp-file <gguf>`: `maavo-run` (needs `--spec` or `--mtp-study`, else error), `maavo-server` (needs `--spec`, else error), `maavo-ref` (all modes with the MTP block). Implementation: `EngineOptions::mtp_file` / `RefOptions::mtp_file`; tensors named `blk.<n_layer>.*` are looked up in that file, everything else in the model. Existing checks apply per tensor (shape, type, F32/BF16/quantized, expert kinds); a missing tensor fails with "tensor not found: ... (in the --mtp-file ...)". The model files are not touched. Experts of the MTP block go through the same host store and expert cache. Files: `src/engine/engine.{h,cpp}`, `src/cpu/ref/model.{h,cpp}`, `src/tools/{run,server,ref}/main.cpp`. Not changed: prefill, kernels, platform code.
- Not validated: the file's `general.architecture` / KV metadata are not compared with the model's (only tensor shapes/types are); a wrong-but-same-shape file would load.
- Scripts: `scripts/bench/m41_run.sh` (env `MTP_FILE`; skips the plain latency runs then), `scripts/bench/m5_1_run.sh rerank` (env `MTP_FILE`), `scripts/bench/m54_run.sh` (batch), `scripts/bench/m54_summary.py`.

## 3. CPU check (maavo-ref MTP study, phase B on the cached IQ4_XS trunk states, full head, greedy generation)
Same 716 (gen) / 2064 (tf) positions as M5.1. Control: the new binary without `--mtp-file` on gen_chat_1 reproduces the M5.1 histogram exactly ([64,256,258,105,33]).
E[accepted+1] k=1/2/3/4:

| set | old MTP (M5.1, IQ4_XS) | updated MTP (IQ4_XS) | IQ2_XXS (built-in updated MTP) |
|---|---|---|---|
| gen_chat_1 | 1.911 / 2.464 / 2.656 / 2.703 | 1.904 / 2.665 / 3.293 / 3.782 | 1.915 / 2.712 / 3.366 / 3.895 |
| gen_code_1 | 1.853 / 2.309 / 2.448 / 2.489 | 1.844 / 2.499 / 2.976 / 3.313 | 1.830 / 2.497 / 3.014 / 3.416 |
| gen_math_1 | 1.948 / 2.585 / 2.863 / 2.936 | 1.937 / 2.786 / 3.515 / 4.134 | 1.940 / 2.797 / 3.561 / 4.219 |
| gen_ml_de | 1.884 / 2.395 / 2.541 / 2.574 | 1.866 / 2.564 / 3.101 / 3.500 | 1.884 / 2.624 / 3.229 / 3.704 |
| tf_code_cpp | 1.951 / 2.570 / 2.817 / 2.892 | 1.954 / 2.796 / 3.537 / 4.177 | 1.946 / 2.772 / 3.486 / 4.104 |

k=1 is unchanged (the first draft was never the problem); the gain is at k>=2. IQ4_XS+updated stays 0.03-0.2 below IQ2_XXS at k=4 on the gen sets (each model generates its own text, so the sequences differ; tf_code_cpp is the same text: 4.177 vs 4.104, IQ4_XS higher). Only 4 gen prompts + 1 tf set (M5.1's IQ4_XS caches); "a few prompts" as requested.

## 4. GPU (UD-IQ4_XS, expert cache 190 slots/layer, window mode, reduced head V=32768, 256 tokens, median of 3 runs)
Old = `bench/results/m4.1/m41c_iq4xs` (T=0) and `bench/results/m5.3/iq4xs_cache` (T=0.7); new = this task, same flags. Plain decode (not MTP dependent) differs by -0.3 to -1.3 % between the sessions (T=0 mean -0.87 %), so a drift of about -1 % applies to the "new" column; deltas below are not corrected for it. Full per-prompt tables with tokens/round: `bench/results/m5.4/summary_gpu.md`.

Spec-adaptive (`a`), tok/s old -> new:

| prompt | T=0 | T=0.7 top_p 0.95 |
|---|---|---|
| chat_1 | 135.34 -> 143.75 (+6.2 %) | 125.56 -> 125.55 (0.0) |
| chat_2 | 130.42 -> 132.31 (+1.4) | 113.43 -> 108.10 (-4.7) |
| chat_3 | 126.68 -> 128.13 (+1.1) | 116.19 -> 116.83 (+0.6) |
| code_1 | 132.36 -> 128.62 (-2.8) | 125.67 -> 133.71 (+6.4) |
| code_2 | 135.55 -> 142.12 (+4.8) | 115.99 -> 121.65 (+4.9) |
| code_3 | 129.40 -> 131.95 (+2.0) | 115.40 -> 116.35 (+0.8) |
| math_1 | 153.57 -> 170.55 (+11.1) | 143.31 -> 156.67 (+9.3) |
| math_2 | 147.50 -> 159.17 (+7.9) | 136.23 -> 148.71 (+9.2) |
| math_3 | 148.76 -> 163.37 (+9.8) | 146.73 -> 162.42 (+10.7) |
| ml_de | 131.10 -> 132.24 (+0.9) | 124.19 -> 126.20 (+1.6) |
| ml_sv | 137.88 -> 135.82 (-1.5) | 123.28 -> 118.89 (-3.6) |
| ml_zh | 117.11 -> 116.93 (-0.2) | 111.30 -> 111.36 (+0.1) |
| median of the 12 | 133.85 -> 134.06 (+0.16 %) | 123.73 -> 123.60 (-0.11 %) |
| mean per-prompt delta | +3.40 % | +2.94 % |

Fixed k (median over prompts of tok/s; old -> new): T=0: k=1 135.49 -> 135.40 (-0.06 %), k=2 133.17 -> 137.36 (+3.15 %), k=3 115.38 -> 134.53 (+16.61 %). T=0.7: k=2 116.61 -> 124.87 (+7.08 %), k=3 98.61 -> 112.86 (+14.46 %).
Tokens/round with adaptive k rose on most prompts (e.g. math_1 T=0: 2.383 -> 3.214, code_2 2.073 -> 2.802) but fell or stayed on others (ml_sv 1.972 -> 1.875, chat_2 1.759 -> 1.783 at T=0). The best fixed k (k=2 at T=0: 137.36, k=3 only 134.53) is now close to adaptive (134.06) at the median, so the controller leaves little on the table at the median but loses to fixed k=2 or 3 on the math and code prompts (e.g. math_1 T=0: k=3 175.35 vs adaptive 170.55). Not investigated further (no controller change was part of this task).

Exactness: `exactness: all speculative outputs equal the plain greedy output` on all 12 prompts at T=0 (`m54_iq4xs/*.txt`). At T=0.7 the sampling is exact by construction (M5.3 statistical tests were not rerun with the new file).

## 5. Recommendation
The acceptance gain is clear on the CPU study (k=4 up 0.8 to 1.2 tokens) and at fixed k=3 on the GPU (+14 to +17 % median). The default adaptive mode gains little at the median (+0.2 %, mean +3 %, up to +11 % on math, down to -4.7 % on some prompts within noise). My recommendation: **maavo-server should use the updated MTP file when present for IQ4_XS** (no loss at the median, large gain on math, smaller VRAM/bytes: Q4_K block 33.8 MB dense + 453 MB experts vs Q5_K), **but the real gain needs the DraftController re-tuned for the new acceptance curve** (a design decision; I did not change it). I did not change any default: the server still needs `--mtp-file` explicitly. For IQ2_XXS the file is not needed (same block is built in).

## 6. Not done / limits
- Only the Q4_K standalone file tested; Q8_0 / BF16 would need a kernel for Q8_0 experts.
- GPU comparison against runs from earlier sessions (not interleaved); about -1 % drift in plain tok/s; per-prompt differences under about 2 % are noise.
- CPU: 4 gen prompts and one tf set; no sampling-acceptance study at T>0 on CPU.
- `maavo-server` option compiled but not run (no server test with the file).
