# More than one model: one engine per model, tried out with Gemma 4 (2026-12-29)

Goal — new models at maavo's speed, with an engine built for each model on demand. Baseline is Strata where it supports the model. Qwen4 must not change.

## Result

- Every model has its own engine and its own server program in `src/models/<name>/`. Everything else is shared, and the server depends on no engine.
- `docs/RUNBOOK_new_model.md` is the procedure: worth it, correct, fast, done. Each step has a gate that a script decides (`scripts/tools/model_gate.py`), and `scripts/tools/new_engine.sh` makes the starting copy.
- Gemma 4 26B-A4B went through steps 1 and 2 with it. It is correct and works behind the server, but it is not optimised, so it is hidden from the menus.
- Qwen4: all 47 compiled kernels are identical to those of main (dfe0ed0), and a test now fails when that changes. On the same 44 requests it writes the same text at the same speed as before.

## What moved

| Before | Now |
|---|---|
| `src/engine`, Qwen4 kernels, reference pass, chat template, reply parser, server main, tools | `src/models/qwen4/` |
| Qwen4 rules inside the server | the interface `src/server/chat_format.h`; `src/server/serve.h` holds the common options and the listening loop |
| `scripts/bench/strata_baseline.py` | `scripts/bench/server_bench.py`, for any server |
| one program in the launcher | `config/setups.tsv` names the engine of each model; `scripts/engines/<name>.sh` starts it |

`kernels_unchanged_<engine>` compares machine code and constants, not file names. It says "unavailable" when the compiler is another one than the recorded one.

## Gemma 4: the file

`unsloth/gemma-4-26B-A4B-it-qat-GGUF`, UD-Q4_K_XL, revision 7b92b5b (2026-07-17, the newest on 2026-12-28), 14.25 GB. These are Google's quantization-aware weights, and all 266 matrices are Q4_0, so one format is enough. Unsloth reports the same top token as the original at 85.6% of positions, against 70.2% for a naive Q4_0 of the same weights (their numbers, not checked here).

Others that were looked at: ISTA-DASLab has no Gemma 4. RoundRobin237 has an abliterated GSQ-RCO version. Google's own QAT Q4_0 is 14.44 GB, Unsloth's UD-IQ4_XS without QAT 13.60 GB. The abliterated file that was already on the disk (16.80 GB) is larger and mixes formats.

**Strata does not support Gemma 4** (checked up to 0.2.44), so its baseline in step 4 would be llama.cpp.

## Gemma 4: the gates

Step 1, `model_gate.py fit` at 128K: 2.19 GB per token, limit 285 tokens/s, 88% of the experts fit in VRAM beside the cache. GO.

Step 2:

| Check | Result |
|---|---|
| Tokenizer against llama.cpp | 4,448,256 records (every code point) and 300,000 random ones, with and without special tokens: identical |
| Prompts against llama.cpp, 10,000 random conversations | no unexplained difference. 373 are refused by us only: tool-call arguments that are not an object, for which llama.cpp silently writes `{}`. 663 differ in how a float is written |
| The same with nested tool schemas, another 10,000 | 2,389 differ from llama.cpp and all 2,389 equal Jinja2 (`compare_jinja.py`): llama.cpp sorts keys case-sensitively and prints 1e-07 as 0.0 |
| Logits on conversations, 2,555 positions, context 1024 | llama.cpp HIP: mean KLD 0.004350, same top token 98.513%. Vulkan: 0.003886, 98.474% |
| Logits on plain text, 4,092 positions, context 2048 | ours against llama.cpp HIP: mean KLD 0.069874, same top token 84.115%. llama.cpp Vulkan against HIP: 0.071816, 83.529%. HIP without against with flash attention: 0.090906, 81.745% |
| GPU tests | batches of 1, 5 and 32 give the same logits, going back equals a fresh start, the server backend reuses a prefix and stops |
| Server, context 16384 | 9 prompts with and without thinking, tool call and follow-up, Anthropic endpoint: all replies made sense |

The server log showed 60 to 62 tokens/s in those requests. That is not a benchmark, and the engine is not meant to be fast yet.

After these comparisons, and after a review, the engine became stricter: it now refuses a tool result that does not follow its call (the template drops it without a word) and unknown roles. About half of the random conversations contain such a result, so the fuzz now reports them as "refused by us only".

The gates for conversations (mean KLD at most 0.01, same top token at least 98%) were set after these numbers were known. They are a proposal from one model, to be checked against the next one.

## Reserving VRAM for the display compositor

A full GPU test exhausted the compositor’s VRAM and ended the desktop session. The engine relies on `hipMemGetInfo`, which misses other programs’ allocations. The tests used to reserve only 512 MiB. They now follow `maavo start` and leave at least 5120 MiB free (`tests/gpu_room.h`). Set `--cache-reserve` when running `maavo-run` or `maavo-long` manually in cache mode.

## Qwen4 before and after

`server_bench.py`, main (dfe0ed0) as A against this branch as B, order A B B A in one lock hold without swap, monitors settings (52 workgroups, 5120 MiB reserve), greedy, 9 short prompts and 2 long ones, 1 warm-up and 3 counted runs each. Medians in tokens/s:

| | A | B | B | A |
|---|---|---|---|---|
| decode, slowest short prompt (chat-2) | 129.5 | 129.2 | 128.7 | 129.0 |
| decode, fastest short prompt (math-3) | 171.6 | 171.4 | 171.4 | 171.5 |
| decode, 4K prompt | 126.5 | 125.4 | 125.4 | 125.6 |
| decode, 16K prompt | 120.6 | 118.5 | 120.1 | 120.2 |
| prefill, 4K prompt | 3434.5 | 3422.5 | 3446.3 | 3416.7 |
| prefill, 16K prompt | 3554.0 | 3627.7 | 3772.5 | 3765.9 |

Decode over the 11 prompts: B is -0.14% [-0.37, +0.10] against A. All 44 requests gave the same text in all four runs.

Against Strata: the same tool sent the same prompts to Strata on 2026-12-11 (`m0.1_baselines.md`, section 4). It decoded 92.6 to 125.0 tokens/s on the short prompts, 89.6 at 4K and 86.1 at 16K, and read 1411.4 and 1549.8 tokens/s. maavo is faster in each of these 11 cases now. That is not a verdict on today's Strata: its version has moved on, and the two did not run in turns.

## Tests

All 9 CPU tests pass on the final tree. The 18 GPU entries (the full tier, `gpu_scheduler` and `gpu_gated_sessions`) ran in several lock holds; after that only a GPU test file, the benchmark script and docs changed:

- 16 passed as ctest entries.
- `gpu_prefill` failed once in `prefill_short_lend_exact`, because the new room for the desktop left its engine too little cache after the other subtests. Alone it passes with 2048 and with 5120 MiB of room, and it now says when the cache is too small.
- `gpu_spec_sampling` needs longer than one lock hold of 15 minutes (341, 406 and 278 s for its parts). Run in two holds, all its subtests pass.
- A first round had timeouts in four entries. Other programs used much RAM then and pages were swapped out; without swap (`RUNBOOK_tests.md`) the entries finished.

The launcher started Gemma 4 and then Qwen4 from this branch, and both answered. Plain completions (`/v1/completions`) of Gemma 4 fall into repetition on two of three prompts; llama.cpp does so on the same prompts, with other words. It is a chat model: use the chat endpoints.

## Not done, not measured

- Steps 3 and 4 for Gemma 4: no expert cache, drafting, fast prefill or images. Contexts above 32768 were not run.
- maavo against today's Strata, in turns. 0.2.28 is installed, the newest is 0.2.44.
- Bandwidth in `model_gate.py`: 624 GB/s is the rated value of the card, 28.7 GB/s from RAM was measured (`task_m0.2_report.md`).
- Releases still contain only the Qwen4 programs.

## Sources

Looked up on 2026-12-28: the Hugging Face pages of the files named here and in the runbook; the repository and releases of Niko1221/Strata.
