# RUNBOOK: an engine for a new model

maavo has one engine per model, not one engine for all models. Everything that decides the speed of a model may be written for that model alone; the rest is shared. The aim is the speed of Qwen4 for each model that is worth it, not a long list of models.

| Shared | Belongs to the engine, `src/models/<name>/` |
|---|---|
| web API, sessions, dashboard, launcher | its server program `maavo-server-<name>` (`main.cpp`, `backend.*`) |
| GGUF reader, block formats, the matrix kernels per format (`src/kernels/hip/`) | model math, order of the layers, decode and prefill kernels |
| GPU memory tools, kernel loader, sampling | expert cache, drafting, key/value cache, tuning |
| test and benchmark tools | tokenizer, chat format, tool calls |

A new engine may copy shared or Qwen4 code and change the copy. Changing the shared code is also allowed, but then the check `kernels_unchanged_qwen4` must stay green, or Qwen4 must pass its own tests again ("Keeping a kernel change" in `RUNBOOK_tests.md`).

Each step below ends with a gate. Do not start the next step before it passes; report the measurements when one fails.

## 1. Is it worth it?

1. Choose the file. Compare what is published for the model (Unsloth, ISTA-DASLab, RoundRobin237, the maker's own QAT files) by quality per GB and by matrix formats: few formats, ideally ones with a kernel in `src/kernels/hip/`, save work. Check that it is the newest revision, and write that revision down. Ask before a download of more than a few GB.
2. Find the baseline: **Strata, when it supports the model; else llama.cpp**. Pin the baseline version for comparisons.
3. Run the gate, then again with the measured speed of the baseline:

```
scripts/tools/model_gate.py fit MODEL.gguf [--ctx 131072] [--baseline TOK_S]
```

It prints what is read per token, what fits in VRAM and in RAM, and the fastest plain decode that the memory allows. A model of an unusual design needs `--kv-mib`: the tool says so instead of guessing. **GO** means: it fits, and at the efficiency of the Qwen4 engine it can beat the baseline with a normal gain from drafting. It is a limit, not a forecast.

## 2. Correct

`scripts/tools/new_engine.sh inkling2 "Inkling 2"` makes a copy of the small Gemma 4 engine under the new name. It builds and passes its CPU tests at once, still as Gemma. Replace part by part, in this order; each part has its own comparison with llama.cpp:

| Part | Comparison | Passes when |
|---|---|---|
| `config.*` | the metadata of `maavo-inspect MODEL.gguf` | anything the engine cannot run is refused with the reason |
| `tokenizer.*` | `scripts/tokenizer/run_fuzz.sh` | all records identical |
| `chat_format.*` | `scripts/tokenizer/run_chat_fuzz.sh` without and with `SCHEMAS=1`, then `compare_jinja.py` for what differs | every difference is explained: we equal Jinja2, or we refuse the request |
| `engine.*`, `kernels/` | `maavo-<name>-check`, below | the gate |
| `backend.*`, `main.cpp` | the GPU tests, and real requests: with and without thinking, tool call and answer, both APIs | the replies make sense |

The two fuzz scripts take `MODEL=`, `TOOL=build/maavo-<name>-check` and `HARNESS=` (built by `scripts/tokenizer/build_ref_harness.sh`). Record new fixtures in `tests/fixtures/<name>/` from their output.

The logits, with `P` a build of `llama-perplexity` and all layers on the GPU:

```
maavo-X-check -m M --chat-jsonl conversations.jsonl       | xxd -r -p > chat.txt    # real conversations with replies of the model
maavo-X-check -m M --write-kl-base chat.kld --text chat.txt --ctx 1024
P -m M -c 1024 --kl-divergence --kl-divergence-base chat.kld > chat_hip.log        # and the same with the Vulkan build
P -m M -c 2048 -f bench/corpus/parity_all.txt --kl-divergence-base raw.kld         # the other direction, on plain text
maavo-X-check -m M --kl-base raw.kld --chunks 4 > raw_ours.log
P(Vulkan) -m M -c 2048 --chunks 4 --kl-divergence --kl-divergence-base raw.kld > raw_vulkan.log
scripts/tools/model_gate.py correct --chat chat_hip.log chat_vulkan.log --raw raw_ours.log --yardstick raw_vulkan.log
```

**Gate:** on conversations a mean KLD of at most 0.01 and the same top token at 98% of the positions; on plain text not further from llama.cpp than two backends of llama.cpp are from each other. (Instruct models are unsure on plain text, so small rounding differences look large there.)

Then connect it:

- a line in `config/setups.tsv` with the engine in column 6 and `hidden` in column 7: `maavo start --model NAME` works, the menus and `maavo models` leave it out (`maavo models --all` shows it);
- `scripts/engines/<name>.sh`, which the launcher calls with `PROGRAM --model F --model-id ID --profile MODE --vram-reserve MIB`. `--vram-reserve` is the VRAM to leave to others.

## 3. Fast

There is no recipe, but Qwen4 shows what paid off. Its reports are in `docs/reports/`; read `docs/STATUS.md` first, also for what did not work.

1. Measure the plain decode speed and where the time goes, before changing anything.
2. One persistent decode kernel instead of a launch per operation, with formats and sizes fixed at compile time. A kernel boundary costs about 19 µs.
3. An expert cache in VRAM with a profile of which experts are used, and the rest pinned in RAM.
4. Drafting: the model's own MTP layers or a published drafter (DFlash, EAGLE). Verify with a window kernel.
5. Batched prefill, exact prefix reuse, and a context of 128K where the model supports it.

Every step keeps the output exact against the slow version of step 2, which is the reference from now on: keep its tests. Once the kernels are tuned, record them with `scripts/tools/kernel_fingerprint.py update BUILD <name>`; from then on a change of another engine cannot alter them unnoticed.

## 4. Done

Same file, same requests, both servers on this PC, in turns (ours, baseline, baseline, ours):

```
scripts/bench/server_bench.py OUT_DIR --url http://127.0.0.1:PORT --label NAME      # for Strata without --url
scripts/tools/model_gate.py fast --ours A1 A2 --baseline B1 B2 --plain TOK_S --limit TOK_S
```

`--plain` is our decode speed without drafting, `--limit` the first limit that `fit` printed. **Gate:** in every case our slowest run is faster than the baseline's fastest, in decode and in prefill, and plain decode reaches at least the share of its limit that Qwen4 reaches (106 of 235 tokens/s).

Then: the quality gate of step 2 again with the fast kernels, `ctest -L full`, remove `hidden` from `config/setups.tsv`, add the program and the setup to `scripts/release/` if it should be in releases, a report in `docs/reports/`, and the numbers in `docs/STATUS.md`.

## Candidates

Models that Strata supports, by the size of the published files; looked up on 2026-12-28, nothing was downloaded or run. Run `fit` before believing the first column.

| Fit on this PC | Model | Files |
|---|---|---|
| likely | Inkling-2-Mini | GSQ-RCO 8.98 to 11.43 GB; SQ-10/15/20 10.47/14.35/19.37 GB; UD-Q4_K_XL 17.63 GB; DFlash2 drafter |
| likely | Muse-Glimmer 1.5 30B | GSQ-RCO 10.99 to 13.44 GB; DFlash drafter |
| likely | Qwen3.6-35B-A3B, Ornith-1.5-35B-A3B | 22.9 GB, 21.7 GB |
| tight | Qwen3.8-Flash-Next Coder | 29.61 GB, plus a table of 28.80 GB on the SSD |
| tight | NemoChonk Nano 95B-A7B | 28.14 to 39.97 GB |
| no | DeepSeek-V4.1-Flash, Hy4-Flash, Ling 3.2 Air, Qwen3.8-Flash-Next | 43 GB of RAM or more |

Strata does not support Gemma 4. Its engine here stopped after step 2 on purpose: it tested this procedure (`docs/reports/multi_model.md`).
