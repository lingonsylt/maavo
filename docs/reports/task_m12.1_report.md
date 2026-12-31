# M12.1: the abliterated AD-IQ4_XS file in the engine and the server

2026-12-22. File: `~/ai/models/gguf/qwen4-uncensored/Qwen4-35B-A3B-Uncensored-AD-IQ4_XS.gguf` ("AD" below; "UD" is the regular UD-IQ4_XS). Base: main 2fa33a7. Logs: `bench/results/m12.1/` (git-ignored, in the task's worktree).

## Result

- AD runs in the engine and in maavo-server, fully pinned. No partial pinning was needed or built.
- KL gate against maavo-ref on the same file, 10 chunks: **mean KLD 0.014032, top-1 97.303 %** (gate: at most 0.021615, at least 96.590 %).
- UD is unchanged: all 26 code objects of main have the same `.text` and `.rodata`, greedy ids and per-position KLD are identical, and no speed difference was found.
- One bug of this task was found by the parity run and fixed (see "The bug").

## Start command

```
scripts/serve.sh build_release \
    --model "$HOME/ai/models/gguf/qwen4-uncensored/Qwen4-35B-A3B-Uncensored-AD-IQ4_XS.gguf" \
    --model-id qwen4-35b-a3b-uncensored \
    --cache-reserve 5120 --wgs 52 --park-mib 2048
```

- That is the desktop setting. Without monitors: `--cache-reserve 512 --wgs 60 --park-mib 4096`.
- `scripts/serve.sh` passes its own `--model` and `--model-id` first; the last value wins. So a process list shows both paths, and a tool that reads the command line must take the last one.
- `scripts/maavo.sh` has no model choice and was not changed.
- Only one of the two models fits in RAM at a time. Stop one server before starting the other.
- See "What was run" for the check of both lines.

## The file against UD

One shard, 35,430,220,064 bytes, 912 tensors with the same names and shapes as UD. The MTP block (block 40) and the engram table are in the same file.

| Bytes | AD | UD |
|---|---:|---:|
| Routed experts, layers 0-39 | 18,622,709,760 | 17,448,304,640 |
| Routed experts, MTP block | 855,638,016 | 553,648,128 |
| Dense tensors | 2,540,704,256 | 2,113,450,496 |
| Token embedding | 540,344,320 | 349,634,560 |
| MTP dense | 59,530,240 | 40,238,080 |
| Engram table | 12,800,286,720 | 11,520,258,048 |

| Tensor | UD | AD | Path before this task |
|---|---|---|---|
| Engram table | IQ4_NL | Q4_1 | none, neither CPU nor GPU |
| PLE key, value | BF16 | Q8_0 | none on the GPU |
| PLE conv1d | F16 | BF16 | loader refused it |
| MTP block experts | Q5_K | Q8_0 | no MTP kernel |
| Experts of layers 0-2, 33-39 | IQ4_XS, IQ4_XS, Q4_K | Q5_K | kernels existed; batched prefill refused two record sizes in one file |
| Output, embedding, attn_qkv_gate, hc up | Q5_K, Q6_K | Q8_0 | existed |

There is no unknown type. Layers 3-32 have the expert types of UD.

## Memory

The engine refuses to open below pinned + 4096 MiB.

| | Pinned | Refusal limit |
|---|---:|---:|
| AD with the separate MTP file (default) | 18,192 MiB | 22,288 MiB |
| AD with its own MTP block | 18,576 MiB | 22,672 MiB |
| UD with the separate MTP file | 17,072 MiB | 21,168 MiB |

- MemAvailable before pinning was 27,893 to 28,688 MiB in the server runs. Tonight's machine had few other programs open. M7.11 measured 23,245 to 23,654 MiB on an ordinary idle desktop: that still fits, with 957 to 1,366 MiB to spare (default MTP file).
- After five requests, one with 13,348 prompt tokens, MemAvailable was 8,912,132 kB (desktop setting).
- VRAM in use in the desktop setting: 11,501 MiB. 105 expert slots per layer.
- The engram table (12,207 MiB) stays in the file mapping, as for UD.

## What was built

- **CPU:** Q4_1 dequantizer, with fixtures from gguf-py.
- **Loader:** BF16 vectors. `src/engine/file_variant.h` picks the paths from the tensor types and throws for every type or mix without a kernel.
- **GPU:** five new code objects: `decode_window_var`, `decode_window_spec_var`, `decode_window_ms_var`, `decode_mtp_q8`, `engram_var`. They load only for files that need them.
- **Batched prefill:** the staging area accepts a different expert record size per layer. Main's single buffer of 192 experts (M6.13b) is kept.
- **Single file:** with `--keep-engram-cache`, the page cache is dropped around the engram table instead of per shard. Not tested.

Two side effects on other files:

- `--concurrent` with UD-IQ3_XXS now stops with an error. Before, it loaded a kernel without a path for that file's experts.
- Batched prefill staging no longer refuses files with mixed record sizes, such as UD-IQ2_XXS. Not tested with that file.

## The bug

The first parity run gave NaN on part of the positions in batched prefill. The scratch for engram rows had UD's row size (72 bytes) written into it; AD rows have 80. The last tenth of a full 4096-token chunk was overwritten. Short prompts never showed it.

`variant_prefill_full_chunk_ad` now covers it with a full 2048-token chunk. With the bug put back, the test fails (19,865,600 non-finite logits).

`maavo-run --kl-base` ended with exit code 0 in spite of the NaN. `m121_ad.sh` now checks for it; `maavo-run` itself was not changed.

## Parity

maavo-ref wrote the reference logits of AD for the ten 4096-token chunks of the UD gate, in two halves.

| 20,470 positions | Mean KLD | Top-1 |
|---|---:|---:|
| AD, batched prefill | 0.014032 | 97.303 % |
| AD, token by token | 0.011407 | 97.572 % |
| UD, batched prefill, this build | 0.012239 | 97.606 % |

- The second half alone is at 0.024794 / 95.633 %. Chunks 6 and 7 cause it (0.045033 and 0.043918). They are the hardest for UD as well (0.034315 and 0.036227).
- The token-by-token run of the first half was made before the move to main; the kernels are the same.
- Per operation, 21 tokens: worst logits rel-rms 0.0003, argmax equal 21 of 21.
- This compares the engine with the CPU reference on the same file. It says nothing about the quality of the abliterated model.

## MTP block

The server's lookup rule is unchanged: it uses the separate Unsloth Q4_K file, and `--no-mtp-file` uses the block in the model file.

AD carries the older MTP block: its ten small F32 tensors are bit-identical to UD's own block. The separate file drafts better on the AD trunk too. Fixed k = 3, 256 tokens, one run per prompt:

| Tokens per round | Separate file | Own block |
|---|---:|---:|
| chat_1 | 2.629 | 2.198 |
| code_1 | 2.576 | 2.277 |
| math_1 | 3.312 | 2.772 |

Speculative output equalled plain greedy output in all six cases, for k = 1, 2, 3 and adaptive.

## Expert profile

`bench/results/m2.3/expert_profile_iq4xs.bin` was measured on UD. It only chooses which experts are in VRAM at start; the cache then follows the actual use. It is used for AD because no AD profile exists. No AD profile was measured, so whether one would help is unknown.

## UD against main

A is main's `build_release`, B is this build. Order A B B A in one lock hold, load average 1.86 to 1.89 at the start of each run. At the end of one B run it was 3.35.

| Tokens/s, mean of 2 runs | A | B |
|---|---:|---:|
| Plain decode, chat / code / math | 106.105 / 105.270 / 107.020 | 106.230 / 105.415 / 107.030 |
| Speculative, chat / code / math | 152.905 / 136.900 / 187.435 | 152.915 / 136.805 / 187.240 |
| Prefill, 4,096 tokens | 4738.1 | 4736.6 |
| Prefill, 16,384 tokens | 4588.95 | 4587.25 |

An earlier batch of eight runs is not counted: four of them started above load 3. It is kept in `ab_first/`. Script: `scripts/bench/m121_ab.sh`.

## What was run

- **Full ctest on the merged build:** `ctest -N` lists main's 22 tests plus `gpu_variant`. All 23 passed, but not all at the first try:
  - `gpu_window` failed because the UD expert profile was missing in this worktree. It passed after copying the file.
  - `gpu_vision` and `gpu_backend` skipped themselves, which they do when the GPU is in use. They passed when repeated.
  - `dashboard` failed once and passed three times after that. `dash_metrics_refuses_web_pages` looks for "403" anywhere in the reply, and the reply contains running times, so this is probably chance. It failed 1 of 60 further runs in this build and 0 of 60 in main's. The test and the code it covers are the same as in main.
- **Server, AD:** default MTP file, `--no-mtp-file`, and `--concurrent 2`. Same text in all three for five prompts. Prompts sent two at a time gave the same text as alone.
- **Start command:** both lines above ran through `scripts/serve.sh` with `build_m121` and port 18081, three prompts each. Desktop: 105 expert slots per layer, 11,498 MiB of VRAM in use. No monitors: 170 slots, 16,106 MiB (tested with the monitors' own use of 304 MiB present).

## Not done, open

- No speed table for AD against files of equal size (M12's exit criterion). The AD speeds in the logs come from single runs, some at high load, and are not results.
- No context beyond 13,348 prompt tokens was tried with AD, and no needle test.
- No AD expert profile, and no quality test of the model.
- `docs/RUNBOOK_server.md` and the dashboard's model list were not changed.
- Two lapses in shared use of the GPU:
  - One `gpu_backend` run between 08:05 and 08:07 was started without `scripts/gpu_run.sh`. Measurements by other agents in those minutes may be affected.
  - The speculative runs before 04:00 left a high load average behind, probably the reason the first M9.17 grid A/B started at 8.27. Later steps waited for the load to drop before releasing the lock.
- `bench/results/m12.1/oracle_ad_0.kld` and `oracle_ad_1.kld` take about 5 GB each. Delete them when no more parity runs are planned.
- Main has since moved to 127083e (server images). The patch applies to it cleanly; that combination was not built or tested.

## Added: speed against the regular file

Both files on `maavo-server` in the desktop setting, greedy, no thinking, 11 prompts with up to 400 tokens, order A B B A in one lock hold, build of commit 56c7383. The two runs of a prompt are averaged first; 95 % t interval over prompts.

| | Regular | Abliterated |
|---|---:|---:|
| Decode, mean of 11 prompts | 115.105 tok/s | 105.758 tok/s |
| Prefill, 13,348 tokens | 3,661.4 tok/s | 3,507.1 tok/s |
| Prefill, 13,343 tokens | 3,741.3 tok/s | 3,574.6 tok/s |

- Decode difference: **-7.97 % [-11.98, -3.96]**; single prompts from -20.55 to +3.37 %.
- The first pass ended at a load average of 3.18, above the limit of 3. Without it: -7.94 % [-11.94, -3.94].
- The models write different texts, so the number of accepted draft tokens differs as well.
- To repeat: `scripts/gpu_run.sh scripts/bench/m121_models.sh DIR`, then `python3 scripts/bench/m121_models.py DIR`.
