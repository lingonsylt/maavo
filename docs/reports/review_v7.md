# Review r7: V7, draft vocabulary and request rows (2026-12-24)

Reviewed: the three patches in V7/ on 854ce9c. I did not write the change. Everything below is in `bench/results/vp26/r7/`.

## Verdict

| part | verdict |
|---|---|
| Request rows (`--mtp-request-rows 2048`) | **Accept.** No correctness defect found. Small fixes: F3, F4, F6 |
| Static list `prior10` | **Accept as the candidate, off by default.** It becomes the default only if your old-list against prior10 + rows batch passes. Fix F1 first if you can: it changes the list |
| Static list `mix` | **Do not make it the default** (F2). Usable only as a fallback |
| `--mtp-quant-emb` | **Accept as an untimed switch, off by default.** No reason yet to turn it on |

## Claims

1. **Exactness: holds.** By reading the code and by a new GPU test (below).
2. **Headline numbers: reproduced** with my own script (`stats.py`, `stats.log`).
3. **Off by default: holds for output and drafts.** Two small differences remain when it is off: F3 and the kernel object itself. `decode_mtp` is compiled from changed source, with the new branches in it.
   With the switch off and sampled at fixed k = 3 (seeds 6 and 7, 256 tokens), the patched build and `bin_head` give the same counts: 111 rounds, accepted 89/111, 40/89, 15/40.

## Findings

### F1, medium: no list has a row for the control tokens every agent reply uses
`scripts/bench/draft_vocab_rank.py:56` tokenizes with `--no-parse-special`, so `</think>` (248069), `<tool_call>` (248058), `</tool_call>` (248059) and `<|im_end|>` (248046) can never be ranked. The old list lacks them too, so this is no regression.
They are a large part of what the new lists still miss (`special.py`, `special.log`), as a share of reply tokens without a row:

| list | oracle sessions, no rows / 2048 rows | set Z, no rows / 2048 rows |
|---|---|---|
| old | 8.37 / 3.09% | 8.23 / 3.33% |
| mix | 3.32 / 0.91% (control tokens 1.48 / 0.09) | 3.12 / 1.29% (1.08 / 0.10) |
| prior10 | 3.84 / 1.13% (1.48 / 0.09) | 3.47 / 1.41% (1.08 / 0.10) |
| prior10 + 5 control tokens | 2.36 / 1.04% | 2.39 / 1.31% |

- Consequence: part of the gain credited to request rows (S -> D, N -> E) is only these tokens, which occur in the prompt. The report does not say this. I did not measure how large that part is in time.
- Suggestion: put these four and `<think>` (248068) at the front of the list. With request rows on, the extra coverage is about 0.1 points, mostly in requests whose prompt has no tool call yet.
- Also from the table: the **old list + 2048 rows** misses about as little as `mix` alone. That arm was never timed. It is the natural fallback if prior10 fails, because it keeps the old list's words.

### F2, medium: `mix` drops tokens the old list guaranteed
`mix` has no row for 57 of the 256 single-byte tokens (ids 0 to 255) and for 1,573 of the first 8,000 ids. The old list and `prior10` have all of them. This matches the measured loss on the math prompts (+5.29% [+1.73, +8.84] headless in the report).
All three lists: 32,768 entries, no duplicates, no id outside 0..248319, no control tokens (`lists.py`).

### F3, low: telemetry changes when the switch is off, and can be stale when it is on
`src/server/engine_backend.cpp:670`: the three `dec_draft_rows_*` fields are written for every speculative request, also with the switch off (as 0), to the log line and to the reply's timing object.
With the switch on, a request that ends at its first token never reaches `mtp_request_rows`, so it reports the previous request's values. The concurrent scheduler does not report them at all.

### F4, low: the switches are ignored silently with the full draft head
With `--mtp-vocab 0` (or at least the vocabulary size), `--mtp-request-rows` and `--mtp-quant-emb` do nothing and say nothing; not even a negative value is refused (the check at `src/engine/engine.cpp:2339` is inside the reduced-head branch). The project rule is "no silent fallbacks".

### F5, low: test and report gaps
- The author's distribution test uses one 9-token prompt, so the rows change at most once. It does not exercise moving rows. My test does, by comparing tokens.
- `spec_request_rows` compares quantized and F32 embedding rows by round and acceptance counts, not by values. "The same F32 bits" is supported by reading the code, not by a test. It cannot affect the output either way.
- The report estimates that quant-emb saves "about 2.5 expert slots per layer". From the log (12,337 MiB for 185 slots x 41 layers) one slot per layer costs 66.7 MiB, so 212 MiB is about 3.2.

### F6, nit: comments that are no longer true with request rows
Rows are now two sorted runs, not one ascending list: `src/engine/sampler.h:19`, `src/kernels/hip/mtp_params.h:26`, and "lowest row on ties is lowest token id" at `src/engine/engine.cpp:2327`. This affects which token is drafted on a tie, never the output.

## Your objections

- **Can a verify use other rows than its draft?** I found no way.
  - `decode()` changes rows once, before its first draft (`src/engine/spec.cpp:176`). Draft and verify are in the same loop iteration, and nothing else in the engine changes rows.
  - `idmap`, the device `inv`, the head and the embedding rows change in one kernel on the same stream, and the host copies change after a stream sync. The q state holds row indices and is used only by the verify of the same round.
  - Park, spill and restore carry no rows; they are recomputed from the prompt on resume. Parallel decodes share one engine and run in turn; the shared multi-session pass does not draft.
  - Images: image ids are below -1 and are skipped.
- **A verify with 0 drafts** cannot happen today: `GpuSampler::verify` refuses k < 1, and a round with k = 0 samples directly. The exemption at `src/engine/engine.cpp:2932` is therefore untested. Retest it with V1's gate.
- **Same token in another row after a different history?** Not possible for the same prompt and list. The row set is a function of both and is sorted by id, so the same request and seed give the same draws. For a different prompt the token may sit in another row and the draw may differ. That is still exact, because q is read through the same maps.
- **Privacy.** Lists, .md files, scripts and report hold token ids, public system paths and aggregate counts. I found no names, home paths or text. The 1,581 reply files are all benchmark replays under `bench/results`. The ranking order leaks at most that a common token occurred.
- **Were the held-out sessions unseen?** For public projects, yes: I rebuilt the file selection of X, Y and Z, and no file, also not by content, is in the ranking set (`leak.py`).
  - Not for the two sessions on this repository, because the stored replies are about it. Without them A -> D is -5.92 / -4.76% (monitors) and -5.82 / -5.56% (headless), all intervals below zero (`nomaavo.log`). The gain does not depend on them.
  - Other files of the same projects were used for ranking, so an unrelated project may gain less.
- **Memory.** No extra VRAM for the tables; 16 MiB of pinned host memory. The logs of set X show the same slot count in all arms (119 and 185); the MTP VRAM is equal in the arms I compared (headless X, S and D: 352 MiB).
- **Time per request.** 1.35 to 1.60 ms on average per session run (maximum 2.92 over the five runs), 0.65 ms on short prompts. On the 20 prompts N -> E is -0.36% [-0.94, +0.23], so no loss was shown there. This is host time; the GPU copy is not in it, but it is in the decode time.

## Recomputed numbers

ms per token, mean over 8 sessions, 95% t interval. Same text in all 24 turns of each pair.

| | monitors X | monitors Y | headless X | headless Y |
|---|---|---|---|---|
| A -> S | -3.86 [-5.36, -2.37] | -3.13 [-4.28, -1.99] | -3.23 [-5.44, -1.01] (S started at load 3.26) | -2.82 [-5.30, -0.34] |
| S -> D | -2.09 [-3.41, -0.77] | -1.97 [-3.36, -0.58] | -3.41 [-5.99, -0.82] (same) | -2.84 [-4.22, -1.45] |
| A -> D | -5.88 [-7.32, -4.45] | -5.05 [-6.40, -3.70] | -6.55 [-9.21, -3.90] | -5.58 [-8.25, -2.91] |

- Set Z: N -> E -2.53 [-4.47, -0.58], valid. Tokens per round, which load does not affect: A -> N +6.03% [-0.86, +12.93], A -> E +12.36% [+5.69, +19.04].
- All values I compared agree with the report. "Monitors" means the monitors settings.
- S ran on `bin_head` and D on the new build, so S -> D includes any cost of the new build.

## What I ran on the GPU

One job of 116 s through `gpu_run.sh` (`job.sh`, `job.log`), linked against the author's final libraries after checking that their `src/` and `tests/` equal the patches.

1. `r7_rows_test.cpp`: IQ4_XS, V = 32,768, prior10, 2048 rows. Passed.
   - Two sampled requests (T = 1, top_k 20, top_p 0.95, k = 3) with 1,569 differing rows, stopped 14 times in the middle of their replies and parked in RAM in between: same tokens and same acceptance counts as uninterrupted.
   - Rows changed between draft and verify: `spec_verify` throws.
   - A request after a cancelled one: as its reference.
   - Five replies that end by themselves, k = 1 to 3: tokens, stop reason and end position as plain decoding. `<|im_end|>` now has a row and was drafted and accepted, which the old list never allowed.
2. `quick_spec_end_state` and `quick_spec_exact` with 1024 request rows: passed.
3. The switch-off comparison under claim 3.

## Not checked

- prior10 + rows against the old list in a valid timing batch, and any timing at T = 1.
- Speed with the switch off against `bin_head`. The run in item 3 is not a timing batch.
- My mid-reply test through the disk spill or with images. The author's spill, image and scheduler tests passed with 1,024 rows; I read those logs and did not repeat them.
- `--concurrent` with 2,048 rows, and the patches stacked on 2d6b4b7.
