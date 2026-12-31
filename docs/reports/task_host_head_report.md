# The output matrix stays in host memory (2026-12-31)

With an expert cache, every megabyte of VRAM that is not a dense weight holds an expert, and an expert that is not there costs a trip over PCIe. The output matrix was the second largest dense weight (398 MiB, abliterated 515), and since the screened head (`task_screened_head_report.md`) a pass reads only a few hundred of its 248,320 rows. So it now lies in pinned host memory, next to the experts, and a pass fetches the rows it needs over PCIe. What makes that possible is a second look at the candidates with a third bit per weight, which leaves so few of them that the fetches hardly take time.

Regular model, monitors settings, this machine only. Raw data: `bench/results/hotpath/` (`rt/hh`, `rt/hhp`, `pab/hh`, study in `hs/`).

## Result

| | before | after |
|---|---|---|
| expert slots per layer at open, regular / abliterated | 125 / 90 | 131 / 96 |
| pinned host memory, MiB, regular / abliterated | 17072 / 18576 | 17514 / 19159 |
| VRAM in use at the peak of a run, MiB (the engine keeps 5120 free) | 11537 | 11532 |

Whole sampled rounds, 4 prompts of 38K tokens, 300 tokens each, order A B B A in one lock hold, 8 pairs of runs, all replies token for token the same:

- A round after the first eight: 7.622 ms before, **-0.119 ms [-0.165, -0.073], -1.56% [-2.17, -0.95]**.
- Decode time of a reply: -1.29% [-1.80, -0.77].
- Experts that a round misses, by prompt: 19.8 → 17.6, 31.6 → 28.4, 23.6 → 21.2, 42.6 → 38.0.

Times of the phases with a profiled launch (100 tokens per prompt, mean of two runs each, µs per pass): best rows 21.6 → 26.7, experts 4342.6 → 4155.0, all phases 8135.5 → 7958.0.

Prefill behind 30,000 tokens, median of 7 runs, two pairs each:

| new tokens | before, ms | after, ms | pairs |
|---|---|---|---|
| 40 | 66.0 | 62.0 | -7.50%, -4.60% |
| 200 | 119.0 | 109.0 | -11.02%, -5.71% |
| 600 | 218.0 | 206.4 | -5.80%, -4.79% |
| 1500 | 329.4 | 321.5 | -2.22%, -2.58% |

From an empty sequence nothing changes: 8192 tokens +0.03% [-0.81, +0.86], 36864 tokens -0.10% [-0.82, +0.62].

Replies with other samplers, one prompt, 400 tokens, two runs per build and place (tokens/s): with a repeat penalty 237.4, 237.6 → 257.0, 255.7; without a top-k 258.1, 257.4 → 256.7, 256.0. One sampled reply of the abliterated model: 213.3 → 218.1.

## How it works

- **Third bit** (`head_sketch.*`, `PGlobalW::fine`). One more bit per weight, 62.5 MiB. With the two bits of the sketch it halves the error of an estimate: 0.206 instead of 0.419 of the root mean square weight.
- **Second look** (`Look` in `decode_head.h`). The sketch leaves the rows whose bound reaches the floor, a value that the 20 best logits reach at least. These get a better estimate and a tighter bound, and only those that still reach the floor are computed. Everything else keeps its new bound, so that no other row of the logits is above the floor.
- **Rows that are in VRAM anyway.** The draft head holds the rows of 32,768 frequent tokens. The kernel takes those from there (`PGlobalW::held`), and the rest from host memory.
- **The floor.** It comes from the exact logits of the rows with the best estimates, 8 per workgroup. Of those that are not in VRAM only the best of a workgroup is fetched, which saves most of the trips. The study had a variant that also used lower bounds of the others: its floor was 0.31 below the 20th best logit, against 0.24 with all of them.
- **The token behind a prefill** comes from the same head now, in a window pass without its blocks (`PTokenW::behind`, `Engine::first_token`). Before, the prefill computed all logits and the CPU sampled from them.
- **Penalties.** One that only lowers logits can take at most the tokens of its window out of the best ones. So the head keeps `top_k` + window rows (20 + 64 by default), and such requests use the screened head as well.
- **All logits** are still needed without a top-k, for more than 128 best rows, or for penalties that raise logits or have no window. Over PCIe the whole matrix would take 15 ms per pass. The first such pass borrows six rows of the expert cache for a copy, which stays until the next prefill or the growing KV cache wants the rows (`Engine::Impl::place_matrix`).
- The embeddings of the draft vocabulary (44 MiB) went to host memory too: a chain step reads one row of 1.4 KB.

## Numbers behind the design

Study on 1536 positions of generated text and 1680 of given text, 50 workgroups, top-k 20, half of the positions each (`hs/rows.cpp`, `hs/floor.cpp`):

| rows per position | generated: mean / median / 99% | given: mean / median / 99% |
|---|---|---|
| that the sketch leaves over | 2188 / 969 / 25826 | 10695 / 3971 / 51960 |
| after the second look | 156 / 123 / 747 | 411 / 235 / 2173 |
| of these not in the draft vocabulary | 36 / 19 / 403 | 207 / 62 / 1598 |

**Is the bound safe?** As before it is a statistical one: 7 standard deviations. Over all 10.7 million rows that had a second look in the study, the error was at most 4.87 (standard deviation 0.98, mean -0.38; for the 20 best rows of a position at most 4.49). A row beyond 7 would be left out of the candidates. `MAAVO_HEAD=full` computes all logits.

## Checks

- `window_screened_head`, `window_screened_drafts`, `cache_screened_head`: both heads from the same state, matrix in VRAM and in host memory, passes of 1 to 4 tokens, top-k 1, 20 and 100, with and without penalties: same bits of the best logits, no bound below its logit, same argmax, same draws; the same for the token behind prefills of 1 to 330 tokens, whose draw also equals that of the CPU sampler. New kernel code ran in the emulator first.
- `window_head_sketch` compares the third bit with its definition. `cache_vmm_reset_returns_slots`: the KV cache and a reset take the rows back from under a borrowed copy.
- KL gates: decode kernels 0.006118, top-1 98.3683%; batched prefill 0.012477, 97.5134%, both as before.
- Also passed on this build: all tests `cache_*`, `r2_*` and `spec_request_*`.
- Not run on this commit: the rest of the GPU tests, needles, prefix reuse, `--concurrent` timing, headless settings.

## Tried and dropped

- No second look, matrix in host memory: the rows that the sketch leaves over cost as much as the memory gives.
- The third bit in host memory: the same on average, bad for uncertain positions. A fourth bit: 36 µs of reading for about 4 µs of PCIe.
- A floor from estimates only, without exact logits: far too many rows.
