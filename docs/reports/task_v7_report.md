# Task V7: draft vocabulary that covers agent work

Note at the merge: neither `draft_vocab_mix.i32` nor `draft_vocab_prior10.i32` is in the repository. The review found that `mix` had lost basic tokens and that every list lacked the control tokens. `config/draft_vocab_agent.i32` is `prior10` with five control tokens in front. It was timed after the merge, see section "Timing of the merged list" at the end.

Raw files: `bench/results/vp26/V7/` (V7/ below). Commands, order and failed runs: V7/NOTES.md. Baseline: `bin_head`, built at dd96d02. All timing is greedy, with paired arms in one lock hold.

## 1. Result

| change | verdict |
|---|---|
| **Request rows** (`--mtp-request-rows 2048`) | **Passes.** On top of a new list: -1.97% to -2.84% ms per token on held-out sessions, both modes, intervals exclude zero; no loss on the 12 prompts |
| **A new static list** instead of `draft_vocab_corpus.i32` | **Passes on agent sessions**: -2.82% to -3.86% with `draft_vocab_mix`, but that list makes the 3 math prompts about 5% slower |
| **Which list**: `mix` or `prior10` | **Open.** The deciding run was overloaded, so the rule for `prior10` is not met. I recommend `prior10` as the candidate for the merged build (section 5) |

The hypothesis is right: 7.7% of 423,017 stored reply tokens have no row in the current list, and giving them rows raises the acceptance.
Generated text was identical in every arm pair of every run.

Arms: **A** current list, **S** `mix`, **D** `mix` + 2,048 request rows, **N** `prior10`, **E** `prior10` + 2,048 request rows. A, S and N run on `bin_head`, D and E on the new build.

## 2. Upper bound

Oracle list (all tokens of the held-out sessions, then the current list), V = 32,768, monitors, 8 sessions, 4 turns: **-7.07% [-8.61, -5.53]**, tokens per round 2.360 -> 2.726 (V7/or_m_g). The stop limit was 1.5%.
A ran before B, so the order is not balanced.

## 3. Method

- **Sessions** (`scripts/bench/draft_vocab_replay.py`): agent-style, 3 turns, over llama.cpp, a UI, Python, Lua, shell, man pages, German, Swedish, French and this repository.
  Files are split 7:3 into "fit" and "eval" by a hash of the file name; sessions read eval files only. Sets X, Y and Z have 8 different sessions each. Z has none on this repository.
- **Prompts**: the 12 (`bench/prompts` and three `ml_` prompts of the M5.1 study), and 8 new math and chat prompts written before they were measured (V7/fresh). 384 tokens each.
- **Statistic**: decode ms per generated token and session; mean of the relative changes with a 95% t interval over sessions or prompts. Decode time includes filling the request rows.
- **Load**: a batch part at a one-minute load above 3 does not count. Such cells are marked (!) and not used.

## 4. Measurements

Held-out sessions, `mix` (V7/ab_m_g, V7/ab_h_g; order A S D on X, D S A on Y):

| | monitors X | monitors Y | headless X | headless Y |
|---|---|---|---|---|
| A -> S | -3.86% [-5.36, -2.37] | -3.13% [-4.28, -1.99] | (!) -3.23% [-5.44, -1.01] | -2.82% [-5.30, -0.34] |
| S -> D | -2.09% [-3.41, -0.77] | -1.97% [-3.36, -0.58] | (!) -3.41% [-5.99, -0.82] | -2.84% [-4.22, -1.45] |
| A -> D | -5.88% [-7.32, -4.45] | -5.05% [-6.40, -3.70] | -6.55% [-9.21, -3.90] | -5.58% [-8.25, -2.91] |

ms per token; tokens per round; ms per round:

| | A | S | D |
|---|---|---|---|
| monitors X | 9.0677; 2.327; 21.080 | 8.6425; 2.626; 22.674 | 8.5340; 2.634; 22.445 |
| monitors Y | 9.4284; 2.179; 20.523 | 9.1374; 2.389; 21.811 | 9.0016; 2.402; 21.585 |
| headless X | 7.8594; 2.240; 17.585 | (!) 7.5201; 2.363; 17.753 | 7.3641; 2.480; 18.230 |
| headless Y | 7.9296; 2.367; 18.752 | 7.7289; 2.476; 19.114 | 7.5819; 2.548; 19.283 |

A round gets longer because the controller drafts more when more drafts are accepted.

Prompts:

| | A -> S | A -> D | S -> D | A -> N | A -> E | S -> N |
|---|---|---|---|---|---|---|
| monitors, 12 (first of two orders) | +0.18% [-2.18, +2.53] | -1.10% [-3.23, +1.02] | -1.25% [-2.60, +0.11] | not run | not run | not run |
| headless, 12 | -0.11% [-2.93, +2.72] | -1.74% [-4.16, +0.68] | -1.58% [-3.31, +0.16] | -1.75% [-3.69, +0.19] | -2.27% [-4.33, -0.22] | -1.55% [-3.64, +0.55] |
| headless, 3 math of the 12 | **+5.29% [+1.73, +8.84]** | +0.56% [-7.87, +8.98] | | +0.42% [-4.42, +5.27] | -1.19% [-10.03, +7.66] | -4.59% [-11.94, +2.76] |
| headless, 8 new | +2.13% [-1.45, +5.71] | +1.59% [-2.24, +5.42] | -0.53% [-1.53, +0.46] | +0.52% [-2.49, +3.53] | +0.42% [-2.82, +3.66] | -1.54% [-3.33, +0.26] |
| headless, all 20 | +0.79% [-1.28, +2.85] | -0.41% [-2.44, +1.63] | -1.16% [-2.22, -0.10] | -0.84% [-2.43, +0.74] | -1.20% [-2.91, +0.52] | -1.54% [-2.87, -0.22] |

In monitors mode the 3 math prompts were also slower with `mix`: +4.72% [+2.91, +6.54]. The second order of the monitors run gave the same means within 0.15 points (V7/pr_g/m, V7/pr2_g/h).
Neither new list gives a measurable gain on short math and chat prompts.

New sessions Z, monitors, order A S N E (V7/ab_z/m):

| | change | counts? |
|---|---|---|
| N -> E (request rows on `prior10`) | -2.53% [-4.47, -0.58] | yes |
| A -> N | -4.89% [-11.94, +2.16] | no: A ended at load 3.71 |
| A -> S | -4.58% [-11.76, +2.60] | no: A, and S started at load 3.97 |
| S -> N | -0.31% [-0.86, +0.24] | no: S |
| A -> E | -7.34% [-13.99, -0.70] | no: A |

In A the first turn of one session took 38.43 ms per round, against 22.37 to 24.24 in the other arms. I did not remove it to rescue the comparison.

## 5. Which static list

`mix` ranks tokens on public text of this machine and text the model wrote. It lacks some everyday and mathematical words. The old list had them because it was filled up in token-id order.
`prior10` adds a preference for low ids. Its weight was chosen with the 12 prompts, so only the 8 new prompts and set Z test it independently.

Share of reply tokens without a row, V = 32,768; in brackets with 2,048 of the rows following the request:

| replies | current | `mix` | `prior10` |
|---|---|---|---|
| sessions of the oracle run (8,939 tokens) | 8.37% (3.09%) | 3.32% (0.91%) | 3.84% (1.13%) |
| sessions Z (7,958 tokens) | 8.23% (3.33%) | 3.12% (1.29%) | 3.47% (1.41%) |
| math prompts | 4.91% (3.88%) | 6.64% (4.91%) | 4.66% (3.71%) |
| chat prompts | 11.21% (9.48%) | 13.28% (12.59%) | 9.83% (9.31%) |
| code prompts | 9.56% (6.89%) | 3.88% (3.27%) | 4.31% (3.45%) |
| German, Swedish, Chinese prompts | 8.12% (7.08%) | 5.44% (4.40%) | 6.30% (5.27%) |

**The rule.** My rule asked for the 20 prompts and set Z in both modes. **The protocol changed, before the Z run started**: `prior10` wins if Z in monitors mode shows it faster than the old list,
with an interval that excludes zero, and at most 0.5% slower than `mix`; the headless prompts settle the rest. Because of that, the prompts with `prior10` in monitors mode and set Z in headless mode were not run.

**The outcome.** The first condition is not met: the interval includes zero, and the A arm is invalid anyway. No valid run compares `prior10` with the old list on sessions.
**Recommendation**: use `prior10` as the candidate in the merged measurement. The valid headless prompts favour it over `mix` by 1.54% [-2.87, -0.22], and offline it keeps nearly all of the session coverage.
If that measurement does not confirm it, `mix` has the valid session results, with the loss on math prompts.

Coverage of held-out files by type and size (V7/list_mix.log, V7/list_prior10.log):

| type | `mix` 16K / 32K / 48K / 64K | `prior10` 32K |
|---|---|---|
| llama.cpp | 96.07 / 98.81 / 99.65 / 99.85% | 98.21% |
| UI | 91.98 / 97.45 / 99.13 / 99.68% | 96.77% |
| Python | 92.48 / 97.19 / 98.97 / 99.54% | 96.82% |
| man pages | 93.15 / 97.22 / 98.88 / 99.49% | 96.85% |
| German | 83.49 / 91.96 / 96.50 / 98.58% | 88.66% |
| Swedish | 87.22 / 94.90 / 97.94 / 99.11% | 92.55% |
| French | 82.26 / 90.81 / 95.73 / 97.70% | 88.75% |
| Chinese | 78.01 / 87.29 / 92.58 / 96.08% | 81.04% |
| `bench/corpus` | 73.46 / 81.53 / 85.86 / 89.47% | 87.35% |

Reply tokens of the oracle sessions without a row, `mix` (with request rows): 16K 6.58% (2.04%), 24K 4.44% (1.34%), 48K 2.19% (0.37%), 64K 1.77% (0.21%). **The cost of a larger or smaller head was not timed.**

## 6. Request rows

The first V - N rows belong to the list for good. The other N go to tokens of the request's prompt that have no row, latest use first; what is left takes the next list entries.

- **When**: once per request, in `decode()` before the first draft.
- **Deterministic**: the rows depend on the list and the prompt only and are sorted by token id, because row order decides argmax ties and the sampler's draws. A resumed request counts its prompt only.
- **What a row owns**: bytes [row x row_bytes, (row + 1) x row_bytes) of the head and of the embedding table, one `idmap` entry, one `inv` entry. The tables are plain consecutive rows.
- **How**: the kernel `draft_rows.hip` copies head rows from the full output head in VRAM and embedding rows from a pinned buffer made at open. No allocation or mapping at run time.
- **Time** (96 requests on X and Y): mean 1.40 to 1.77 ms by turn, maximum 2.92 ms. Follow-up turns cost 1.40 to 1.45 ms, because one new token shifts the sorted rows. Prompts used 80 to 1,020 of the 2,048 rows.
- **Sampling**: q and the residual are read through `idmap` and `inv`, which change together with the rows on the same stream. `spec_verify` throws if rows changed after the drafts were drawn.
  A verify without drafts is exempt. No test covers that case, and it cannot occur today; test it together with V1's gate.

## 7. Quantized embedding rows

`--mtp-quant-emb` (default off) keeps the table in the file's type: 44 MiB (Q5_K) or 68 MiB (Q8_0) instead of 256 MiB. Saving 212 MiB is about 2.5 expert slots per layer (estimate).
The kernel produces the same F32 bits and the test finds the same acceptance counts. **Speed not measured, no recommendation.** It is part of the engine patch and the tested build; arms D and E ran with the code present and switched off.

## 8. Tests

Full ctest on the final build: 24 of 24 passed (V7/ctest_cpu.log, cta.log, ctb.log). The list files were chosen afterwards; the tests use the current list.
Also passed (V7/t2.log, t_rows.log):
- `spec_request_rows` (UD-IQ4_XS) and `spec_request_rows_q8` (abliterated, Q8_0): after every request each row on the device equals the model file, greedy text equals plain decoding, sampled output does not depend on earlier rows.
- With 1,024 request rows: image session reuse, park, spill, all 6 scheduler tests, and the sampling distribution (largest |z| 1.28, negative control z 12.64).

## 9. Rejected

- Updating rows during a reply: only 0.10% of reply tokens repeat inside the reply without a row.
- Ranking prompt tokens by frequency: no difference, all candidates fit.
- Public text alone: 5.13% of reply tokens without a row, 4.07% with stored replies, 3.32% with additional replay text.

## 10. Not verified

- `prior10` against the old list on agent sessions (section 5), and everything with sampling (T = 1), very long replies, or V1's gate.
- Other numbers of request rows, other head sizes, quantized embedding rows: no timing.
- The stored replays used for ranking are mostly about this repository; X and Y contain one session each on it, Z none.
- The final build differs from the timed one (`bin_a`) in one line, the exemption in section 6.

## Timing of the merged list (2026-12-24)

`draft_vocab_agent.i32` with `--mtp-request-rows 2048` against `draft_vocab_corpus.i32` without request rows. Both arms used the merged build with the shell kernels, the narrower refills and the fused round (mask 12) switched on. Greedy, 8 agent sessions with 24 turns, order A E E A in one lock hold per mode. The rule was written before the run: ms per token lower, with a 95% interval that excludes zero, in both modes, and identical text.

| settings | ms per token, mean over sessions | tokens/s before | after | text |
|---|---|---|---|---|
| monitors (119 slots, 52 workgroups, no screen attached) | -5.62% [-8.03, -3.21] | 125.62 | 131.46 | identical, 24 of 24 turns |
| headless (185 slots, 60 workgroups) | -7.35% [-10.13, -4.56] | 142.56 | 151.09 | identical, 24 of 24 turns |

The rule is met. Load average: at most 2.80 headless. With the monitors settings the reading just after the last run (an A run) was 3.05, over the limit of 3. Without that run, the first pair alone gives -5.78% [-8.19, -3.36]. Not covered here: sampled replies (temperature 1).

Raw files: `bench/results/vp26/merge/list_m`, `list_h`; script `merge/chk_list.py`.
