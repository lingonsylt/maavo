# Windows of five tokens, and the order of the activations in LDS (2026-12-31)

A window pass can now take five tokens, so a round can verify four drafts. It works, but it does not pay: **the default stays at three drafts.** The work on it made the passes with one to four tokens a little faster and uncovered a trap in the kernels. Raw data: `bench/results/hotpath/` (D/), this machine only, monitors settings, regular model.

## Result

Whole rounds of two builds with at most three drafts, which write the same tokens: eight agent prompts (20K and 38K tokens deep), 400 tokens each, processes in the order A B B A in one lock hold (`D/rt/lds`):

| | before (`c69f0ce`) | now |
|---|---|---|
| time per round, after the first eight | 7.388 ms | -0.031 ms [-0.042, -0.020], -0.42% [-0.56, -0.27] |
| decode time of a reply | | -0.43% [-0.66, -0.20] |

## Why the fourth draft does not pay

What a round costs, from 6964 sampled rounds with up to four drafts on the same eight prompts, 500 tokens each (`D/rt/d4`; the replies differ from those with three drafts, so there is no paired comparison of the two):

| drafts verified (all computed ones) | rounds | mean, ms | median, ms | accepted |
|---|---|---|---|---|
| 1 | 3872 | 6.322 | 6.159 | 0.631 |
| 2 | 668 | 7.721 | 7.494 | 1.371 |
| 3 | 316 | 9.243 | 8.793 | 2.139 |
| 4 | 860 | 12.538 | 11.655 | 3.126 |

With the prompt as a fixed effect the fourth draft costs 2.5 ms more than the third. A pass whose experts are all in VRAM takes only 1.2 ms more for its fifth token (8.704 against 7.521 ms at a depth of 16384). The rest comes from experts that are not there: every token brings its own.

These costs in the simulation of December (`drafting_2026-12.md`; traces of real agent sessions), time per token against today's gate with three drafts:

| cost of the fifth token | agent turns | prompts | edits |
|---|---|---|---|
| as measured, best thresholds | +0.1% | +1.2% | +2.0% |
| 1.8 ms | -1.2% | +0.2% | -2.3% |
| 1.4 ms | -2.2% | -0.5% | -5.4% |

So it would pay if fewer experts were missing, that is with more VRAM for the cache. `--spec 4` turns it on. In December the fifth token cost 4.7 ms.

## Two words at a time

LDS hands out 128 bytes per clock to a whole WGP, that is to four SIMDs. A `ds_load_b128` serves eight lanes per clock, 4q to 4q+3 together with 4(q^5) to 4(q^5)+3, and only as long as their words lie in different banks (word address modulo 32). A group takes as many clocks as the busiest bank has different words. Measured with micro-benchmarks, not documented anywhere that we know of.

The activations lay in LDS in an order in which two of those lanes always met in a bank: 8 clocks per load instead of 4 for Q5_K, Q4_K, Q6_K and all IQ types. Now every other group of eight words (of 16 bytes) is stored as 3 2 1 0 7 6 5 4 (`staged_word`, `staged_record` in `decode_types.h`). That is ideal for all types but Q6_K rows of 512 columns or more, which stay at 8. The same order serves every phase, so the special case for the two halves of a row is gone.

It matters only when much is read at once. Resident passes against the old order, in the same process: -2 ± 92 µs with three tokens, +17 ± 128 with four, -151 ± 92 with five.

The emulator counts these clocks now: `MAAVO_EMU_STATS=2` prints per phase what the LDS needs and what it would need without conflicts, `3` also the instructions that lose most. Clocks per wave and call with three tokens, UD-IQ2_XXS:

| phase | before | now | without conflicts |
|---|---|---|---|
| hyper-connection, up | 163 | 102 | 96 |
| GDN, projections in | 1694 | 957 | 955 |
| gate and up projection of the experts (three type pairs) | 4971 / 4895 / 3347 | 4477 / 4374 / 2793 | 1910 / 1876 / 1323 |
| logits of the best rows | 365 | 220 | 220 |

What the experts still lose are the lookups in the code tables of the IQ1, IQ2 and IQ3 types. The regular model's experts (IQ4_XS, Q4_K) have no such tables.

## A lane that is not there

With five tokens and Q5_K experts, which only the abliterated model has, every pass gave NaN. The gate/up phase was short of registers there. The compiler saved one before a branch that only some lanes take and reloaded it inside, for the active lanes. But the branch then read another lane of it (`v_readlane`), and that one held rubbish.

The compiler is right: a lane that is not active has no value. The kernel now reads its lanes before the branch (`Flow::finish`, `place()`). The passes with one to four tokens had the same code, but no register was saved there, so their results were correct.

`scripts/tools/lane_check.py` follows the execution mask through all compiled kernels and reports every such read, in 13 s (ctest `kernel_lanes_qwen4`, `kernel_lanes_gemma4`). It finds the six reads in each of the seven variants of the old phase and none in anything else.

## Also changed

- An expert that only one token needs takes a shorter path through gate/up. A mask that also carried counts hid that almost always.
- Rejected: LLVM's scheduler `max-ilp` (`-amdgpu-sched-strategy`). Resident passes with three, four and five tokens take 1.35, 2.57 and 2.84 ms longer; chosen for single phases only, +0.09 ± 0.09, +0.37 ± 0.10 and +0.03 ± 0.06 ms.
- The up projections of the hyper-connections sum their rows one behind the other (`add_rows`): -7, -27 and -50 µs per pass with three, four and five tokens.

## Checks

On the card, regular model unless noted:

- the KL gate with windows of five tokens: mean KLD 0.006118, top-1 98.3683%, the same as before;
- windows of two to five tokens give the same bits as single tokens; rollback behind each of them; speculation equals plain decode, with fixed and adaptive draft counts, all round options, copied drafts, request rows, and Q5_K experts (abliterated model);
- the sampled distributions of the speculative rounds (`specsmp_`, six tests);
- in the emulator, before the first run on the card: windows, rollback, and four generations with up to four drafts.

Not run for this change alone, but once for all changes of this branch: the full GPU suite, needles and prefix reuse. The speed of the abliterated model was not measured.
