# What a decode pass leaves in the caches (2026-12-29)

Follow-up to `task_decode_shell_report.md`. A pass reads about 4 GB of weights once and a few MB many times. Both went through the same caches in the same way, so the weights pushed out what the next phase needed: its code, its tables, the state of the sequence. This change tells the card which is which, repairs the sparse attention phases, and undoes a compiler default that slowed down instruction fetch. The logits are the same, bit for bit. Raw data: `bench/results/hotpath/` (D/ below, this machine only).

## Result

Sampled rounds as in production (server defaults, monitors settings: 52 workgroups, 5120 MiB reserve), regular model, 8 prompts of 19K to 40K tokens, order A B B A in one lock hold, 1052 paired rounds, all replies token for token the same (`D/stC.*`):

| | main (`32013a7`) | this change | difference (95% interval) |
|---|---|---|---|
| ms per round | 11.822 | 10.555 | **-1.267 [-1.303, -1.231], -10.72%** |
| tokens/s (two runs each) | 185.93, 184.75 | 207.18, 207.93 | |

The script that paired the rounds first counted the warm-up run of every prompt too. The differences here were computed again without it on 2026-12-30; the tokens/s never included it.

One pass at a depth of 16384 tokens, all experts resident, both builds in one process and alternating pass by pass (`D/ab3_c1.log`):

| tokens per pass | main, ms | this change, ms | difference (95%) |
|---|---|---|---|
| 1 | 6.992 | 6.409 | -0.582 ± 0.004 |
| 2 | 8.545 | 7.611 | -0.935 ± 0.006 |
| 3 | 10.177 | 9.000 | -1.177 ± 0.009 |
| 4 | 12.183 | 10.603 | -1.580 ± 0.018 |
| draft chain | 1.201 | 0.911 | -0.290 ± 0.015 |

The steps, measured one after the other in runs of their own, for 2 and 4 tokens per pass: cache policy -0.454 and -0.554 ms (`D/ab3_cb10.log`), block scores and top-k -0.283 and -0.518, attention and instruction prefetch together another -0.165 and -0.439 (`D/ab3_q4.log`).

## What changed

- **Cache policy** (`src/kernels/hip/cache_policy.h`, `cmake/cache_policy.cmake`). Two bits of a load or store decide what a line does in the caches: `slc` makes L2 give it up first, `dlc` keeps it out of the Infinity Cache. The compiler offers no way to choose them, so a phase function leaves a comment in its assembly text and the build sets the bits on its global loads or stores. Weights that one wave reads leave L2 first; weights whose lines several waves share only stay out of the Infinity Cache, and so does the recurrent state. The Infinity Cache belongs to the draft head, which the drafts of a round read once each and which fits.
- **Sparse attention** (`decode_qsa.h`). `cond ? v[i] : v[j]` on an array in registers is an address chosen by a condition, and LLVM turns it into a comparison per element. The block scores and the top-k are rid of it. The scores load the pooled keys once for all tokens of a sequence. An attention unit requests everything it needs for a round at once, and on 52 workgroups it needs one round instead of two.
- **Instruction prefetch.** LLVM puts `s_set_inst_prefetch_distance` around small loops. It shortens the prefetch and nothing restores the hardware's default, so one loop slowed down all phases behind it. `-amdgpu-disable-loop-alignment` leaves both alone. Only the decode kernels are built with it: a prefill of 32,768 tokens did not gain (8515.2, 8476.9, 8518.2, 8465.4 ms without, 8536.2, 8469.9, 8552.3, 8482.0 ms with).
- **`maavo-long --mode ab`** runs an uncounted pass of the same build in front of every counted one, because a build inherits what the one before it left in the caches. It also prints what a missing expert costs: 37.5 µs each with 2 tokens per pass, 29.1 µs with 4.

## Checks

The decode objects are the only ones whose instructions differ from main (compared function by function).

- **Same logits.** 0 of all argmax ids and no bit of any logit differ from main for passes of 1 to 4 tokens: regular model at depths of 3000 and 16384 tokens, the same with F16 instead of int8 KV at 3000, abliterated model at 3000.
- **Every ctest entry (24) passed**, in five runs of 93.54, 632.67, 342.64, 504.51 and 694.48 s.

The KL gate, the needles and prefix reuse were not run again. The logits are identical and the prefill kernels have the same instructions, so they cannot differ from the results in `task_decode_shell_report.md`.

Not run: timing with 60 workgroups (headless), with the abliterated model, with images or with `--concurrent`.

## Expert cache, simulated

Fetching missing experts is the next large item: 41.5 fetches and 61.8 MB per round in the A/B above. A simulator (`D/cache_sim`) replayed the router decisions of four recorded replies against other cache policies. Distinct misses per pass, 119 slots per layer; in brackets the first 20 passes of a request:

| policy | misses |
|---|---|
| today's | 35.5 (56.9) |
| perfect foresight | 19.6 |

Today's policy with other cache sizes:

| slots per layer | 100 | 110 | 119 | 130 | 140 | 150 | 165 | 185 |
|---|---|---|---|---|---|---|---|---|
| misses | 54.6 | 43.4 | 35.5 | 27.9 | 22.6 | 18.5 | 13.8 | 9.3 |

One more slot in every layer costs about 68 MB. Other half-lives, more of the prompt as input, filling free cells and other spare counts changed next to nothing. So the way to fewer misses is VRAM, not policy.

## Tried and dropped

- **Other cache bits.** `slc` where waves share lines (they come from memory each time: slower), and the Infinity Cache for the state or the experts.
- **Scouts:** waves that wait at a barrier jump through the code of the next phase, so that it is in the instruction cache. Better in gate/up, in the attention and in the mixer's output, worse in the recurrent step, the hyper-connections and the top-k, where an idle workgroup evicts the code its neighbour is running. -283 to -289 µs with them against -458 without, both compared with the same older build (`D/ab3_sc1.log`).
- **Code further ahead:** reading the code of the phase after next as data as well changed nothing; reading only that one was slower.
- **Moving the kernel in memory** by 1 to 16 KB: no effect (`D/ab3_lay1.log`).
- **Non-temporal stores** for landing experts: no effect.

## For the next change

- Cold code costs about 0.18 µs per KB that runs once it is in L2, and a pass runs some 480 phases. Shorter phase functions are the way to the rest, not better prefetching.
- A branch over more than 128 KB of code destroys the return address of a leaf function, and the GPU hangs. The build refuses such code (`cache_policy.cmake`).
- An A/B in one process has to let each build find its own leftovers in the caches.
