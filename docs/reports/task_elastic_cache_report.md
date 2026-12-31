# The expert cache follows the free VRAM, 2026-12-31

## Why

`maavo start monitors` measured the VRAM once, at the start, and left 5120 MiB or more as the driver counts them. The driver does not see the memory of the desktop. With 451 MiB in use by other programs, 4669 MiB lay idle for as long as the server ran. And when a game asked for more than that, the engine gave nothing back.

Now the engine keeps 3072 MiB really free (`--vram-room 3072`), at all times and not only at the start. What is above that holds experts, and goes back to other programs when they need it.

## How it works

- **Two parts.** The arena is mapped once, as before. It has the rows that the KV cache can ask for at 128K context, those that the batched prefill borrows, and 5 more. Every other row is a `hipMalloc` block of its own (66.7 MiB), and these come and go. A row is a cell for one expert in each of the 40 trunk layers.
- **The counter** is `mem_info_vram_used` of the card in sysfs. It counts every program, and reading it takes 0.007 ms. Without it the engine says so and falls back to `--cache-reserve`.
- **When.** The engine looks at most every 50 ms: before a decode round, after every chunk of a prefill, before a step of concurrent decoding, and ten times a second while no request runs. The launcher's monitors profile uses it. The headless profile keeps its fixed size.
- **Giving back.** Less than room − 64 MiB free: the cache drops as many rows as are missing, at once. `hipFree` takes 0.04 to 0.12 ms per row.
- **Taking.** More than room + 64 MiB + a row free, and nothing given back for 30 s: the cache takes up to 8 rows, and more every 250 ms. `hipMalloc` takes 0.013 to 0.04 ms per row. New rows are filled from the host with the best experts that are not resident, by the policy's score: about 2.5 ms per row over the bus, for which the next pass waits.
- **What it never gives back:** the arena, 48 rows at 128K context, and the MTP block's 160 slots.
- The replies do not depend on any of this: weights are read through the expert table, whatever holds them.

## Rows change hands without losing what they hold

A row that is lent, retired or dropped used to lose its experts, good or bad. Now the weakest experts of the whole cache leave, and the others move out of the row into the cells that become free (`cache_move`, VRAM to VRAM). That matters most for the prefill, which borrows up to 20 rows for each prompt.

Two more changes came out of the simulator (`bench/results/hotpath/cache_sim`, four recorded agent sessions with 40 requests). Distinct experts missed per pass of the window:

| | 131 rows, all passes | 131 rows, first 20 of a reply | 155 rows, all | 155 rows, first 20 |
|---|---:|---:|---:|---:|
| Before | 27.24 | 47.07 | 16.79 | 33.09 |
| Experts move out of lent rows | 25.15 | 35.85 | 14.70 | 22.61 |
| and no copies of the prompt's experts after it | 24.74 | 35.67 | 14.52 | 22.66 |
| For comparison: a prefill that borrows nothing | 24.85 | 35.60 | 13.87 | 20.46 |

- After a prompt the engine copied the 64 best experts that its last tokens had missed. The reply needs few of them, and each takes 61 µs of the bus while the first passes want it.
- A pass could land 96 missing experts. After a prompt up to 186 were missing in one pass, with hundreds of free cells. The limit is 256 now: 25.83 → 24.82 misses per pass at 131 rows.

Other constants were checked again with 131 and 155 rows, and stay: a half-life of 125 tokens, 80 free cells, 128 tokens of the prompt for the policy. The best possible policy, which knows the future, would miss 15.3 and 10.2.

## Measurements

Regular model, 52 workgroups, production switches, `maavo-round-replay`, 400 tokens behind each of 8 prompts (4 of about 19K and 4 of about 39K tokens), order A B B A in one lock hold, same tokens and rounds in every pair. 451 MiB in use by others.

| A | B | rows | misses per round | ms per round after the first 8 | decode time of a reply |
|---|---|---|---|---:|---:|
| 5120 MiB left at the start | 3072 MiB kept free | 125 → 150 | 11.9 → 6.5 | 7.330, −4.88% [−5.98, −3.78] | −4.87% [−5.85, −3.89] |
| the same, both with 1597 MiB less | | 100 → 127 | 22.3 → 11.4 | 8.134, −10.21% [−12.15, −8.28] | −9.92% [−11.31, −8.54] |
| commit `ecefb79` | rows without losses, no copies, limit 256; both 5120 MiB | 125, 125 | | 7.366, −0.43% [−0.70, −0.16] | −0.46% [−0.69, −0.23] |

The last line in more detail: the first 16 rounds of a reply took 9 to 17 ms less (one prompt had a stall of 109 ms in A and is left out), the later ones hardly changed. Agents often write replies of 20 to 60 rounds.

Prefill of new tokens behind 30,000, with moving experts, two pairs (so the intervals are wide):

| New tokens | before, ms | after, ms | pairs |
|---:|---:|---:|---|
| 40 | 67.8 | 66.0 | −3.64%, −1.64% |
| 200 | 121.5 | 114.0 | −9.38%, −2.82% |
| 600 | 213.6 | 206.6 | −4.04%, −2.41% |
| 1500 | 321.6 | 319.6 | −0.47%, −0.81% |
| 3000 | 534.2 | 534.9 | +0.32%, −0.07% |

### Another program takes VRAM

Replies of 1500 tokens with a room of 4669 MiB, beside a program that takes VRAM in blocks of 128 MiB as fast as it can. The free VRAM was read every 2 ms:

| Taken | in | lowest free | room restored after |
|---:|---:|---:|---:|
| 1536 MiB | 10.5 ms | 3085 MiB | 31 ms |
| 1536 MiB | 66.6 ms | 3198 MiB | 84 ms |
| 768 MiB | 3.3 ms | 3948 MiB | 17 ms |

The cache went from 126 to 66 rows, and back to 122 in two steps 26 s after the program had given up its memory (this run still took all rows at once; now it takes 8 at a time). All 8 replies had the same tokens as without the program.

A prefill gives rows back only between its chunks, so it can take up to 0.7 s to answer.

## The raw keys of the indexer need 22 MiB, not 256 bytes per position and layer

The indexer of the sparse attention makes one pooled key out of the raw keys of four positions. After that the raw keys are never read again. Still, the KV cache kept all of them: 19% of its size.

Now their address range is a ring. All chunks of it share the memory of the first one, which holds 8192 positions, more than a chunk of the prefill writes. The kernels did not change. A checkpoint and a parked session keep the raw keys of the last block of four positions while it is incomplete, at most three, and bring them back.

- A sequence of 128K positions takes 352 MiB less: 5 more rows of experts. At 39K positions it is 2 more rows and 0.63% [0.40, 0.86] less time per round on 4 prompts, at 19K nothing (-0.02% [-0.32, 0.28]). Same tokens on all 8.
- The KV rows of a parked session take 19% less memory, and parking and waking it copy that much less.
- `cache_vmm_raw_key_ring` restores checkpoints and parked sessions that end 1, 2 and 3 positions behind a multiple of four, after the ring has gone round: the same logits and state. Without the saved keys the test fails.

## The draft gate

The gate decides by the confidence of the draft chain how many drafts a round computes and verifies. Its thresholds were chosen in December, for a cache with 90 rows. With 150 rows a pass costs 5.97, 7.16, 8.01 and 9.47 ms with two to five tokens (6.24, 7.60, 8.55 and 10.08 ms with 125 rows; every round with the same number of drafts, no profile).

A simulation on the recorded drafts of December (agent turns, prompts, rewritten files) with these costs prefers a gate that computes the second draft and keeps the drafts more often. Measured in one engine with 150 rows, 300 tokens behind each of 8 prompts, 32 seeds, two lock holds with 128 pairs each:

| computes draft 2, 3 at | verifies 2, 3 at | tokens per round | ms per token |
|---|---|---:|---:|
| 0.90, 0.85 | 0.60, 0.50 | 2.198 | 3.244 |
| 0.80, 0.80 | 0.50, 0.50 | 2.263 | 3.220, -0.73% [-1.31, -0.15] |

The new values are the default (`MAAVO_SPEC_GATE=1`). A 4th draft on top, computed at 0.90 and verified at 0.80, changed nothing: -0.72% [-1.57, +0.13] against the old gate in the first hold, where three drafts had -0.76%. The 10% of rounds that used it cost 1.9 ms more for it. So three drafts stay the default. The simulation expects 1% for agent turns, which was not measured.

## Tests

- `cache_follows_the_free_vram`: a counter that jumps by up to 9000 MiB after every chunk and token. Same tokens, same KV cache and recurrent state as with a still cache, every resident expert compared with the file. It also ran in the CPU emulator.
- `srv_idle_work_yields_to_requests`: the idle hook never makes a request wait.
- Not tested: a real game beside the engine. The abliterated model was not measured with a cache that follows the VRAM.
