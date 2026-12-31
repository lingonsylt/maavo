# A speculative round in two launches (2026-12-31)

A round of the fused sampled path was five launches: the draft chain, a copy of the window's inputs, the window pass, the verification, and the table changes of the expert cache in between. Now it is two, the chain and the window. Raw data: `bench/results/hotpath/` (D/), this machine only.

## Result

Whole rounds of two builds that write the same tokens: four agent prompts, 36,864 of about 39,000 tokens already in the cache, monitors settings, regular model, processes in the order A B B A in one lock hold (`D/rt/l1`):

| | before (`343aded`) | now |
|---|---|---|
| time per round, after the first eight | 7.844 ms | -0.157 ms [-0.169, -0.145], -2.00% [-2.16, -1.85] |
| decode time of a reply | | -1.81% [-2.08, -1.55] |

Where the card had nothing to do in a round, from kernel traces (medians in µs, 372 and 369 rounds):

| | before | now |
|---|---|---|
| draft chain | 376.6 | 372.4 |
| chain → window: gap, copy of the inputs, gap | 33.9 + 14.3 + 43.3 | 11.5 |
| window pass | 6700.9 | 6842.7, with the inputs and the verification in it |
| window → next chain: gap, verification, gap | 61.2 + 31.0 + 81.9 | 26.5 |

The gaps shrank by more than the round did. The card runs at its power limit, so what it does not do in a gap it can do faster afterwards, and part of an idle gap comes back.

## What changed

- **Plain launches.** The chain, the window and the verification were cooperative launches. The runtime needs 40 to 50 µs more in front of such a kernel (43.3 µs against 4.0 before the window, 61.2 against 13.2 before the verification). The kernels never needed one: they bring their own barriers, and the engine does not launch more workgroups than the card has room for.
- **The window takes its inputs itself.** Its first phase (`P_INPUT`, `decode_input.h`) reads the embeddings, the table changes of the expert cache and its state from one block of pinned memory (`PInputs`). The drafts are still on the device from the chain, so the host can launch the window as soon as it knows how many there are.
- **It starts without its engram rows.** They come from a file of 11.5 GB, and those of the last draft are often not in memory: in 153 of 369 rounds they took 148 µs on average. The model needs them in front of block 1, and there the pass now waits for them (`P_PLE_ROWS`). That phase, with its wait, takes 7.7 µs on average.
- **It verifies its drafts itself**, in two phases behind the head (`P_CAND`, `P_DRAW`, `decode_verify.h`), and publishes the result with one store. The arithmetic is that of the separate kernel, so the draws are the same.
- **The expert cache works beside the passes.** Scores, evictions and refills of the pass before are done while the next kernel runs. In front of a window only the list of table changes is left.

A round with `--prof` or `--cache-audit` now runs the same way as in production. Before, both switched to the ordinary path.

## Why plain launches were slower in December

They had been tried and rejected with +0.82 and +0.92 ms per round. The reason was the PCIe link: when nothing has crossed it for a while, it goes to sleep, and the read that wakes it waits. One read of host memory by the card, after a pause (`l1.hip`):

| pause, µs | up to 12 | 16 to 50 | 100 to 200 | 500 | 1000 |
|---|---|---|---|---|---|
| read, µs | 1.0 | 1.2 | 67 | 71 | 314 (median) |

Between the missing experts of two blocks that happened again and again. Cooperative launches happened to keep the link awake. Now the first wave of every streamer reads a word of host memory every few microseconds. A launch without streamers gets one workgroup more for it, the watch. It takes part in no phase and no barrier, so it cannot hold up a pass if it starts late.

Kept awake, plain launches reach the same times in the experts' phases (3056.8 and 1369.3 µs per pass against 3067.3 and 1362.5). The probable cause is the link's power saving state (ASPM L1). It is a setting of the system, and the engine no longer depends on it.

## Rules that came out of it

- No kernel may let the link sleep while it needs experts from the host.
- A kernel may wait for the host only with a way out: a time limit, and a value with which the host calls it off (`kNoEngram`). One wave decides for its workgroup.
- While a kernel waits for the host, the host queues nothing that can block. `hipMemcpyAsync` to memory that is not pinned can: a pass that wanted all logits waited until its time limit. The copy now stands behind the rows.
- No tight loop over `wall_clock64()`: many workgroups doing that starve the launch of further waves. The kernels read the clock once in 64 turns.

## Found on the way

The engine destroyed its stream before the prefill had waited for it, a use after free at the end of every engine with a prefill. The emulator found it: its device now works beside the host on a thread of its own, as a real one does, and a call for a destroyed stream ends the program with a message.

One compute queue less (27.5 MiB of VRAM) and two kernels less.

## Checks

- On the card, 52 workgroups, monitors settings: a window pass against single passes, rollback, a failed pass, miss lanes (all rows bit-identical); the reference path; the screened head and drafts; passes over several sessions; five scheduler tests; the distributions of the sampled rounds. 24 tests, none failed.
- Four tests of whole rounds. Rounds in every mode against each other: 420 replies with 10,985 rounds, 3741 of them fused, all with the same tokens. After injected failures (rows that cannot be read, a kernel that gives up, a tag that never comes) the next request runs as if nothing had happened, in 32 cases.
- KL gate of the decode kernels: mean KLD 0.006118, top-1 98.3683%, the numbers of the build before.
- In the emulator: window passes against single passes, and a sampled reply with fused and with ordinary rounds.
- The nine CPU tests.

Not run: a full grid (`--wgs 60`, headless) with the watch as the 61st workgroup, timing with the abliterated model, with `--concurrent` or with images.
