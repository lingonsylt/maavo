# A faster prefill

2026-12-31, branches `prefill-speed` and `integration`. The regular model, 52 workgroups, monitors settings. The design is in `docs/spec/prefill_design.md`.

## Result

One block A B B A per line, `scripts/bench/prefill_ab.py`, two runs (follow-ups: seven) per process, an agent prompt. Before: `main` at `49844ab`. After: the merged build. The 95% intervals come from two pairs each, so they are wide.

| prompt | before | after | change |
|---|---|---|---|
| 8192 tokens | 2214.2 ms, 3699.7 tokens/s | 1434.8 ms, 5709.6 tokens/s | -35.20% [-36.91, -33.50] |
| 36864 tokens | 10178.9 ms, 3621.6 tokens/s | 6549.6 ms, 5628.4 tokens/s | -35.66% [-36.30, -35.01] |
| 40 tokens behind 30000 | 89.7 ms | 72.8 ms | -18.89% [-29.40, -8.37] |
| 200 tokens behind 30000 | 201.8 ms | 143.4 ms | -28.87% [-56.19, -1.56] |
| 600 tokens behind 30000 | 358.6 ms | 241.2 ms | -32.73% [-38.15, -27.31] |
| 1500 tokens behind 30000 | 596.8 ms | 337.9 ms | -43.39% [-43.83, -42.94] |

The two servers with the settings of production (MTP block, prefix reuse, `maavo.prefill_ms` of the replies, order old, new, new, old):

| request | before | after |
|---|---|---|
| 35445 tokens, nothing cached | 11143.4 and 10809.5 ms | 7126.3 and 6764.4 ms |
| 7356 tokens, nothing cached | 2221.6 and 2237.0 ms | 1362.5 and 1364.8 ms |
| 16 follow-ups of 84 to 2035 new tokens | 284.7 to 1026.3 ms | 217.4 to 486.5 ms, 16.3 to 50.3% less |

Follow-ups cost more here than in the first table. The server ends chunks where it takes checkpoints, and it evaluates at least the last piece of the prompt again.

## What changed

1. **The prefill is rewritten, and missing experts arrive while other work runs** (`c68b29a`). Half of the experts are not in the cache. Before, their copy began behind the router of their layer, and everything waited for it: 614 of 2558 ms in a trace of 8192 tokens. Now a kernel on a second stream (`pf_feed`) copies them for a layer while the two layers in front of it are computed. A run also borrows only as much of the expert cache as its longest chunk needs. The results did not change by a bit, in about half of the code: 60 variants of old experiments and four options are gone.
2. **One pass over the residual between two blocks** (`4220554`): adding the output of a block, normalising and the first product of the next hyper-connection were three kernels, each of which read 134 MB from VRAM. The router became a product on the WMMA units, in BF16 as in decode.
3. **A gap behind every row** of the matrices in the scratch memory (`7a02746`). Rows a multiple of 4 KB apart put everything that a tile reads into one of the 16 channels of the L2 cache.
4. **Attention with half the instructions per cell** (`00572aa`): keys and values stay int8 until the product, and loads run 6 vectors ahead.
5. **The recurrence of the GDN layers loads its operands ahead** (`e913a72`) and stays away from the compute unit where the feed runs (`c73883b`). Loads return in order within a compute unit, so each of its loads waited for PCIe there. 1650 → 412 µs per layer.
6. **A launch checks its arguments** (`bedb748`), see below.

Traces of 8192 tokens after each step, one run each, so good for the order of size only: 1864.7 ms after step 1, 1731.7, 1620.7, 1543.2 after step 4, 1454.7 at the end. The card was slower in the last one: products that had not changed took about 8% longer than in the traces before.

## A mistake on the way

Step 5 added a parameter to the matrix products. One launch did not pass it: that of the router. The driver takes the arguments as a list of addresses and does not count them, so the kernel read what lay behind the list, and for some layers it wrote the scores in the wrong format. Tokens went to the wrong experts: KLD 6.63, top-1 13.1%. The test of the kernel passed, because the call in the test was right. Whole prefills of the same build agreed with each other, so the tests that compare two runs passed as well, or failed only where the cuts differ.

It was found by the KL gate during the merge with the multi-model branch, before anything of it went to `main`. Two speeds that had been quoted for this build were wrong and are not in this report. Since then:

- every launch goes through `gpu::Kernel`, which asks the runtime for the parameters of the kernel and refuses a launch whose arguments differ in number or size (`ops_launch_checks_arguments`);
- the KL gate with the batched prefill (40 seconds) belongs to every prefill change, not only to the end.

## Checks

On the merged tree (`integration`, both engines):

- 26 of the 27 entries of `ctest` pass: 9 CPU, 17 GPU, in four holds of the lock. The other one, `gpu_quick`, repeats a selection of them and was not run;
- KL gate, 20,470 positions: batched prefill KLD 0.012477, top-1 97.5134% (limits: at most 0.021615, at least 96.590%); decode 0.006118, 98.3683%, as before;
- needles 6 of 6 at 32K and 64K; prefix reuse 5 of 5 turns identical to a full prefill, bit for bit;
- the compiled kernels of the Qwen4 engine are the recorded ones (`kernels_unchanged_qwen4`), and the Gemma 4 engine passes `gpu_gemma4`.

The first token behind 8192 tokens of the test prompt is another one than before the change (1870 instead of 351, in every run of each build). The rounding of the kernels is different, and about 2.5% of all positions have another most likely token than the reference.

## Not measured

- the abliterated model's speed (its tests pass), headless settings, prompts of 64K tokens and more in a paired test (the needles at 64K took 11.9 s each);
- the build with checks on every address of the KV cache (`docs/RUNBOOK_tests.md`);
- power and noise.

## A second step

2026-12-31, branch `prefill-next`, commits `d467d34` and `f10d6b4`. Before: the merged build of above (`main` at `67ae0e9`). One block A B B A per line, two pairs.

| prompt | before | after | change |
|---|---|---|---|
| 8192 tokens | 1428.5 ms, 5734.5 tokens/s | 1369.8 ms, 5980.4 tokens/s | -4.11% [-5.22, -3.00] |
| 36864 tokens | 6529.6 ms, 5645.7 tokens/s | 6259.8 ms, 5889.1 tokens/s | -4.13% [-5.32, -2.94] |
| 40 tokens behind 30000 | 69.8 ms | 71.3 ms | +2.21% [-31.23, +35.66] |
| 200 tokens behind 30000 | 138.4 ms | 143.0 ms | +3.49% [-54.89, +61.86] |
| 600 tokens behind 30000 | 241.4 ms | 240.6 ms | -0.35% [-7.95, +7.25] |
| 1500 tokens behind 30000 | 338.2 ms | 333.8 ms | -1.32% [-1.51, -1.12] |

- **One launch between two blocks.** Adding the output of a block, the first product, the sum of the streams, the second product and the mix were three launches, which read the residual from VRAM twice. Now one launch runs the parts in an order that finds the residual in the Infinity Cache the second time: 106.8 → 83.6 ms per 4096 tokens.
- **Weights are unpacked four at a time.** The bytes of four weights are looked up, scaled and packed together instead of one after the other. The results are the same bits for all five formats. Experts' gate and up 142.6 → 134.6 ms. At the power limit the product of a Q6_K matrix takes 734 instead of 807 µs and IQ4_XS 706 instead of 742 µs; Q8_0, Q5_K and Q4_K change by less than 2%.
- **What limits it now is the power limit of the card**, see section 8 of `docs/spec/prefill_design.md`.

Tried without gain: BF16 instead of F16 for the large products (no difference at the power limit), adding the output of a block later, inside the second product (no faster than the right order), and a residual laid out in blocks (1% in the benchmark).

Checks: the 20 GPU tests of the prefill pass and the KL gate gives the same numbers as before (0.012477, 97.5134%) with a build from before the last clean-up, which changed constants and comments only; 5 of the tests were run again on the final one.

## What is left

From the trace of the last build, 694 ms per 4096 tokens: the products alone would take about 360 ms at the rate that a loop of nothing but WMMAs reaches. Chunks of 8192 tokens were 4.33% faster at 32768 tokens [-6.28, -2.38], but borrow up to 30 instead of 20 rows of the expert cache.
