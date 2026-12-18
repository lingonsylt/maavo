# M6.12 — QSA pair attention experiments

Keep the M6.8 implementation. No experimental kernel was retained. Evidence is under `bench/results/m6.12/`. Each timing trial used two paired, interleaved runs in one process under the GPU lock, 8192 tokens after 49152, UD-IQ4_XS, RX 7800 XT. These are screening results for total prefill time. The baseline is the existing pipelined pair kernel in each build.

| Trial | Change | Start load | Mean B − A | 95% CI (ms) | Outcome |
|---|---|---:|---:|---:|---|
| 1 | DPP neighbor exchange and byte permutation to write adjacent V cells as 32-bit pairs | 0.46 | +28.63 ms | [28.25, 29.01] | Slower |
| 2 | Load row zero for masked V cells as in the K path | unavailable | unavailable | unavailable | Failed bit equality at pos0 3, T 6. No timing run |
| 3 | Reuse a Q fragment across two successive 16-cell chunks per wave, retaining sequential softmax order | 0.76 | +27.66 ms | [1.55, 53.77] | Slower |
| 4 | Skip the max reduction and rescale when no score in a wave can raise its running maximum | 0.69 | +296.89 ms | [272.70, 321.08] | Slower |

See `identityN.log` for F16 and int8 tests and `trialN.log` for timings and hashes. Trial 4 compiled with 150 spilled VGPRs on F16 and 217 on int8, compared with zero in both baseline kernels (LLVM object metadata). The timing results alone do not isolate the cost of spilling. The first three trials and the final branch experiment did not justify changing the default.
