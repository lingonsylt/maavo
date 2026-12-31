# M6.9 — QSA block selection

Release build on 5a679f0 with M6.9 applied, RX 7800 XT, UD-IQ4_XS, M6.7 and M6.8 enabled. Logs under `bench/results/m6.9/`.

## Change

Each token selects the 512 highest-scoring pooled blocks and consumes them in ascending index order. The existing radix passes determine the cutoff score and how many exact ties to retain. The new path uses wave shuffles to scan the 32 wave totals in each radix pass. During compaction it counts strictly better scores and ties in separate 16-bit halves of one integer. A tile contains at most 1024 scores, so additions cannot carry between the fields. Counts across tiles use separate integers.

The output index is the number of earlier strictly better scores plus the smaller of the earlier tie count and the tie quota. This keeps the lowest-index ties even when a later tile contains strictly better scores. The packed path is the default. `MAAVO_PF_PACKED_TOPK=0` selects the previous histogram implementation. `MAAVO_PF_TOPK=bit` retains precedence.

## Paired measurements

One lock hold, alternating AB/BA within each process, A off and B on. Run from the repository root with a fresh output directory and a free GPU. The measurement session also checked competitors and hashes before accepting each case.

```bash
M65_OUT=bench/results/m6.9/recheck M68_AB=MAAVO_PF_PACKED_TOPK:0:1 scripts/gpu_run.sh scripts/bench/m68_ab.sh build_release final incr49 s16 s4 short32 s32
```

| Tokens | Prefix | Pairs | Start load | Mean B − A (ms) | Change | 95% CI (ms) |
|---:|---:|---:|---:|---:|---:|---:|
| 8192 | 49152 | 5 | 1.01 | −34.12 | −1.715% | [−51.10, −17.13] |
| 16384 | 0 | 6 | 1.84 | −13.13 | −0.368% | [−16.20, −10.05] |
| 4096 | 0 | 8 | 2.12 | −1.88 | −0.220% | [−3.58, −0.17] |
| 300 | 32768 | 10 | 2.02 | −0.25 | −0.235% | [−1.64, 1.14] |
| 32768 | 0 | 4 | 1.86 | −43.93 | −0.605% | [−50.67, −37.20] |

The short append is unresolved. The last A and B phase profiles in `final_incr49.log` show 62.2 and 31.9 ms for QSA top-k. These are individual profiles. The table uses total prefill times from all counted pairs. Next-token IDs matched within each case. The five `final_*.log` files include executable and code object hashes, uptime and available memory. No competing jobs were detected in the process samples and the maximum observed load was 2.27. The two preliminary trials are excluded.

## Correctness

`prefill_topk_packed` checks both histogram kernels against a stable CPU sort on random, ordered and tied scores, including partial tiles, below-cutoff lengths and ties spanning tiles. The focused run passed (`identity2.log`).

Full release CTest passed in two GPU lock holds (15/15 in `ctest1.log`, 5/5 in `ctest2.log`). With packed selection disabled then enabled, the 16K dumps and token sidecars matched byte for byte (`dumps.sha256`). All 256 sampled positions and 256 greedy tokens matched (`cmp_ab.log`). Prefix replay matched 5/5 turns (`prefix.log`).
