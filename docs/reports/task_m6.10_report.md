# M6.10 — QSA indexer scoring

Base 724d026, Linux release build on RX 7800 XT, UD-IQ4_XS. Evidence in `bench/results/m6.10/`.

A workgroup computes 16 tokens by 256 pooled keys. Each wave reuses each query fragment across two sets of 16 keys. Eight adjacent query components are split into high and low halves together. A row-dependent XOR permutes whole fragments within each shared row, replacing the padded layout. The shared query uses 32768 bytes. The accumulation order and visible key bounds match the original WMMA path. `MAAVO_PF_SCORE2=0` selects that original path. Explicit `MAAVO_PF_SCORE=fma` still takes precedence.

## Measurements

One GPU lock hold, prefill AB/BA pairs within each process, old and new WMMA paths. Both arms include M6.9. The initial padded trial overlapped a build and CPU tests and is discarded. The final five cases had no detected competitors or artifact changes. See `final_*.log`, `timing.log` and the corresponding `*.samples`. The timing driver checked process ancestry and hashed the executable and code objects. Reproduce on a quiet machine with the prefix states from M6.4 and M6.6c available.

```bash
M65_OUT=bench/results/m6.10/recheck M68_AB=MAAVO_PF_SCORE2:0:1 scripts/gpu_run.sh scripts/bench/m68_ab.sh build_release final incr49 s16 s4 short32 s32
```

| Tokens | Prefix | Pairs | Start load | Mean B − A (ms) | Change | 95% CI (ms) |
|---:|---:|---:|---:|---:|---:|---:|
| 8192 | 49152 | 5 | 2.26 | −46.92 | −2.400% | [−50.64, −43.21] |
| 16384 | 0 | 6 | 2.04 | −18.83 | −0.529% | [−21.01, −16.64] |
| 4096 | 0 | 8 | 2.01 | −0.42 | −0.049% | [−1.97, 1.13] |
| 300 | 32768 | 10 | 2.12 | −0.83 | −0.785% | [−2.24, 0.58] |
| 32768 | 0 | 4 | 1.94 | −67.30 | −0.929% | [−74.20, −60.41] |

The table measures total prefill. The 4096 and 300-token cases are unresolved. In the last A and B phase profiles for the long append, scoring took 93.5 and 42.4 ms respectively. All counted runs matched next-token IDs within each case.

## Verification

The focused `prefill_score_tiles` test compared complete buffers byte for byte, including skipped rows and untouched columns, with partial token and key tiles and positions through 131072. It passed (`identity2.log`).

The 16K run with score2 off and on produced byte-identical dumps and token sidecars (`dumps.sha256`, `cmp_ab.log`). All 256 sampled positions and 256 greedy tokens matched. Prefix replay matched 5/5 turns (`prefix.log`). The final release build including the M10.4b scheduler passed 20/20 CTest entries across `scheduler.log`, `ctest1.log` and `ctest2.log`. Timings above were collected before integrating the scheduler changes.
