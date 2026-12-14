# Task M2.2 report: first correct GPU forward pass

Status: **built and running; the UD-IQ2_XXS parity gate passes, the UD-IQ4_XS parity gate does not.** I localised the IQ4_XS miss: it is int8 activation rounding, not an engine bug. Fixing it is a numerics decision (section "Gate failure and decision needed"). I did not loosen any tolerance and did not touch the plan or the spec.

Environment: RX 7800 XT (gfx1101), ROCm 7.13 at `~/.local/opt/rocm-sdk-7.13`, Strata stopped for the whole session (VRAM in use 186 MiB before the tests). Build dir `build_gpu/`, all long jobs via `systemd-run --user`.

## Results

### Parity against the F32 oracle (10 chunks, n_ctx 4096, 20470 scored positions each, 1 token at a time)

| model / experts mode | mean KL | p99 KL | max KL | top-1 | gate (mean KL <= 0.0218, top-1 >= 96.6%) |
|---|---|---|---|---|---|
| UD-IQ4_XS, experts in pinned host memory | **0.027220** | 0.459961 | 4.700427 | **96.2335%** | **FAIL** (both) |
| UD-IQ2_XXS, experts all resident in VRAM | **0.010689** | 0.162524 | 1.902130 | **96.7953%** | pass (both) |

- IQ4_XS oracle: `bench/results/m2.3/ref-f32/base.kld` (M2.3). Log `bench/results/m2.2/kl_iq4xs_10chunks.log`, per-position `kld_iq4xs_10chunks.tsv`.
- IQ2_XXS oracle: generated here with `maavo-ref --write-base ... --chunks 10` (CPU, 1023 s), on the same tokens as the IQ4_XS base. File `bench/results/m2.2/oracle_iq2xxs_10chunks.kld` (about 10 GB, git-ignored like the rest of `bench/results/`). Log `kl_iq2xxs_10chunks.log`.
- The 2-chunk numbers I saw earlier (IQ4_XS 0.0056, IQ2_XXS 0.0019) are not representative: chunks 6 and 7 (code, German) are 10 times worse than chunks 1 to 5. Use the 10-chunk rows.
- The 0.0218 / 96.6% target is the figure for llama.cpp HIP against the F32 reference from M2.1/M2.3. Caveat: it was measured as "our F32 logits scored against the HIP base", the opposite direction to the one used here (our engine scored against the F32 base). KL is not symmetric. I did not measure the other direction.

Per chunk (mean KL / top-1 %), IQ4_XS:

| chunk | GPU engine | CPU ref + engine's int8 quantisation emulated | llama.cpp HIP (M2.1, reversed direction) |
|---|---|---|---|
| 1 | 0.00407 / 99.56 | 0.00458 / 99.41 | 0.00370 / 99.46 |
| 2 | 0.00712 / 98.93 | 0.00520 / 99.07 | 0.00590 / 99.36 |
| 3 | 0.00705 / 98.97 | 0.00708 / 98.83 | 0.00591 / 98.88 |
| 4 | 0.00879 / 98.34 | 0.00753 / 98.49 | 0.00708 / 98.09 |
| 5 | 0.01552 / 96.43 | 0.01558 / 97.02 | 0.01267 / 96.38 |
| 6 | 0.08097 / 91.79 | 0.08211 / 92.13 | 0.06160 / 93.70 |
| 7 | 0.07533 / 93.60 | 0.07561 / 93.60 | 0.05803 / 94.33 |
| 8 | 0.00832 / 98.44 | 0.00687 / 98.83 | 0.00659 / 98.39 |
| 9 | 0.03103 / 94.82 | 0.03255 / 94.09 | 0.02800 / 93.80 |
| 10 | 0.03400 / 91.45 | 0.03452 / 91.94 | 0.02891 / 93.50 |
| overall | **0.027220 / 96.2335** | **0.027164 / 96.341** | 0.021840 / 96.59 |

### Greedy text equality against maavo-ref (64 tokens, 3 prompts: `bench/prompts/{chat,code,math}_1.txt`, chat template, F16 KV in the reference)

| model | chat_1 | code_1 | math_1 |
|---|---|---|---|
| UD-IQ4_XS | equal 64/64 | identical for 43 tokens, then differs | identical for 48 tokens, then differs |
| UD-IQ2_XXS | identical for 7 tokens, then differs | identical for 13 tokens, then differs | equal 64/64 |

All four divergences are near-ties in the reference's own logits (teacher-forced on the engine's prefix, top-2 after the common prefix):

| case | engine picks | ref picks | ref logit gap (ref's top-1 minus engine's pick) |
|---|---|---|---|
| IQ4_XS code_1 @43 | 11 (24.208) | 1472 (24.244) | 0.036 |
| IQ4_XS math_1 @48 | 1311 (27.029) | 1597 (27.088) | 0.059 |
| IQ2_XXS chat_1 @7 | 5010 (24.978) | 264 (25.421) | 0.443 |
| IQ2_XXS code_1 @13 | 13 (24.455) | 11 (24.537) | 0.082 |

The 0.443 gap is not a tight tie by the standard of the other three. It is consistent with the measured activation noise (per-layer rel-rms of the engine against the reference is 1 to 17% on the 21-token check below), but I have not proven it. Files: `bench/results/m2.2/greedy/` (`gpu_*`, `ref_*`, `tie_*`).

### Speed (informational; the CPU was idle, `maavo-run`, 51-token chat prompt, 128 new tokens, greedy)

| mode | decode tok/s | prefill tok/s (teacher-forced, 1 token at a time) | kernel launches per token |
|---|---|---|---|
| UD-IQ4_XS, experts in pinned host memory (zero-copy) | **28.63** (127 tokens in 4.44 s) | 25.38 | 1424 (1423 in the KL run) |
| UD-IQ2_XXS, experts in VRAM | **74.20** (127 tokens in 1.71 s) | 95.30 | 1424 (1423 in the KL run) |

- Other runs of the same binary gave 84.6 to 85.7 tok/s for IQ2_XXS on three other prompts (63 tokens each, 0.74 s) and 25.2 to 28.6 for IQ4_XS. The spread is real run-to-run and prompt variation (and, for the IQ4_XS runs that overlapped CPU jobs of mine, contention); I give the single clean run above and do not average. No optimisation was done: one launch per op, one stream sync per token.
- KL runs: IQ4_XS 25.3 to 27.0 tok/s, IQ2_XXS 68 to 70 tok/s (teacher-forced).
- Memory: IQ4_XS dense 2016 MiB VRAM + 16640 MiB pinned host + 157 MiB state; IQ2_XXS dense 1699 MiB + experts 8880 MiB + 157 MiB state. The MTP block is not loaded.

## Gate failure and decision needed (UD-IQ4_XS)

What I did to localise it:

1. **Per-layer comparison** (`maavo-run --compare-ref`, 21 tokens, `bench/results/m2.2/gpu_forward_test.log`, ctest `gpu_forward`): argmax equal 21/21; layer 0 mixer_out rel-rms 0.020, ffn_out 0.011, then a smooth growth to about 0.17 at layer 39 (`l_last`). No layer jumps; no op is an outlier. A real bug in one op would show as a step at its layer.
2. **Emulation of the engine's numerics on the CPU reference.** I added `maavo-ref --emulate-maavo-quant`, which round-trips every quantised matmul input through exactly the GPU `quantize_x` scheme (int8 per 32 elements, fp32 scale amax/127, round to nearest even; F32/BF16/F16 weights untouched) and keeps everything else F32 on the CPU. Over all 10 chunks this gives mean KL **0.027164**, top-1 **96.341%**, against the engine's 0.027220 and 96.2335%. Per chunk they agree closely (table above). So the GPU engine reproduces "F32 reference plus int8 per-32 activations" to within 0.0002 mean KL; what remains is that quantisation.
3. **Is more activation precision enough?** `--emulate-maavo-quant2` (diagnostic only, two int8 terms per 32-block: the second quantises the residual, about 15 bits) on chunks 6 and 7: mean KL **0.0789 -> 0.0164**, top-1 **92.87% -> 97.56%** (`ref_emu_maavo_c6c7.log`, `ref_emu_maavo2_c6c7.log`). This is the CPU emulation only; no GPU kernel does it.

Conclusion: the shortfall is a property of the int8-activation scheme of M3.1 (dot4 on int8 x), not an engine bug. Whether this scheme reaches the HIP figure is largely down to which near-tied routing decisions flip, and this model amplifies the activation noise heavily (the M2.1 report measured Q8_K emulation at self-KL 0.126 on chunk 6). The M3.1 report justified int8 x by "it is what llama.cpp does, so the parity target already contains this error"; the measured result is that our version of it lands at about 1.25 times the HIP mean KL, on the gate's wrong side. IQ2_XXS happens to pass with the same kernels, so the gate outcome is not purely a function of the activation format.

Options (none implemented):
- (a) Two-term int8 activations in `quantize_x` and the dot loops (x = q1*d1 + q2*d2). Decode GEMV is weight-bandwidth bound, so the second dot4 pass reuses the weights already in registers; expected cost is ALU only, not bandwidth. Needs `XMeta`/buffer layout changes and edits in every policy in `gemv_common.h` plus the MoE kernels, with M3.1's tests re-run. Not measured on the GPU.
- (b) Keep int8 and re-state the gate (for example judge per chunk against the emulated floor). This changes the plan's tolerance, so it is not mine to do.
- (c) Hold decision until a mid-size experiment (per-16 blocks, or F16 activations in the router-adjacent GEMVs) is run. I did not try these.

## What was built

| Item | Files |
|---|---|
| Non-GEMV GPU ops (RMSNorm, hc algebra, F32/BF16 GEMV, IQ4_NL engram dequant, PLE inject, GDN conv + recurrent step with gated norm, QSA prep/pool/score/top-k/attention, router with top-8, shared-expert gate fused with hc combine, SwiGLU, argmax) | `src/kernels/hip/ops.hip`, host launcher `src/gpu/ops.h` |
| IQ2_XS and IQ2_S GEMV policies, LDS grids, three MoE instantiations (IQ2_XXS+IQ2_XS, IQ2_XS+IQ2_S, IQ2_S+IQ3_XXS) | `src/kernels/hip/{gemv_common.h,iq_lds_init.h,iq_tables_dev.h (generated),gemv_iq2_xs.hip,gemv_iq2_s.hip,moe_gemv.hip}`, `scripts/tools/gen_iq_tables_dev.py`, `src/gpu/{gemv.*,moe.*}` (`MoeKind` extended, `moe_kind_from_ggml`), `cmake/maavo_gpu.cmake` |
| Model runner | `src/engine/engine.{h,cpp}`: `Engine::open(GgufFile, EngineOptions)`, `eval(token, pos, host_logits, argmax)`, `reset`, `stats()`, `set_debug_hook`; dense weights in one VRAM arena; experts in VRAM, or pinned host read zero-copy; per-sequence KV, GDN state and PLE history |
| `maavo-run` | `src/tools/run/main.cpp`: greedy generation with the chat template and tok/s; `--kl-base` teacher-forced KL (mean/median/p99/p99.9/max, top-1); `--compare-ref` per-layer debug |
| Tests | `tests/test_gpu_ops.cpp` (ctest `gpu_ops`, 9 tests), `tests/test_gpu_forward.cpp` (`gpu_forward`), new cases in `tests/test_gpu_gemv.cpp` (`gemv_synthetic_iq2_xs`, `_iq2_s`) and `tests/test_gpu_moe.cpp` (`moe_real_experts_iq2_xxs`) |
| `maavo-ref` additions | `--generate N` (greedy decode after the prefill, prints ids), `--emulate-maavo-quant`, `--emulate-maavo-quant2` (diagnostics; `src/cpu/ref/ops.{h,cpp}` now takes an int mode, 0 off, 1 llama.cpp formats as before, 2 and 3 the new ones) |

## Tests

`ctest --test-dir build_gpu -R gpu_`: gpu_gemv, gpu_moe, gpu_ops, gpu_forward all pass (94 s total, `RUN_SERIAL`, skip with a reason if VRAM in use is above 1 GiB). The CPU suite `build_gpu/maavo_tests`: 192 ran, 0 failed.

- Each new op is checked against the matching `src/cpu/ref` op on real weights or activations (`ops_*`); `ops_qsa_attention` runs 2200 tokens with the last 149 sparse.
- The IQ2 GPU kernels: synthetic GEMV and real-expert MoE at layers 0, 23, 24, 31, 32, 39 against the F64 CPU dequant reference, rel L2 1.2e-2 to 1.7e-2 (the IQ4_XS experts give 1.1e-2 to 1.4e-2 in the same test, so this is the int8 activation rounding, not a kernel error), all passing the existing 3e-2 bound.
- `forward_vs_ref_iq4xs`: 21 tokens, argmax equal 21/21, worst layer rel-rms 0.1768, worst logits rel-rms 0.2433.

## Deviations and things outside the usual scope (please review)

- **IQ2_XXS is not an IQ2_XXS-only file.** Its expert tensors are IQ2_XXS (gate/up) with IQ2_XS down for layers 0 to 23, IQ2_XS/IQ2_S for 24 to 31, IQ2_S/IQ3_XXS for 32 to 39 (checked with `maavo-inspect`). The CPU reference had no IQ2_XS / IQ2_S dequant, so I added it to `src/core/quant` (`dequant.cpp`, `iq_tables.{h,cpp}` regenerated by `scripts/tools/gen_iq_tables.py`, fixtures from `scripts/tools/gen_quant_fixtures.py` appended without changing existing ones, two tests in `tests/test_dequant.cpp`). All 14 dequant tests pass. `plan_4_4` in `types.cpp` is left false for those types.
- I also edited `src/cpu/ref/ops.{h,cpp}` and `src/tools/ref/main.cpp` (above) and `CMakeLists.txt` (GPU block only).
- Experts in the engine: only the four type combinations above plus Q5_K x3 (MTP block, not loaded) have kernels. Any other combination throws "unsupported: no MoE kernel ..." with the types.

## Not verified / not done

- **KV is F16, not int8** (QSA KV and indexer caches). Int8 KV was the preference, F16 was allowed; I used F16 so that the cache can be compared directly with the reference's `--kv-f16` mode. Int8 KV is not built and not measured.
- Only the UD-IQ4_XS and UD-IQ2_XXS files were run. The 10-chunk gate is on 4096-token contexts; longer contexts are untested (max_ctx is 4096 in all runs; `ops_qsa_attention` covers 2200 tokens in the unit test only).
- The MTP block is not evaluated.
- No GPU measurement of the options in the gate section; their effect rests on the CPU emulation.
- The IQ2_XXS oracle was produced by the same reference code that is the oracle for IQ4_XS, so a shared semantic error in the reference would be invisible to both gates; M2.1 compared the reference with llama.cpp (floor 0.0218) and found no such error.
- Speed was measured once per mode on one prompt with an idle CPU; there is no repeat statistics.
- `bench/results/m2.2/oracle_iq2xxs_10chunks.kld` is about 10 GB; delete it if disk is needed (it is regenerated by `maavo-ref --model <IQ2 shard1> --kl-base bench/results/m2.3/ref-f32/base.kld --write-base <file> --chunks 10`).

## Commands

```
# IQ4_XS parity (GPU)
build_gpu/maavo-run --model <UD-IQ4_XS shard1> --kl-base bench/results/m2.3/ref-f32/base.kld --report bench/results/m2.2/kl_iq4xs_10chunks.json
# IQ2_XXS oracle (CPU) and parity (GPU)
build_gpu/maavo-ref --model <UD-IQ2_XXS shard1> --kl-base bench/results/m2.3/ref-f32/base.kld --write-base bench/results/m2.2/oracle_iq2xxs_10chunks.kld --chunks 10
build_gpu/maavo-run --model <UD-IQ2_XXS shard1> --kl-base bench/results/m2.2/oracle_iq2xxs_10chunks.kld --report bench/results/m2.2/kl_iq2xxs_10chunks.json
# numerics emulation on the CPU reference
build_gpu/maavo-ref --model <UD-IQ4_XS shard1> --kl-base bench/results/m2.3/ref-f32/base.kld --chunks 10 --kv-f16 --emulate-maavo-quant
# greedy text
build_gpu/maavo-run --model <shard1> --prompt "$(cat bench/prompts/chat_1.txt)" --n 64 --ids --quiet
build_gpu/maavo-ref --model <shard1> --tokens <prompt ids file> --generate 64 --kv-f16
```
