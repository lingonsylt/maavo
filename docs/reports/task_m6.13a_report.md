# Task M6.13a report: why desktop prefill is slower than the benchmarks

Research only, 2026-12-22. Nothing was built, run on the GPU, or edited except this file.
[MEASURED] = read from a log. [ESTIMATE] = arithmetic, shown. [INFERRED] = follows from the code plus measurements, not directly observed.

## 1. Answer

**The staging buffer is too small for the desktop's cache size.** It holds 96 experts per layer (`prefill_stage_experts = 96`, `engine.h:59`).
- Headless, about 96 or fewer experts per layer are missing from VRAM, so every routed one is staged with one PCIe copy.
- On the desktop, 166 are missing. The first 96 routed ones, in expert-ID order, are staged. The rest are read over PCIe directly by the GEMM kernels ("zero-copy").
- One overflow expert costs about 0.474 ms per layer and chunk [MEASURED slope, section 4]. One copy costs 0.0599 ms, so an overflow expert is about 7.9 times as expensive.
- Overflow accounts for about 6.6 s of a 12.3 s prefill [ESTIMATE].

**The two staging buffers are no longer both needed.** With route-aware staging (the default since M6.6a), layer l's copy starts only after layer l−1 has finished. One buffer of 192 can use the memory that now holds two of 96, at no VRAM cost. Predicted time for 23,815 tokens: 12.3 s to between 6.6 and 7.7 s [ESTIMATE].

**The link is not the limit.** Copying all 166 missing experts once per layer takes 398 ms per chunk. A desktop chunk takes about 2,000 ms.

**`--wgs` does not affect prefill.** It only sizes the persistent decode grid (`engine.cpp:1918`, `:2197`), and the measured times agree (section 3).

The gap is also larger than the task states. The latest benchmarks (M6.10) are 4,629.8 tok/s at 16K and 4,563.8 at 32K, not 3,100 (`bench/results/m6.10/final_16k.log`, `final_32k.log`).

## 2. Sizes used

| Quantity | Value | Source |
| --- | --- | --- |
| Expert record | 1,703,936 B (1.625 MiB) | 16640 MiB pinned / (40 x 256), `m6.10/final_16k.log` |
| One slot row, 41 layers | 66.6875 MiB | 40 x 1.625 + 1.6875 (block 40: (17072 − 16640) / 256) |
| H2D copy bandwidth | 28.44 GB/s | `task_m0.2_report.md:26` |
| One expert copy | 0.0599 ms | 1,703,936 / 28.44e9 |
| Prefill scratch, chunk 4096, ctx 131344 | 1260 MiB | journal; my layout arithmetic gives 1259.8 |
| Staging, 2 x 96 | 312 MiB | 192 x 1.625 |
| Slot rows lent | 24 | (1259.8 + 312) / 66.6875 = 23.57, rounded up |

Experts missing per layer during prefill = 256 − (slots − 24):

| Setup | Slots after KV growth | Resident | Missing | Above the cap of 96 |
| --- | --- | --- | --- | --- |
| Benchmark, 16K (lends 20) | 196 | 176 | 80 | 0 |
| Server, headless | 184 | 160 | 96 | 0 |
| Desktop, 4096 reserve | 130 | 106 | 150 | up to 54 |
| Desktop, 5120 reserve | 114 | 90 | 166 | up to 70 |

"Up to", because a chunk does not route to every expert. Replay chunks of 4096 tokens routed to 240.76 of 256, and to 87.17 of 97 missing ones (`bench/results/m6.6a/touch_replay.txt`, my averages over 280 rows).

## 3. Journal data

`journalctl --user -u maavo-server`, 255 timing lines when last read. The first is from 2026-12-21, so **the journal has no 188-slot timing lines**. Headless server data below comes from `bench/results/`.

Long prompts, nothing reused. Medians, ms:

| Tokens | Slots | Reserve | wgs | N | Engine [min, max] | sync | touch | prep | tok/s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 17881 | 116 | 5120 | 52 | 9 | 9286.0 [9008.6, 9903.5] | 9152.9 | 44.4 | 90.3 | 1925.6 |
| 23815 | 114 | 5120 | 40 | 9 | 12337.7 [12269.8, 12426.0] | 11943.6 | 226.8 | 128.9 | 1930.3 |
| 23815 | 114 | 5120 | 52 | 5 | 12345.4 [12297.5, 12421.5] | 11951.6 | 225.2 | 130.6 | 1929.1 |
| 23815 | 130 | 4096 | 40 | 1 | 10468.7 | 10099.4 | 218.4 | 112.8 | 2274.9 |
| 23815 | 130 | 4096 | 52 | 5 | 10523.9 [10468.5, 10757.7] | 10132.2 | 227.1 | 128.3 | 2262.9 |
| 23818 | 115 | 5120 | 40 | 9 | 11324.2 [11049.3, 11889.5] | 10890.1 | 126.6 | 302.2 | 2103.3 |
| 23818 | 115 | 5120 | 52 | 5 | 11033.5 [10857.8, 11467.9] | 10764.6 | 45.5 | 149.4 | 2158.7 |
| 23818 | 131 | 4096 | 52 | 5 | 9320.3 [9237.5, 9597.2] | 9088.0 | 45.9 | 68.8 | 2555.5 |
| 23828 | 114 | 5120 | 52 | 1 | 12860.0 | 12511.8 | 203.5 | 107.6 | 1852.9 |
| 22461 | 115 | 5120 | 40 | 1 | 13262.5 | 11227.5 | 215.5 | 434.6 | 1693.6 |
| 25132 | 114 | 5120 | 40 | 1 | 14993.9 | 13629.9 | 310.6 | 254.5 | 1676.2 |
| 25132 | 112 | 5120 | 52 | 1 | 15052.5 | 13519.0 | 278.6 | 480.9 | 1669.6 |

- **Workgroups:** 40 against 52 at 23,815 tokens is 12337.7 against 12345.4 ms. No effect.
- **Slots:** 16 more slots save 1.7 to 2.0 s.
- **`pf_head_ms`** (1348.4, 751.3 and 730.4 ms in the 22461 and 25132 rows) is not head compute. When logits are requested, the code synchronises the stream inside that timer (`prefill.cpp`, the `pieces` loop in `chunk()`), so it is the GPU wait for the last chunk.
- **23815 against 23818** is nearly the same text, sent again after several replies about it. It is about 1.0 s faster with one more slot, which explains only about 0.11 s. The likely reason is that the cache had adapted to the text; not isolated.

Example (12-22, the request in the task):
`02:57:51 serve.sh[22079]: [req 7] timing ... pf_engine_ms=12860.043 pf_chunks=6 ... pf_lend_ms=0.060 ... pf_prep_ms=107.596 pf_enqueue_ms=7.682 pf_touch_ms=203.493 pf_head_ms=0.017 pf_sync_ms=12511.848 pf_hook_ms=28.210 pf_unlend_ms=0.008`

Headless server on the replay prompt (23,673 tokens, 184 slots, M6.7 build, before the M6.8 to M6.10 gains): 6661.0, 6517.5 and 6502.6 ms, or 3554 to 3641 tok/s (`bench/results/m10.6c/replay_planner*/`).

### Short prompts are also slow

| New tokens | Reused | Slots | N | Median ms | Path |
| --- | --- | --- | --- | --- | --- |
| 27 | 64 | 119 | 3 | 373.1 | zero-copy |
| 39 | 0 | 119 | 24 (wgs 52) | 502.4 | zero-copy |
| 67 | 0 | 119 | 9 (wgs 52) | 199.3 | staged |
| 91 | 0 | 119 | 12 (wgs 52) | 214.2 | staged |

Chunks under `prefill_stage_min = 48` tokens read every missing expert zero-copy. On the desktop, 39 tokens take 2.5 times as long as 67. Reusing 64 of 91 tokens is slower than recomputing all 91. The limit of 48 was settled at 188 slots, not at 119.

## 4. Where 12.3 s goes (23,815 tokens, 114 slots, 6 chunks, 40 layers = 240 layer-chunks)

| Part | ms | Basis |
| --- | --- | --- |
| Compute at the benchmark rate | 5,218 | [ESTIMATE] 23815 / 4563.8 tok/s |
| Staging 96 experts, visible part | 356 | [ESTIMATE] (5.75 − 4.27) x 240 |
| Overflow reads | **about 6,613** | [ESTIMATE] remainder |
| Host gathers before each chunk (`pf_prep`) | 130.6 | [MEASURED] |
| Checkpoints (`pf_hook`) | 27.8 | [MEASURED] |
| Slot lending (lend + unlend) | under 7 in the lines checked | [MEASURED] |
| Engram page-in for the next chunk (`pf_touch`) | 225.2 | [MEASURED], overlaps GPU work, not added |

- **4.27 ms** is the work that can hide the copy: gate/up for resident experts plus the shared expert. (609.9 + 57.6) / 160 x 0.8483 + 116.8 / 160, using the 16K phase table and the top-90 share of the usage profile.
- The remainder also contains anything else that differs on the desktop: display load, a different text, less full tiles. The logs cannot split these.

**Two estimates of the overflow cost agree:**
1. Slope between 114 and 130 slots, same prompt: (11944.35 − 10122.68) ms of sync / (16 x 240) = **0.474 ms** per expert. The 23,818-token prompt gives 0.443.
2. Remainder above: about 159 routed missing experts [ESTIMATE from the profile] − 96 = 63 overflow. 6613 / (63 x 240) = **0.437 ms**.

**Why so expensive [INFERRED].** Each GEMM tile of up to 128 rows reads the expert's weights itself, so an expert with several tiles is read several times. Tile counts alone do not explain 7.9 times: missing experts average 1.47 tiles in the replay data. Small uncached PCIe loads and stalled workgroups are the likely rest; not measured. M6.1 saw the same effect with no staging at all: 272 tok/s.

**Supporting evidence:** M10.4 went from 188 to 153 slots and lost 31% of prefill (`task_m10.4_report.md:42`). That step also crosses the cap: 256 − (153 − 24) = 127 missing.

### PCIe volume per chunk

| Case | Experts x layers | GB | At 28.44 GB/s |
| --- | --- | --- | --- |
| Benchmark, 16K (8885 staged over 4 chunks) | 2,221 | 3.78 | 133 ms |
| Desktop, staged part only | 96 x 40 | 6.54 | 230 ms |
| Desktop, all missing experts once | 166 x 40 | 11.31 | 398 ms |
| Desktop, measured chunk time | | | about 2,030 ms (12,177 / 6) |

### Cold engram pages

These are a side issue. `pf_prep` is normally 63 to 130 ms per long prompt. The worst case was 723.278 ms with 12,700 major faults (`serve.sh[31190] [req 11]`), about 6% of that request.

## 5. Ranked improvements

Gains are for 23,815 tokens on the desktop at 114 slots. Items 3 and 4 attack the same remaining 1.26 s, so their gains do not add up.

### 1. One staging buffer of 192 instead of two of 96
- **Gain [ESTIMATE]:** 12.3 s to 6.6–7.7 s, about 3,100 to 3,590 tok/s.
  - Best case: 5218 + (159 x 0.0599 − 4.27) x 240 + 158 = 6,638 ms.
  - Nothing hidden: 5218 + 159 x 0.0599 x 240 + 158 = 7,663 ms.
  - Cross-check from the headless replay: 6517 x 0.935 (M6.8) + (159 − 87.17) x 0.0599 x 240 = 7,127 ms.
- **Change:** in route mode, drop the `il & 1` buffer offset and pass `2 * stage_cap` to `pf_stage_plan` and `gridB`. Keep two halves for `MAAVO_PF_RSTAGE=0`.
- **Coverage:** 192 is enough down to 88 slots. With the KV fully grown at 128K the cache has about 92 (119 − 1802 / 66.69), so 188 are missing.
- **Why it is safe:** `ev_plan` is recorded on the main stream after all of layer l−1's kernels, and the copy waits for it. The M6.6a report (section 3) states the same ordering.
- **Risk:** low. Results should be bit-identical. `cache_prefill_route_stage_exact` relies on overflow at 64 slots and needs a smaller staging setting to keep covering that path.
- **Files:** `src/engine/prefill.cpp`, `tests/test_gpu_cache.cpp`.
- **Cheapest test:** no code. `--prefill-stage 176` gives two buffers of 176, lends 28 rows instead of 24, and removes the overflow (170 missing).

### 2. Stage short chunks too on the desktop
- **Gain [ESTIMATE]:** about 300 ms per short turn (502.4 − 199.3, assuming 39 tokens staged cost no more than 67).
- **Risk:** low. At 188 slots, staging below 48 tokens was 0.9 to 1.6 ms slower or unresolved (M6.6a), so the limit may need to depend on the slot count.
- **Files:** a flag today (`--prefill-stage-min`); a default in `engine.h` or `scripts/maavo.sh` later.
- **Cheapest test:** `--prefill-ab MAAVO_PF_RSTAGE_MIN:48:1` with 27 and 39 tokens at 119 slots.

### 3. Copy one layer ahead
- **Gain [ESTIMATE]:** at most 1.26 s after item 1: (9.53 − 4.27) x 240. The copy (9.95 ms for 166) fits inside one layer-chunk (about 22 ms in the benchmark).
- **Risk:** medium. It needs two full buffers (about 4 more slot rows), and the copy shader slows other kernels. The old look-ahead path was 26.72 ms slower per 4096-token chunk at 86 missing experts (M6.6a).
- **Files:** `src/engine/prefill.cpp`; the old path already does this.
- **Cheapest test:** no code. `--prefill-stage 176 --prefill-ab MAAVO_PF_RSTAGE:1:0`.

### 4. 8192-token chunks for long prompts
- **Gain [ESTIMATE]:** about 0.96 s after item 1. Visible copy time falls from 1,262 to 306 ms: (185 x 0.0599 − 2 x 4.27) x 120.
- **Risk:** medium to high.
  - Scratch grows to about 2,519 MiB; with a 312 MiB buffer that lends 43 rows.
  - Cancellation is checked half as often, and checkpoints land only on multiples of 8192.
  - Rounding may change, so the KL gate is needed.
  - Compute efficiency at 8192 is unmeasured.
- **Files:** `src/engine/prefill.cpp`, `src/engine/engine.cpp`.
- **Cheapest test:** flags only, `--prefill-chunk 8192 --prefill-stage 192` (lends 48 rows, 190 missing).

### 5. Gather the next chunk's rows while the GPU works
- **Gain [ESTIMATE]:** up to about 130 ms, and most of the cold spikes (up to 723 ms seen).
- **Change:** `touch_next()` already reads these rows but discards them. Write them to a second pinned buffer instead (about 134 MB of RAM: 4096 x 8192 x 4).
- **Risk:** low, apart from the pinned RAM on a machine with 4 to 6 GB available.
- **Files:** `src/engine/prefill.cpp`.
- **Cheapest test:** none needed; `pf_prep_ms` already bounds the gain.

### 6. Size the score buffer by position, not by maximum context
- **Gain [ESTIMATE]:** about 58 ms after item 1 (4 rows x 0.0599 x 240), about 455 ms without it. At 24K positions scratch falls from 1,259.8 to 960.8 MiB, so 20 rows are lent instead of 24.
- **Value:** mainly makes item 4 cheaper.
- **Risk:** medium, because the lent area would vary per request.
- **Files:** `src/engine/prefill.cpp`, `engine.cpp`, `expert_cache.*`.

### Not worth doing
- **Separate prefill workgroup count:** prefill does not use `--wgs`.
- **Choosing which experts stay resident for a long prefill:** once overflow is gone, each routed missing expert costs one copy however popular it is. It matters only if item 1 fails.
- **Staging the busiest experts first:** useful only if overflow remains. The plan currently picks by expert ID.
- **More slots:** the 4096 MiB reserve was already rejected for lack of free VRAM.

## 6. First experiment

One lock hold, server stopped, isolated run. It emulates the desktop cache size and needs no build. `code_corpus.txt` routes more like real traffic than the default text.

```bash
export M65_OUT=bench/results/m6.13; mkdir -p $M65_OUT
scripts/gpu_run.sh bash -c '
for a in "a1 96" "b1 176" "b2 176" "a2 96"; do set -- $a
  scripts/bench/m65_run.sh build_release stage_$1 --ctx 131344 --cache-slots 119 --prefill-stage $2 \
    --bench-text bench/results/m6.6a/code_corpus.txt --prefill-bench 23808 --runs 2 --prefill-prof
done'
```

- **Confirms:** "left zero-copy" drops from thousands to 0 or near it, and the time falls by several seconds.
- **Kills:** zero-copy is already near 0 with 96, or it drops and the time barely moves.
- It also gives the first phase table at the desktop cache size.
- `maavo-run` loads no MTP block here, so slot rows and lending differ slightly from the server.

If confirmed, restart the desktop server with `--prefill-stage 176` as a stopgap (costs 4 more lent rows, prefill only) and build item 1.

## 7. What the logs cannot show

- **Staged and zero-copy counts.** The server line does not print them, though `PrefillStats` has both. The overflow is inferred from slot counts and the slope. Adding `pf_staged` and `pf_zero_copy` to the line would settle it.
- **Time per phase on the desktop.** No profiled run exists at these cache sizes.
- **Cost of the display.** No headless run at 114 slots exists, so it is part of the remainder in section 4.
- **Fixed cost per chunk.** The prompts differ in text, so a fit of time against length is not reliable.
- **Why one overflow read costs 7.9 copies.** Needs a trace or a small kernel test.
- **Text effects.** Benchmark, replay and desktop prompts are different texts.
