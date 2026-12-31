# RUNBOOK: tests and quick benchmark

## ctest tiers

| command | what runs | time |
|---|---|---|
| `ctest -L quick` | the CPU tests plus `gpu_quick` | about 4 minutes |
| `ctest -L full` | the CPU tests plus every per-area GPU entry | about 30 minutes |

`gpu_quick` is ONE `maavo_gpu_tests` process with a curated, ordered subtest list (`MAAVO_GPU_QUICK_FILTER` in CMakeLists.txt). It has at least one GPU test per subsystem
(gemv, moe, ops, prefill kernels, sampling, window, spec, backend, forward, cache). It is a smoke tier, not a replacement for `full`: run `full` once on the final build.

Test engines that size themselves by the free VRAM leave room for the desktop, as `maavo start monitors` does (`tests/gpu_room.h`): what other programs hold plus 3072 MiB, at least 5120 MiB. They run on 52 workgroups. Tools that you start yourself need the same room as `--reserve`, or `--vram-room 3072`: with that the engine gives memory back when other programs need it. `MAAVO_TEST_RESERVE_MIB=512` and `MAAVO_TEST_WGS=60` test the headless settings, only for a card without a desktop. Using these settings on a display GPU can crash the compositor.

`scripts/gpu_run.sh` and `scripts/timing_run.sh` run their command in a control group that may not swap. The GPU reads the experts from host memory that the driver does not lock. While the kernel swaps out pages of it, the driver stops the queues again and again: replies take almost twice the time, and tests that take a minute time out after 15. If the wrapper reports that group as unavailable, timings are not valid.

Do not run GPU tests while a model server (maavo or Strata) runs. Go through `scripts/gpu_run.sh`, for example
`scripts/gpu_run.sh ctest -L quick` (from the build directory: `../scripts/gpu_run.sh ctest -L quick`). Keep one lock hold under about 15 minutes. `full` takes four of them; a job that is killed at a time limit can leave a test process behind that still holds memory, so check `pgrep maavo_gpu_tests` before the next one:

| `ctest -R` | measured 2026-12-31 |
|---|---|
| `^gpu_spec$` | 502 s |
| `^gpu_(cache\|prefill\|vision\|variant\|backend\|images\|sampling)$` | 372 s |
| `^gpu_spec_sampling$` | 523 s |
| `^gpu_(gemv\|moe\|ops\|forward\|window\|scheduler\|gemma4)$` | 349 s |

## Pull requests

GitHub tests every pull request, and again after each push to it (`.github/workflows/tests.yml`), unless it changes only Markdown files. Two jobs:

- **CPU tests:** the CPU entries of `ctest`, the tests of the benchmark scripts, and shellcheck on `install.sh`;
- **GPU code compiles:** the kernels, the programs and the GPU tests are built for gfx1101 with the pinned ROCm, but not run.

A green pull request therefore says nothing about GPU output or speed: GitHub has no such card. Run the GPU tests here, as described above, before a merge that touches the engine or a kernel.

## Keeping a kernel change

A change that makes a kernel faster is kept when all of these hold:

- the output is the same from run to run, and speculation is exact against plain decode of the same build;
- it passes the KL gate against `bench/results/m2.3/ref-f32/base.kld`: mean KLD at most 0.021615 and top-1 at least 96.590%. `maavo-run --kl-base` tests only the batched prefill; for decode kernels add `--prefill teacher --kl-window 4`, and run the old and the new kernels;
- the needles pass, and prefix reuse gives the same output as a full prefill;
- `kernels_unchanged_<engine>` is updated in the same commit (`scripts/tools/kernel_fingerprint.py update BUILD ENGINE`). It fails when the compiled code of an engine changes, also through a shared header. When it fails for an engine you did not mean to change, undo that, or run this list for that engine too;
- `kernel_lanes_<engine>` passes: no kernel reads a register of a lane that a branch has left out (`scripts/tools/lane_check.py`);
- a paired, interleaved A/B in one hold of the lock shows a gain whose 95% confidence interval excludes zero (for the prefill: `scripts/bench/prefill_ab.py`). Use `scripts/timing_run.sh`. One valid A B B A batch per mode is enough for effects of 0.5 ms per round or more.

## The kernels without the graphics card

`tests/emu` runs the compiled kernels on the processor: a `libamdhip64.so.7` that stands in for the real one and executes the gfx1101 instructions of the code objects. It works for every program of a build, with the whole model:

```
cmake --build <build dir> --target maavo_emu
scripts/build_run.sh scripts/emu_run.sh <build dir>/maavo_gpu_tests ^ops_
scripts/gpu_run.sh scripts/emu_run.sh <build dir>/maavo-long --model <file> --mode passes ...      # with the model: more than 4 GB of RAM
```

It never opens the graphics card, so it is the way to check a kernel while the card is in use, and the first run of a kernel that might hang. It needs Linux and a processor with AVX-512, as this PC has.

- What it finds: wrong results, addresses outside an allocation (it prints the instruction, the workgroup, the wave and the registers), reads of registers, LDS or memory that nobody has written (they are filled with garbage), workgroups that wait for each other for good.
- What a kernel costs at least: `MAAVO_EMU_STATS=2` prints, per workgroup, the clocks of the arithmetic units and of the LDS and the bytes it reads and writes, and the same per wave for the functions of the decode kernels. How to get a time from them: `Stats` in `tests/emu/program.cpp`. `best` is what the LDS would need if no two lanes asked a bank for different words at the same time; `3` lists the instructions that lose most to that.
- What it does not find: anything about waiting, caches and hazards, missing `s_waitcnt` instructions, the size of the pipelines. `rcp`, `sqrt`, `exp` and `log` are rounded correctly, the card is off by a bit now and then. So two builds can be compared bit for bit inside the emulator, but not the emulator with the card.
- Time: about 1.2 s for a pass of one token through the UD-IQ2_XXS model, 3.3 s for four tokens, 1 to 2 minutes for a prefill of 576 tokens. Tests that prefill thousands of tokens take too long. RAM: about 19 GB with that model and the default size of the card, 9000 MiB (`MAAVO_EMU_VRAM_MIB`).

A change still has to pass its tests on the card.

## When the GPU hangs

A persistent kernel can hang the graphics card. A GPU reset can interrupt the desktop and other applications. Get authorization and verify which DRM device corresponds to the affected GPU before using the system recovery procedure.

## Sampled-speculation test settings

`specsmp_spec_distribution_equals_plain` takes its sample count and MTP draft head from the environment: `MAAVO_SPECSMP_N` (default 500) and `MAAVO_SPECSMP_VOCAB` (default 8192, the quick settings).
The `full` ctest entry `gpu_spec_sampling` sets the production values, N 1000 and 32768 rows (src/models/qwen4/engine.cmake). The quick tier does not run that entry; its specsmp subtest (`specsmp_window_rows_follow_the_model`) uses the defaults.

## Running subtests directly

`maavo_gpu_tests <filter>`: a comma list of name substrings, run in list order; an item starting with `^` is a prefix (`^cache_`). `--list` prints nothing without a model; read the names from
`MAAVO_TEST(...)` in tests/test_gpu_*.cpp. Set `MAAVO_OPEN_PROFILE=1` to print the per-phase engine open timings.

## How engines are shared (tests/gpu_pool.h)

Subtests get an engine from a one-slot pool keyed by the options. A request with the same options returns the open engine after `Engine::reset()` (exact since M7.4c); other options close it first.
Two engines never coexist (VRAM, and RAM: a pinned expert store is 13 to 17 GB on a 30 GB machine). Subtests that test open/close or VMM cycles open their own engines through `gputest::open_engine`.

## Benchmark inputs

The long-context corpus in `bench/long/long_corpus.txt` combines the multilingual parity text with model specifications and technical reports. The Qwen4 tokenizer counts 363,861 tokens with BOS and escape processing disabled. The agent replay benchmark reads the checkout's documentation, starting with `AGENTS.md`.

Both inputs changed when the archived instructions were removed. For a comparison with an older build, run both builds against the same input files. Rerun the baseline if the original measurement used different inputs.

## Quick benchmark

`scripts/bench/quick.sh <build dir> [tag]` runs one engine process (`maavo-long --mode quick`): plain and adaptive-spec decode on chat_1, code_1 and math_1 (warm-up plus 2 counted runs),
16K batched prefill, and plain and spec decode at 32K depth. It prints one summary table and writes `bench/results/quick/<tag>/{run.log,summary.txt,open_profile.txt,info.txt}`.
It takes the GPU lock itself. Environment: `RUNS`, `N`, `QPREFILL`, `QDEPTH`, `MODEL`, `MTP_FILE`, `EXTRA`.
The spec output must equal the plain output (the `exact` column).

## Comparing two servers

`scripts/timing_run.sh scripts/bench/server_ab.py OUT 'COMMAND A' 'COMMAND B' --order ABBAABBA` starts the two servers in turns and gives each an agent session of 20 turns (`scripts/bench/agent_replay.py`). It prints the change of the time per token, of the prefill and of whole requests, with 95% intervals over the pairs of turns. A process takes about 40 s, so 12 of them fit into one hold. With 120 pairs the interval of the time per token is about 1.4% to each side, that of the prefill of later turns 0.5%.

## Comparing two builds of the decode kernels

`maavo-long --mode ab --ab DIR[,DIR]` loads other builds of the decode kernels (`decode_window_n1.co` .. `decode_window_n4.co`, `decode_mtp.co`; a directory needs only the objects that differ) beside the built-in ones and alternates between them pass by pass on the same state. Every counted pass has an uncounted one of the same build in front of it, because a build inherits what the one before it left in the caches. The word `full` instead of a directory stands for the built-in kernels with the full output head. The tool prints the difference per window size with a 95% interval and what a missing expert costs; `--prof` adds the time per phase, `--hash-logits` counts windows with other logits. The options are listed at the top of `src/models/qwen4/tools/long/main.cpp`.

## maavo-long state files

`maavo-long --mode depth ... --save-state <file>` writes the engine state (KV, recurrent state, positions) after the prefill; `--load-state <file>` restores it, so a long-context
measurement skips the prefill. The restored state gives bit-identical logits (checked by `maavo-long --mode statecheck` and the `window_state_roundtrip` subtest).
