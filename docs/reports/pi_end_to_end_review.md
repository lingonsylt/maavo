# Pi agent latency on Maavo, 2026-12-22

Review of 0fb95d54baf22661367caea16a2ad3751d3cc034. No model run, GPU measurement, runtime change or change to Pi. All timings below come from earlier local records. The new comparison mode has CPU tests only.

## Where the client waits

[MEASURED, historical] I matched replay rows to the server summaries and checked the prompt and generated token hashes in the timing lines. These are sums in ms over follow-ups only, excluding turn 0 of each agent. The tool rows are subsets. The two workloads have different builds, sampling, output limits, session counts and prompt lengths. They describe where time went within each workload. They cannot establish a speed change between builds.

| Desktop workload | Turns | New tokens per turn | Server total | Setup | Prefill | Decode | Verify inside decode | Token callback inside decode |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Shorter appends, single agent | 66 | 272–951 | 185868.5 | 111.3 | 28711.2 | 156617.7 | 144122.073 | 103.889 |
| Of those, finished with tools | 35 | 300–949 | 67265.7 | 69.6 | 15013.5 | 51948.4 | 47681.956 | 27.802 |
| Larger appends, three agents taking turns | 12 | 1071–6591 | 28203.4 | 822.8 | 15974.4 | 11312.4 | 10219.843 | 4.896 |
| Of those, finished with tools | 9 | 1071–6591 | 18662.4 | 538.8 | 10699.8 | 7351.3 | 6582.029 | 2.539 |

Sources under `bench/results/` are `m7.21b/replay/B_940{0..5}/B_s1.jsonl` and `m9.17/desktop/grow1_s1.jsonl` with their adjacent server logs. The first uses the static cost table, T=1, 384-token limit and sessions off. The second uses session headers and a 128-token limit. There were 27 and 3 length stops respectively. Both are synthetic coding sessions, with zero queue time at the log's precision. Neither covers a slow reader or sustained contention. The first agent's file contents depend on the checkout. Use the same checkout for both arms.

[DERIVED] For the 66 follow-ups, the sum of client `wall_s` is 185.8880077180001539 seconds. The client starts before JSON serialization and reads to stream EOF. The server times from the complete request head through the response and some logging. Subtraction is not a network benchmark. JSON parse, API prep, template and tokenization total 4.7, 10.8, 0.5 and 69.6 ms respectively. The callback includes detokenization, output parsing and synchronous writes. It overlaps the decode column by definition. See `src/server/api.cpp` (run_generation, timing line) and `src/engine/spec.cpp` (emit, verify). Rewriting the HTTP stack has little support here.

## Review of proposed optimizations

1. **Test a smaller temporary workspace for short appends first.** [VERIFIED] `Prefiller::layout` sizes buffers for configured capacity C. Engine setup sizes the loan once using `required_bytes()`. `ExpertCache::lend` demotes occupied slots across the configured rows and `unlend` queues asynchronous restores. Both replay setups report 24 rows per layer at startup. All 66 shorter appends ran in one chunk and staged 320076 expert records in total. The counters do not say how many were missing solely because of the loan. Restores can be skipped or carried forward. The number of rows times 40 layers is not a transfer count or a latency saving. See `src/engine/prefill.cpp:380`, `src/engine/engine.cpp:2545`, `src/engine/expert_cache.cpp:593,756,778`.
2. **Target verification for longer answers.** It dominates the first workload. Before changing kernels, profile the actual N distribution and expert misses at desktop residency. The prep/hc-down fusion and GDN row split in the M7.14 design remain hypotheses. A gain in one phase can disappear elsewhere in the persistent kernel. Reject prompt lookup based on regex matches alone. It needs token-ID coverage on the same positions as MTP and exact sampling, rollback and catch-up tests.
3. **Avoid repeatedly resizing old screenshots.** [MEASURED, observational] In the local dashboard history for build `8d2b51cfa-dirty`, five streamed chat requests had images and `pf_images_encoded=0`. The three with one image recorded `image_resize_ms` of 40.335526, 41.222783 and 39.951308. The two with two images recorded 79.533699 and 81.184198. The history does not identify Pi or prove byte equality. [VERIFIED] `src/server/api.cpp:631` calls `load_image` for every image before queueing. `src/server/image_input.cpp:234` includes normalization and hashing in resize time. Only later does `src/engine/engine.cpp:3289` skip previously encoded images. Experiment with a bounded, exact-input CPU reuse path separately. Preserve malformed input rejection, EXIF notes, image IDs, cancellation and release of request buffers (`srv_img_memory_is_released`). Never key by dimensions or content hash alone. Measure retained RAM and text-only performance. No cache was added.
4. **Investigate large multi-chunk requests separately.** The 23594-token initial request in grow1 staged 36803 experts over six chunks. That is not a count of redundant transfers. Do not combine 8192-token chunks with `--prefill-stage 192` in the first experiment. `route_cap()` already makes the default 96 into 192 effective entries. Raising it to 192 allocates space for 384 and caps useful entries at 256. Larger chunks also borrow more slots and change checkpoint and cancellation boundaries. Check `pf_zero_copy` before changing stage capacity. Cross-chunk staging would require separate design review.
5. **Measure lost prefix reuse before retaining older checkpoints.** The first forks in grow1 had `restore_lcp=23549` and `restore_kept=20480`. In contrast, 65 of 66 shorter follow-ups kept the full reported common prefix. For a new session the true longest candidate may be hidden by checkpoint selection. Count that gap before changing retention and apply the same policy to live, parked and spilled continuations. A spilled session currently cannot source a fork. Keep the aligned GDN checkpoint rule.
6. **Keep cooperative launches.** The production and release serve scripts and replay wrapper explicitly pass `--coop`. The server binary's unflagged default does not describe that launch. The M7.18 microbenchmark is insufficient evidence to risk grid barrier progress. Do not change clocks, VRAM reserve, quantization, sampling or the concurrent scheduler to obtain a better number.

## First-round evidence and limits

[DERIVED] In `bench/results/m7.21b/s_2_static.log` and `s_3_static.log`, split M95R records at the chat request summary. For each request, subtract the median of rounds 9 onward with the same k from round 1, using draft_ms + verify_ms. All 36 requests per log start at k=3 and have a later match. The median differences are 55.53355 and 55.579275 ms. These are repeated nonstreaming prompts. This comparison controls k only. It does not isolate cache restoration or prove recoverable delay. In particular, the first draft uses a different catch-up history.

The older `scripts/bench/m94_first_n.py` compares `s[1:N+1]` with the rest, skipping the initial window. Its gap crosses a request boundary, but its window duration is useful. In `m9.4/r1/tr.server.log` all eight first windows have N=4. After the first eight windows of each request there are 395 N=2 and 359 N=3 windows and **zero N=4**. A same-size first-window excess is unavailable there. Do not apply a fixed first-round penalty or promise a 60 ms saving.

[DERIVED] The original pooled bins mix arms and repeated prompts. For 300–511, 512–699 and 4096–8191 new tokens the exact median engine-only times are 394.189, 446.413 and 1790.079 ms. The corresponding server prefill medians are 396.0, 449.3 and 1793.75 ms. No conversion of staged expert counts to serial PCIe delay is warranted.

## Proposed experiment, not run

Use an idle target with serving stopped, no competing job, and one lock hold. Capture the target profile, driver, runtime, power cap, clocks and command with the batch. Supply the actual desktop reserve from the launcher. Keep the same workgroup count, model, stage capacity and session policy in both arms. The existing switch changes capacity globally, so this is a screening experiment, not a proposed production setting.

```bash
set -eu
: "${RESERVE_MIB:?set to the desktop reserve for this session}"
out=bench/results/pi-short-$(date +%Y%m%d-%H%M%S)
mkdir -p "$out"
common="--sessions 4 --cache-reserve $RESERVE_MIB --wgs 52 --park-mib 2048"
a="$common --prefill-chunk 4096|MAAVO_M95B_ROUNDS=1"
b="$common --prefill-chunk 1024|MAAVO_M95B_ROUNDS=1"
export AGENTS=1 SESSIONS=1 TURNS=6 SEED=9400 MAXTOK=256 SYS_TOKENS=1500
export TOOLMIN=100 TOOLMAX=600 REPLAY_ARGS="--temperature 0"
scripts/gpu_run.sh bash -ec '
  uptime
  grep MemAvailable /proc/meminfo
  scripts/bench/agent_replay.sh "$@"
  uptime
  grep MemAvailable /proc/meminfo
' batch "$out" build_release "a1|warm|$a" "b1|warm|$b" "b2|warm|$b" "a2|warm|$a" > "$out/host.log" 2>&1
python3 scripts/bench/compare_replay.py "$out" --sessions 1 --turns "$TURNS" --end-to-end
```

- Check the startup loan size, same prompt and output hashes, usage, finish, decoded text and ordered tool payloads. Treat the first request separately from follow-ups. For the workspace question compare follow-ups with `pf_chunks=1` on both sides. A suffix below 1024 can still split because the starting grid is rounded down to 64. Use measured token counts. The tool size flags select files by byte size.
- Inspect `pf_staged`, `pf_zero_copy`, prefill, `timing.first_rounds` including k, client TTFT, first tool delta and wall time. Compare first rounds at equal k. If the loan shrinks without reducing staging or early decode time, deprioritize it. A faster smaller chunk alone does not establish causality. Confirm with a change that keeps the chunk grid fixed. Rerun without tracing for a timing decision.
- The comparator uses one summed wall observation per fresh server, with paired differences in seconds. The default remains decode ms per post-first token. A single pair gives no interval. Repeats of one workload establish repeatability only. For generalization average repeats within each independent prompt or seed before taking intervals. Discard contested batches. Check text decode and prefill separately for regressions.
- For a separate image experiment, pass the same `--mmproj` file to both arms and append `--tool-image bench/results/m11.3b/img/chart2072.png` to REPLAY_ARGS. The fixture generator is `scripts/study/m11_3b_images.py`. Check first-use and repeated-image times separately, including `image_resize_ms` and `pf_images_encoded`. The replay requires at least two subsequent requests after a completed tool call.
- Pi 1.11.0's local OpenAI adapter sends tool images in a user message after the tool results. Its agent loop awaits the finished response before executing tools and rejects truncated calls. An earlier partial tool delta alone does not start execution sooner. The replay opens a fresh HTTP connection per request and simulates tool results. It excludes Pi startup, tool execution, client rendering and idle time. It does not measure task completion in Pi.
- Before a runtime change is accepted, check the project parity gates, deterministic generation, speculation against plain, needles, prefix and session restore matrix, cancellation, image support, full tests and final paired benchmark. Keep the existing defaults until a gain survives those checks.
