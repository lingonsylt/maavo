# Short Pi turns on Maavo, 2026-12-23

Follow-up to the [end-to-end review](pi_end_to_end_review.md). The engine now uses a smaller temporary workspace by default when a whole run fits one chunk of at most 1,024 tokens and fewer expert-cache rows suffice. `MAAVO_PF_SHORT_LEND=0` restores the previous behavior. The [optional HTTP image cache](pi_image_reuse.md) is a separate change.

## Scope of the change

The configured chunk remains 4,096 tokens. The short layout uses the same score stride, tile counts, staging capacity, kernels, launch grids and checkpoint cuts. The threshold includes any tail re-evaluated to resume at a 64-token boundary. The short layout uses the top of the current lendable block. Its base and size must match the block below the KV rows. The rest of the cache can stay resident. The original layout is restored on return or exception. Restores still pending from a larger loan keep their empty slots reserved until the new loan ends.

Calls that run the image encoder still borrow the entire block. A short turn with earlier images can use the small layout if the engine already has their rows. Scheduler runs split into pieces, multi-chunk runs, configurations without slot lending and chunk capacities of 1,024 or less keep their existing behavior.

The `pf_scratch_bytes` counter is temporary workspace excluding staging. The allocation of the expert arena does not shrink. On this headless run the full layout needed 1,321,041,152 bytes and the short layout needed 330,745,088. The startup line lists the maximum loan, 24 rows per layer.

## Workloads

Each arm starts the same server binary, runs one single-agent HTTP replay and then launches a new Pi process. Neither timer includes loading Maavo.

* The HTTP client streams four requests. The first is a 1,837-token prompt, followed by 467, 237 and 671 new tokens according to the server's prompt and reuse counts. It includes client serialization through stream EOF. Tool results are synthetic repository files. The client does not execute the generated commands.
* The installed Pi 1.11.0 CLI uses an isolated directory and the local OpenAI-compatible endpoint. It reads a fixed three-page report using only the supplied `next_page` tool. The timer includes launching Pi, three tool executions, the final answer and exiting. No user sessions or credentials are loaded. The four requests have 300, 293, 293 and 298 new tokens. This benchmark uses greedy sampling with thinking off. It omits interactive terminal rendering, network services and real tool latency.
* The comparator checks the full synthetic replies including ordered tool arguments, usage, prompt hashes, generated token hashes and round counts. Pi must finish all three calls in order and return the expected codes. Each Pi turn must have identical prompt and output token hashes, counts and decode rounds across arms.

## Results

[MEASURED] `bench/results/pi23/final1`, one GPU lock, order A1 B1 B2 A2 A3 B3. A disables the small layout and B uses the new default. Peak logged one-minute load 1.72. No build ran during the measurement. SHA-256 of `maavo-server` in all six processes was `2eeb0c69ae2c5942739b5f977fa6694875bc129fba5c2ad236ed1745f4ae1c97`.

| Pair | Pi A, ms | Pi B, ms | Pi saved, ms | HTTP replay saved, seconds |
|---|---:|---:|---:|---:|
| 1 | 1635.054632 | 1371.576534 | 263.478098 | 0.20740809599919885 |
| 2 | 1602.129871 | 1375.661697 | 226.468174 | 0.1837579020029807 |
| 3 | 1598.649450 | 1372.469551 | 226.179899 | 0.18792975299948012 |

[DERIVED] The paired 95% t intervals for time saved, from `compare_replay.py`, were [185416211.73726574, 292001235.5960676] ns for the entire Pi CLI task and [0.16167045789626205, 0.2243933761048444] s for the HTTP replay. Each pair repeats the same task. Pi starts in the server that just ran the HTTP replay of its arm, so the two results are not independent. These intervals describe repeatability on this headless machine. They do not predict how often a real agent will receive short tool results.

[DERIVED] As a share of wall time, Pi saved 16.1%, 14.1% and 14.2%, and the four-turn HTTP replay 3.5%, 3.1% and 3.2%. The Pi share is large because its replies have only 4 to 14 tokens. The saving per short request is roughly fixed, so a turn with a longer reply gains a smaller share. Each of the nine HTTP follow-ups was between 50.3 and 78.5 ms faster. The initial turn, which keeps the full layout, changed by −2.9, +4.0 and +5.9 ms.

[MEASURED] Pair 1 overstates the Pi saving. In a1, parking the replay session before Pi's first request took 49.896 ms (`park_ms`), against 25.158 to 25.731 ms in the other five arms, and 40.375 ms of it was host memory allocation. That is unrelated to this change. Pairs 2 and 3 (about 226 ms) are the typical result.

[DERIVED] Summing Maavo's four `req_total` fields per Pi run gives savings of 257.3, 225.2 and 226.4 ms respectively. The corresponding change in elapsed time outside those server intervals (B minus A) was −6.178098, −1.268174 and +0.220101 ms. That remainder includes process startup, tool calls, transport and the different timer boundaries. It does not isolate a Pi bottleneck. The measured improvement is largely accounted for inside Maavo.

The tool, token, reuse and round checks passed. Pi returned `maple river stone` in every process. It generated 14, 14, 14 and 4 tokens. The HTTP replay generated 85, 140, 241 and 79. All four Pi requests used the small layout in B. In the HTTP replay the initial turn kept the full layout, and all three follow-ups in B used the small layout.

[MEASURED] Expert records staged on the three HTTP follow-ups fell from 2,410, 2,019 and 2,579 to 1,900, 1,543 and 2,057 in every pair. The initial request stayed at 3,256 records. All these requests used one prefill chunk with no routed experts left on the zero-copy path (`pf_zero_copy=0`).

[DERIVED] The three HTTP follow-ups together saved 94.166, 93.632 and 93.990 ms of engine prefill and 114.0, 86.7 and 90.0 ms of decode in pairs 1, 2 and 3. The reduction in decode includes time waiting for the GPU. These measurements do not separate the cost of restoring the borrowed rows from other work on the GPU. No generated token was removed to obtain the improvement.

### Monitors mode

[MEASURED] `bench/results/pi23/monitors1`, the installed binary (SHA-256 `172595644a6d079ef6f20e916c29cfa6d31dd891bb8d1bbaad11ca19eecf5475`) with the launcher's monitors settings: 52 workgroups, 5,120 MiB reserve, 2,048 MiB parking, 119 slots per layer. Same order and workload type, peak logged one-minute load 1.75, all identity checks passed. No monitor was connected and no desktop session drew on the card, so the load of a real desktop is missing.

| Pair | Pi A, ms | Pi B, ms | Pi saved | HTTP replay saved, seconds | Share of the replay |
|---|---:|---:|---:|---:|---:|
| 1 | 2143.631297 | 1893.319154 | 11.7% | 0.21842802700302855 | 3.2% |
| 2 | 2142.509302 | 1897.563601 | 11.4% | 0.1884998489949794 | 2.7% |
| 3 | 2136.045864 | 1885.228329 | 11.7% | 0.2057817620025162 | 3.0% |

The nine HTTP follow-ups were 63.3 to 73.5 ms faster. Their replies had 81 to 157 tokens. The paired 95% t intervals for time saved were [240607663.62375325, 256775922.37624675] ns for Pi and [0.1669123321779932, 0.24156075982235622] s for the replay.

### Checks and exclusions

The GPU parity test compared the full layout with two short-layout runs on the same engine. Each run made seven short and three full loans. KV growth retired five rows. All 12 logit blocks per run were byte-identical, and greedy tokens, MTP drafts, cuts and replay lengths matched. The test also checks the pointer audit. The scheduler, cancellation, park, spill and image suites passed. A separate `maavo-run --prefill-ab MAAVO_PF_SHORT_LEND:0:1` check with a 1,536-token chunk exercised both switch values. Both arms selected token 748 at 1,024 tokens and token 10016 at 1,025.

The earlier build with the feature explicitly enabled passed the reference check at 20,470 scored positions (mean KLD 0.012239, top-1 97.6063%) and a five-turn prefix replay (all identical). Those long prompts exercise the unchanged full layout. The direct parity test and Pi comparisons exercise the changed path.

The baseline is the same new binary with the switch off. The previously installed binary was not timed against it. The timed follow-ups evaluated 237 to 671 new tokens. The 1,024-token toggle check showed no clear gain, so no speedup is claimed near the threshold.

Discarded the initial truncated tool call, batches above load 3 and incomplete screens. They contribute no timings here. A switch initially read only at engine open would have made both arms of the in-process benchmark identical. The implementation now reads that switch for every prefill and logs both settings. The HTTP comparison uses a fresh process for each arm.

All 23 test groups of the measured build passed, and `m68_check.sh needle` found 6 of 6 facts at 32,768 and 65,536 tokens.

The binary linked into `build_release` afterwards (SHA-256 `172595644a6d079ef6f20e916c29cfa6d31dd891bb8d1bbaad11ca19eecf5475`) is not byte-identical to the measured one. A comparison of the object files found two differences: a constant derived from the build time in `engine.cpp`, and the reason text of HTTP status 202 that separate work had added to `http.cpp`. The GPU code objects are identical.

## Reproduction on the target

With serving stopped, the measured build was a Release GPU build with `MAAVO_REF_MARCH=znver4`. Base commit `17f6fdff9fcf02a72db6f1b019be235ec8a5dbeb` plus this change. RX 7800 XT, Linux 7.3.10-1-cachyos, ROCm SDK 7.13.0, GNU C++ 16.2.1, automatic clock policy, power cap 212000000 µW. Per-arm manifests are under `bench/results/pi23/` alongside logs of the command, uptime, load, available memory, clock states and process samples. All 38 GPU code objects match the original build. Headless, regular UD-IQ4_XS, int8 KV, 60 workgroups, 185 slots per layer at 758 MiB reserve, four sessions, 4,096 MiB parking, BF16 vision projector, adaptive k=3 and a 32,768-row MTP head. Determine the reserve for the current machine before running.

```bash
set -eu
out=bench/results/pi-followups-$(date +%Y%m%d-%H%M%S)
mkdir "$out"
reserve=$(scripts/maavo.sh start headless --dry-run | awk '/reserve /{print $(NF-1)}')
[[ $reserve =~ ^[0-9]+$ ]]
projector=("$HOME"/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/mmproj-BF16.gguf)
test -f "$projector"
common="--sessions 4 --cache-reserve $reserve --wgs 60 --park-mib 4096 --mmproj $projector --profile headless"
a="$common|MAAVO_PF_SHORT_LEND=0"
b="$common|"
export AGENTS=1 SESSIONS=1 SESSION_HEADER=1 TURNS=4 SEED=9400 MAXTOK=384 SYS_TOKENS=1500
export TOOLMIN=100 TOOLMAX=600 REPLAY_ARGS="--temperature 0" PORT=18191
export ARM_START_LOAD=1.18 PI_TOOL_LOOP=1
unset MAAVO_PF_SHORT_LEND MAAVO_IMAGE_REUSE
export PATH="$HOME/.local/bin:$PATH"   # the installed pi
scripts/gpu_run.sh bash -ec '
  uptime
  grep MemAvailable /proc/meminfo
  scripts/bench/agent_replay.sh "$@"
  uptime
  grep MemAvailable /proc/meminfo
' batch "$out" build_pi23 "a1|warm|$a" "b1|warm|$b" "b2|warm|$b" "a2|warm|$a" "a3|warm|$a" "b3|warm|$b" > "$out/host.log" 2>&1
python3 scripts/bench/compare_replay.py "$out" --sessions 1 --turns 4 --pairs 3 --end-to-end
```

For the earlier image-only test, disable the Pi loop and use two pairs (omit a3 and b3). Set `MAAVO_PF_SHORT_LEND=0` in both arms. Vary `MAAVO_IMAGE_REUSE` between 0 and 1 and append `--tool-image bench/results/m11.3b/img/chart2072.png` to REPLAY_ARGS. The fixture generator is `scripts/study/m11_3b_images.py`.
