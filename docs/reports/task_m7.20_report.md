# M7.20 — Specialize speculative verification by window size

Base `309d23e`, RX 7800 XT, amdgpu on Linux 7.3.7-2-cachyos, HIP headers 7.13.99004, automatic clocks, 212000000 µW power cap. Raw files are in `bench/results/m7.20/`. All runs used the GPU lock with both servers stopped.

Adaptive greedy decode improved in all eight paired comparisons. The fixed two-draft sampled gain was smaller and also held in all eight pairs. The 95% timing intervals exclude zero for both modes and all three verification sizes at depth 4096. The measurements cover engine decode and verification. HTTP throughput and generation speed at 32K and 128K were not measured.

## Change

A speculative verification window evaluates a pending token and one, two or three drafts. The engine selects a separate GPU kernel for each size. The optimized kernels use that size at compile time. Each token selects eight experts from a layer of 256. The workgroup needs an ordered list of distinct experts, a mapping from each route to its position in that list, and a mask of the tokens each expert serves.

Previously, the first wave searched 32 lanes for earlier occurrences. After a workgroup barrier, another loop scanned the mapping for every distinct expert to form its token mask. The new path uses one wave ballot for active lanes, eight for the bits of the expert ID and one for first occurrences. Intersecting the matching bit sets with the active lanes gives all occurrences of an ID. The lowest set bit is its first occurrence. Counting earlier first occurrences preserves the original ordering. Each group of eight bits corresponds to one token, so the first occurrence can also write the token mask and snapshot the same checked expert pointers. One barrier publishes the result. No floating-point operation changes.

`eval_window` validates the number of tokens, stores it in `tk.ntok` and uses exactly that number to select `wfn[n - 1]` or `wfn_ns[n - 1]`. The speculative kernels already have that number as a template argument, but much of the code still used the runtime parameter. Making the number available at compile time lets the compiler simplify the indexing, loop bounds and divisions throughout the window. This does not change host dispatch, draft selection or arithmetic order.

Only the speculative module uses the constant window size throughout the kernel and the ballot union in the gate/up phase. No alignment attributes or quantizer changes remain. The plain, IQ3, multi-session and draft entry points keep their original code paths.

Baseline SHA256 `5e7d00c8dec2a622149e3fc82d2b42131720832a3eee7c7d961e116d3715092b`. Release SHA256 `f91f9abd8126eaf8d9d0caa396755a282e962aad7841d8c8fcb0ca8b076561fd`. Only `decode_window_spec.co` changed in the set of 25 release code objects. Its executable text matches the selected trial. See `base.sha`, `ship.sha`, `ship.text` and `fixedballot.text`.

For the logit check, the M7.19 harness loads both modules in an IQ4_XS engine. At each position it evaluates a window, rolls back, then repeats the window with the other module. Which module runs first alternates. The test covers 12 cycles of N=2,3,4 in every case.

The final kernels reproduced every argmax ID and every byte of 1944 logit rows with 60 and 40 workgroups across all three prompts at 64, 4096 and 32768 tokens. See `ship-exact.log` and `ship-exact40.log`. A standalone GPU test matched an independent CPU calculation for 13056 synthetic expert unions, including every union size for two, three and four tokens, shuffled token order and shuffled ranks. It checks ordered IDs, route indices, count and masks. The model tests cover the pointer loads. The plain decode and prefill GPU objects are unchanged, so the prior KL and needle measurements were not repeated.

## Release decode timing

The replay executable uses the same engine options in both arms, with one speculative module override per process. It generates 96 tokens from each of chat_1, code_1 and math_1 at fixed k=2 (temperature 1, top-k 20, top-p 0.95, seed 9300) and with adaptive greedy drafting. For each prompt and mode, the first response warms the cache, then the next two are timed. They must reproduce the first response token for token. The driver also compares the token IDs across every process. It records binary and module hashes and checks that the specified module loaded. The arms alternate AB, BA under one GPU lock.

Each sample is the mean decode time of the two repeats in one process, averaged across prompts for pooled results. The paired t interval uses one difference per process pair. Throughput divides 95 by the mean time because prefill supplies the first token. The measurements exclude prefill and HTTP overhead.

Eight alternating process pairs, two measured responses per prompt and mode per arm in each pair. All 192 measured 96-token outputs matched their references. The last column gives the number of process pairs favoring the candidate.

| Decode | Prompt | Base tok/s | New tok/s | Mean seconds B − A | 95% paired t interval | Faster |
|---|---|---:|---:|---:|---|---:|
| sampled k=2 | chat | 142.55752804781412 | 142.81796909895536 | -0.0012152343466877852 | [-0.0018936554348153258, -0.0005368132585602444] | 7/8 |
| sampled k=2 | code | 145.01060163058958 | 145.26532738485722 | -0.0011487743780017046 | [-0.0022121934364798352, -8.535531952357368e-05] | 7/8 |
| sampled k=2 | math | 167.0909102486458 | 167.70857623925244 | -0.002093963935971263 | [-0.002928608119280876, -0.00125931975266165] | 8/8 |
| sampled k=2 | Pooled | 150.78767325196748 | 151.14416523438769 | -0.0014859908868869037 | [-0.0021240298789450864, -0.000847951894828721] | 8/8 |
| adaptive greedy | chat | 136.0259466477615 | 141.27951342068636 | -0.025970296882092958 | [-0.029261446104201692, -0.022679147659984224] | 8/8 |
| adaptive greedy | code | 133.49175607887133 | 139.6938722840536 | -0.031595970675349236 | [-0.033236797541846365, -0.029955143808852107] | 8/8 |
| adaptive greedy | math | 171.27708289997523 | 175.28530724419167 | -0.012683258816599818 | [-0.013034844867050798, -0.012331672766148839] | 8/8 |
| adaptive greedy | Pooled | 145.05976748862454 | 150.43881552815364 | -0.023416508791347324 | [-0.02463687174185898, -0.022196145840835665] | 8/8 |

Logs in `solo/ship/`. Starting load 2.09, MemAvailable 29045372 kB, peak load 2.87. No competing jobs observed.

## Verification at 4096 tokens

Six alternating process pairs, with the same continuation for all window sizes. Each process runs twice with 36 warm-up tokens and 192 measured tokens per size. The tool uses the higher of the two run means as its process sample. Starting load 2.26, MemAvailable 29264696 kB, peak load 3.18. No competing jobs observed. This meets the starting-load rule in M7.17b. See `ship-depth.json`.

| N | Base ms/pass | New ms/pass | Mean ms B − A | 95% paired t interval | Faster |
|---:|---:|---:|---:|---|---:|
| 2 | 13.240833333333333 | 12.2815 | -0.959333333333333 | [-0.983711933186483, -0.9349547334801831] | 6/6 |
| 3 | 16.227333333333334 | 16.136 | -0.09133333333333482 | [-0.16903162089618928, -0.013635045770480372] | 5/6 |
| 4 | 18.117166666666666 | 17.622166666666665 | -0.495000000000001 | [-0.5551709214687643, -0.43482907853123764] | 6/6 |

## Test results

All 20 CTest tests passed on the release build without skips. The three GPU lock holds covered tests 1–12, 13–18 and 19–20. See `ctest1.log`, `ctest2.log` and `ctest3.log`. All three CPU tests in `scripts/bench/test_ab_window.py` passed. Recomputing the summary from the 16 process logs reproduced every timing row from the live run.

## Early trials

Two alternating pairs per prompt on chat, code and math, after one warm-up pair. Each run generated 96 tokens at fixed draft count. The table counts faster responses among the six paired comparisons per experiment. These runs selected the candidate and are separate from the final comparison.

| Experiment | Drafts | Faster pairs | Start load | Log directory |
|---|---:|---:|---:|---|
| Ballots to build the union | 1 | 3/6 | 1.30 | u1 |
| Ballots to build the union | 2 | 6/6 | 1.11 | u2 |
| Ballots to build the union | 3 | 1/6 | 1.43 | u3 |
| Quantize by route | 2 | 6/6 | 1.53 | q2 |
| Quantize by route | 3 | 0/6 | 1.32 | q3 |
| Both | 2 | 3/6 | 1.62 | m2 |
| Both | 3 | 0/6 | 2.10 | m3 |

Direct quantization visits the eight actual routes of each token instead of enumerating all union slots and skipping unused pairs. This fit the three-token case in one round on the default grid. It won 36/36 short two-draft pairs in a longer comparison (`final/`). At 4096 tokens it lost all six process pairs. Mean cost increased by 0.09050000000000047 ms per pass, paired 95% t interval [0.018626102033840353, 0.16237389796616059] ms. Start load 1.53, peak 3.1 with no competing jobs, valid under the starting-load rule. See `depth.json`. This variant and the combination are discarded.

The ballot version alone won both trial pairs at 4096 (`uniondepth.json`) and all 36 short two-draft pairs (`unionlong/`). A 0.86912243998050687 s baseline code response widened the short-run paired mean interval to include zero. That observation remains in the data. The next trial restricted the optimization to N=3.

## Adaptive regression and measurement controls

The N=3 ballot-only build (`1deecf2b9802e2ec60a1a66dd8cf64e86e9fd582625bd8a5dc3dc48fec356f54`) won 36/36 two-draft pairs in each module load order. Mean savings were 0.007044281439648745 and 0.001163804438379089 seconds per response. The magnitude depended on load order. Adaptive greedy math took longer on every pair in both orders. The two-module control also showed a difference with identical M7.19 modules. See `sampled/`, `rsampled/`, `greedy/`, `reverse/` and `controlrun/`. All further short-prompt comparisons load a single module in each fresh process.

In six fresh-process pairs (`solo/paired`), this build saved 0.004506889253854747 seconds per response with two drafts. Adaptive math lost all six pairs and took an extra 0.0026756034294764253 seconds on average, paired 95% t interval [0.0015104897535143276, 0.003840717105438523]. All twelve timed math responses per arm used one round each with one and two drafts and 27 rounds with three drafts. The four-token short kernel had identical instructions, but its offset in the module had moved from 0x1f5400 to 0x1f5000.

Aligning just the short kernels to 1024 bytes lost both adaptive math pairs (`solo/aligned`). Aligning all six speculative kernels to 512 bytes restored the short four-token entry point to 0x1f5400 with this compiler. The two adaptive math pairs split, and both pooled comparisons favored the new object in both modes (`solo/pad512`). The exact cause of the timing sensitivity is unknown. Check the layout and remeasure on compiler changes.

## Rejected 512-byte layout

This trial (`90183d2fc18278f7b95304ad8c2d147cedc79a76f42e7f13a864a8ed84d13797`) matched all 972 logit rows on the default grid. See `release.sha` and `release-exact.log`.

In the fresh-process release comparison, the eighth pair was interrupted during A. Its logs are preserved. The seven complete pairs in `solo/release/` all favored B for sampled k=2, with elapsed time B − A of -0.004558986096155094 s per response, paired 95% t interval [-0.005938240456416452, -0.003179731735893736]. All seven favored A for adaptive greedy. B − A was +0.004061576917057964 s, interval [0.001543626640614975, 0.006579527193500953]. Adaptive code lost six pairs and math lost all seven. Starting load 2.2, MemAvailable 29114040 kB, peak load 2.55. Rejected. The adaptive controller chooses draft counts based on timings, so the timings include any change in its choices.

At depth 4096 the 512-byte variant had a mean change of +0.006833333333334579 ms per N=3 pass over six pairs, paired 95% t interval [-0.09373936848206844, 0.1074060351487376]. No difference resolved. Starting load 0.0, MemAvailable 28965212 kB, peak load 2.35. See `release-depth.json`.

## Specialization trials

Trial comparisons use two fresh process pairs. Each time is the mean B − A in seconds per 96-token response. The first fixed-size trial included a baseline chat repeat at 0.77553111898899085 s and a candidate repeat at 0.85498944997787474 s. Both remain in the comparison.

| Trial under `solo/` | Change | Sampled k=2 | Adaptive greedy | Starting load |
|---|---|---:|---:|---:|
| fixed | Compile-time size throughout | +0.007437333335479079 | -0.036284666657447784 | 2.47 |
| fixedballot | Compile-time size and wave ballots throughout | -0.0011428228318691724 | -0.02659291770060851 | 2.49 |
| gqballot | Compile-time size for the union and quantization only, with ballots | -0.003610483477513027 | -0.0038095672428607452 | 2.03 |

The last variant lost both adaptive math pairs. The full specialization with ballots won both pooled pairs in both modes. The adaptive controller can hide a slow window by choosing another draft count. We therefore also checked each window size independently.

At 4096 tokens the full specialization with ballots won both trial pairs for each of N=2,3,4. The mean changes were -0.9095000000000004, -0.1205000000000016 and -0.49600000000000044 ms per pass. See `fixedballot-depth.json`, starting load 1.69, MemAvailable 29189064 kB, peak load 2.58.

Starting at 64 tokens, using 24 warm-up tokens and 144 measured tokens to stay below the 256-cell split-K threshold, all six comparisons favored the same version. Mean changes were -0.07049999999999912, -0.06849999999999934 and -0.44500000000000206 ms per pass. See `fixedballot-shallow.json`, starting load 1.85, MemAvailable 29185096 kB, peak load 2.48. The two-pair intervals on these short windows all included zero.

One last trial retained the original union for the short N=2 kernel only. This changed register allocation even in other kernels. For example, the compiler's reported N=3 split-K VGPR spill count rose from 94 to 208. This variant beat the baseline for adaptive greedy but lost all six sampled prompt pairs. Mean changes were -0.03370079915722213 and +0.0026542733212312486 s per response respectively. See `solo/except2`, starting load 2.65. The release therefore uses the same specialization for all speculative windows.


## Reproduction on the target

Use the IQ4_XS first shard as `MODEL` and the updated Q4_K MTP file as `MTP`. Run from the repository root with both model servers stopped, the existing draft vocabulary and the seeded cache profile from M2.3. Set `BASE` to an absolute path to the saved M7.19 speculative code object. Use the GPU-enabled release build of this revision. The replay executable needs the neighboring `hip/` directory for artifact verification. Use a new log directory for each run.

```bash
set -eu
sdk="$HOME/.local/opt/rocm-sdk-7.13"
b="$PWD/build_release"
new="$b/hip/decode_window_spec.co"
log="$PWD/bench/results/m7.20/recheck"
unset MAAVO_NO_SPEC_KERNELS MAAVO_NO_NS_KERNELS
nice -n 19 ionice -c 3 cmake --build "$b" -j4 --target maavo-window-replay
nice -n 19 ionice -c 3 scripts/gpu_run.sh python3 -B scripts/bench/ab_window.py \
    --rounds 8 "$log" "$b/maavo-window-replay" "$MODEL" "$MTP" "$BASE" "$new"
nice -n 19 ionice -c 3 scripts/gpu_run.sh python3 -B scripts/bench/ab.py \
    --bin "$b/maavo-long" --rounds 6 --runs 2 --n 192 --warm 36 --ns 2,3,4 --lens 4096 \
    --log-dir "$log-depth" --out "$log-depth.json" \
    "A=default+MAAVO_CODE_decode_window_spec=$BASE" "B=default+MAAVO_CODE_decode_window_spec=$new"
```

For the independent union test, compile the standalone probe with the same SDK. This command uses the versioned HIP runtime because the local SDK has no unversioned linker symlink.

```bash
nice -n 19 ionice -c 3 "$sdk/bin/hipcc" --offload-arch=gfx1101 -O3 -std=c++20 \
    --rocm-path="$sdk" --rocm-device-lib-path="$sdk/lib/llvm/amdgcn/bitcode" \
    -Isrc -Isrc/kernels/hip -c tests/test_window_union.hip -o "$b/window-union.o"
nice -n 19 ionice -c 3 c++ "$b/window-union.o" -L"$sdk/lib" -Wl,-rpath,"$sdk/lib" \
    -l:libamdhip64.so.7 -o "$b/window-union"
nice -n 19 ionice -c 3 scripts/gpu_run.sh "$b/window-union"
```

For the bytewise logit check follow the M7.19 report's `CHECK_LOGITS=1` instructions with the two objects above. The two-module harness is useful for equality checks. Its timing depends on module order. Use the single-module replay for performance.
