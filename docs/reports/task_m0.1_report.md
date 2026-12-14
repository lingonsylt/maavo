# Task M0.1 report: baseline harness and reference logits

Status: harness built and dry-run tested. NOTHING was benchmarked, no model was loaded, no GPU workload was run (the Strata server fills the GPU).
Every number below that is not a file size or a version is absent on purpose; the runtime figures are estimates and are labelled so.

## 1. What was built (exact versions)

See ref/BUILD_INFO.md (git-ignored; its full text is the appendix of this report). Summary:

| item | result |
|---|---|
| llama.cpp source | Unsloth fork, build number 13042, commit 68f578885 (full 68f5788850317cd4d7f1d6dc08e910b956ec261b), copied to ref/llama.cpp (no .git). Plan requirement b12969 or later: met. Architecture string in the GGUF is "qwen4exp", implemented in src/models/qwen4exp.cpp. llama-bench `-d/--n-depth` and `-ncmoe` are supported. |
| ref/llama.cpp/build-vulkan | BUILT. gcc 16.2.1, cmake 4.5.1, ninja 1.13.2, glslc 2026.4, Vulkan-Headers v1.4.363 (downloaded to ref/deps because the system package is missing). Tools: llama-bench, llama-perplexity, llama-completion, llama-tokenize, llama-batched-bench. `llama-bench --version` ran and listed both Vulkan devices (7800 XT, iGPU); nothing else was executed. |
| ref/llama.cpp/build-hip | BUILT with the user-level uv ROCm SDK (AMD clang 23.0.0git, HIP 7.13.99004, gfx1101 only). Same five tools. Required hand-written shims because that SDK is runtime-only (no cmake packages, no hipblas headers, no unversioned libamdhip64.so). NOT EXECUTED: whether it runs correctly is unverified. `ldd` resolves all libraries when the scripts' LD_LIBRARY_PATH is used. |
| fallback | ~/.unsloth/llama.cpp/build/bin (same commit, HIP 7.18 runtime): has llama-bench and llama-server only. `llamacpp_baseline.sh ... unsloth-hip` uses it; there it cannot do the llama-completion probe (an explicit, labelled ESTIMATE probe is used instead), family B, or reference logits. It is never selected automatically. |
| llama-cli | Does not exist in this fork's build; llama-completion is the non-interactive tool and is built. |

Notable finding: this fork has a GPU expert cache for CPU-resident experts (`--moe-cache-mib N|auto`, `--moe-cache-cpu-share F`, built-in `--fit`).
llama-bench cannot set it, so the best llama.cpp configuration needs two families: A = static `--n-cpu-moe N` (llama-bench) and B = N plus the expert cache
(llama-batched-bench). The script measures both. This also means the "llama.cpp baseline" for the plan should be the faster of A and B.

## 2. Scripts

All under scripts/bench/ (Linux/bash and Python; sysfs-based, outside the engine's shared code, so D11 is not touched). Every script supports `--dry-run`.

| script | purpose |
|---|---|
| build_llamacpp.sh | record of the exact build commands (user-level, <=4 jobs); `--dry-run` prints them. The hand-written shims are described in ref/BUILD_INFO.md, not generated. |
| build_guard.sh | runs a command and kills it if MemAvailable < 4 GiB (AGENTS.md rule) |
| common.sh | sourced helpers: card detection, VRAM idle check (abort > 1 GiB), environment capture (kernel, power cap, sclk/mclk/pcie, Vulkan driver, processes), backend paths |
| llamacpp_baseline.sh <model.gguf> <hip\|vulkan\|unsloth-hip> <outdir> | the llama.cpp baseline, stages below |
| bench_summary.py | stdlib helper: extracts medians from llama-bench JSON and llama-batched-bench jsonl, writes summary tables |
| strata_baseline.py <outdir> | measures the running Strata server through its streaming API |
| ref_logits.sh <model.gguf> <outdir> | reference logits (KL base) and 64-token greedy references |
| build_corpus.py | documents how bench/corpus was made (do not rerun after commit) |

### llamacpp_baseline.sh stages
0. Preflight: abort with a clear message if the dGPU (auto-detected, largest vram_total, card1 here) has more than 1 GiB VRAM used. Environment captured to env_start.txt and env_end.txt (kernel, CPU governor, RAM, power1_cap, power_dpm_force_performance_level, pp_dpm_sclk/mclk/pcie, Vulkan driver, GPU-related processes, source version).
1. Fit search (family A), once per ubatch size in UB_LIST (default 512 and 2048): bisect the smallest `--n-cpu-moe N` (0..40) whose model loads at the full context. The probe is `llama-completion -c 131584 -fit off ...` (a real allocation at 128K plus slack; one token generated) and also rejects a run whose peak VRAM (sysfs, 0.25 s sampler) is within 128 MiB of the total. Then llama-bench measures N, N+2, N+4, N+8 (pp2048 + tg128, 2 reps) and the fastest decode wins (ties within 2% go to the better pp2048). Every probe and trial is a line in fit_trials.tsv, failures included, with stderr logs under logs/.
   If no context in 131584/65792/33024/16640 loads even with all experts on the CPU, the script writes UNAVAILABLE.txt and exits (no silent fallback). Depths larger than the loaded context are reported unavailable.
2. Thread sweep at the chosen (N, ub): `-t 6,8,12` (THREAD_LIST).
3. Measurement, KV q8_0, flash attention on: depth 0: pp512, pp4096, pp16384, pp32768 (LONG_PP) and tg128, 5 repetitions (REPS), llama-bench JSON; then separate runs for tg128 at depth 32768 and at depth 131072 (`-d`, DEEP_REPS=5; llama-bench prefills the depth once and restores the saved state for each repetition). If a deep run fails it retries with N+2, up to 3 times, logged; after that the depth is reported unavailable.
4. f16 KV reference: N raised in steps of 2 until the f16 probe fits; pp512, pp4096, tg128 at depth 0, 32768 and 131072.
5. Family B (this fork's expert cache) through llama-batched-bench: trials over N in {40, N_A, mid} x cpu-share in {0, 0.5} with `--moe-cache-mib auto -c 131584 -fitc 131584 -fitt 512`; the best by decode then gets REPS processes for pp 512/4096/16384/32768 (each reports pp speed and the decode speed that follows the prompt) and DEEP_REPS_B=3 processes for pp 131072 (cold prefill + decode at 128K depth). batched-bench has no depth parameter and no repetition option, hence one process per repetition; its "decode at depth" is therefore decode after a prompt of that length.
Output: *.json (llama-bench), moeB_*.jsonl, fit_trials.tsv, best_config.env, peak_vram.txt, summary.md (median/min/max/stddev per test), commands.log, logs/.

### strata_baseline.py
Sequential greedy requests (temperature 0, top_k 1, seed 1, thinking off by default, `cache_prompt` false) to /v1/chat/completions with `stream_options.include_usage`. Cases: chat, code and math, three prompts each (bench/prompts/*.txt, max_tokens 256), and long prompts of about 4K, 16K and 32K tokens built from bench/corpus/prose_en.txt (max_tokens 128); a calibration request against the server's own tokenizer sizes them, the real count is whatever the server reports. Each request carries a unique tag line so the prefix cache cannot serve it; any cached_tokens the server reports are subtracted. Per request: TTFT, prefill rate = (prompt tokens - cached) / TTFT (this includes the first decode step), decode rate = (completion tokens - 1) / (last streamed chunk - first), completion tokens, finish reason, and the server's own `timings` if sent. 5 repetitions after 1 warmup, median/min/max/stdev. Key read at run time from ~/.local/state/strata/launch/*.json (never printed or stored). Limits: with MTP speculative decoding a chunk may carry several tokens, so decode rate is computed from the total token count and elapsed time, not per chunk; TTFT includes HTTP overhead.
Speculative decoding: the engine log's last start line of the running server reads `--mtp .../mtp-rt --spec 3 --spec-min-p 0.5` (launch config: drafting "off", qwen4_mtp_mode "auto"), i.e. MTP speculative decoding is ON. The script prints and stores this. For a spec-off run, relaunch with `strata launch ... --mtp off` (documented in docs/TERMINAL_LAUNCH.md; the exact preset syntax for this configuration is unverified) and reruns with `--label strata-spec-off`.

### ref_logits.sh and the corpus
bench/corpus/ (see its README): six files, 42,230 tokens (measured with llama-tokenize and the UD-IQ4_XS vocabulary): English prose 11,673, C++ 6,665, Python 4,807, German 6,571, Chinese 6,721, Swedish 5,793, plus parity_all.txt and MANIFEST.tsv with offsets and sha256, and 8 greedy prompts in bench/corpus/greedy/.
`ref_logits.sh` runs `llama-perplexity -f bench/corpus/parity_all.txt -c 4096 --kl-divergence-base <out>/logits_c4096.kld` (KV f16, flash attention, seed 1, 6 threads, `-fit off`, HIP build) and then, per greedy prompt, `llama-completion -n 64 --temp 0 --top-k 1 --ignore-eos -s 1` saving the text, plus the token ids of that text re-tokenized with llama-tokenize (NOT the ids seen during generation; llama-completion cannot print them) and all.jsonl. `--cpu-only` (`-ngl 0 -dev none`) gives a GPU-independent gold reference; the GPU run's N comes from `--n-cpu-moe` or `--config best_config.env`.
File sizes: each scored token stores (2*((248320+1)/2)+4) uint16 = 496,648 bytes; ctx 4096 scores 2047 tokens per chunk; 42,230 tokens make 10 chunks (the partial last chunk is dropped). Logits file = 10 x 2047 x 496,648 = about 10.17 GB (10,166,384,560 bytes plus header and the token list), per model and per configuration. `--chunks N` caps it at about 1.02 GB per chunk. The greedy outputs are a few KB. Free disk now: 140 GB on /home.
Note: the logits depend on where the experts are computed (CPU vs GPU kernels), so the placement is recorded in commands.log; the engine's KL gate should state which reference it used.

## 3. Expected runtime of the full session per model (ESTIMATES, nothing was measured)
Assumptions: stop Strata first; the model file is mostly in the page cache after the first load (RAM 31 GB total); prefill of 130K tokens takes minutes, not seconds.
| step | estimate |
|---|---|
| llamacpp_baseline.sh hip, one model | about 2 to 3 hours: fit search 20 to 35 min (about 14 model loads), thread sweep 3 min, depth-0 set 15 min, deep depths 15 to 30 min (131072-token prefill is the long pole), f16 reference 15 to 30 min, family B 40 to 70 min |
| llamacpp_baseline.sh vulkan | same order; Vulkan may fail at 128K context or be slower, in which case the script records "unavailable: ..." quickly |
| strata_baseline.py | about 20 to 30 min (9 short cases x 6 requests of ~256 tokens, long cases dominated by 32K prefill) |
| ref_logits.sh | about 15 to 40 min GPU/offload (42K tokens through the model plus writing 10 GB), several hours with `--cpu-only` (ESTIMATE, CPU prefill speed of this model is unknown) |
Knobs to shorten: REPS, DEEP_REPS, DEEP_REPS_B, SKIP_F16=1, SKIP_B=1, SKIP_DEEP=1, UB_LIST, `--chunks`.

## 4. Resources needed
- VRAM: the whole 16,368 MiB (17,163,091,968 bytes) is available only with Strata stopped; the scripts refuse to start above 1 GiB used. Family A is built to fill it (headroom 128 MiB).
- RAM: UD-IQ4_XS is 20.5 GB + 11.5 GB (both shards present in the HF snapshot; Strata's directory has no shard 2 of IQ4_XS, pass the HF path). Page cache plus llama.cpp's own buffers fit in 31 GB only if nothing else is large; the n-gram/PLE table is read lazily (TENSOR_READ_LAZY in qwen4exp.cpp). MemAvailable was about 5 to 7 GB while Strata ran.
- Disk: about 10.2 GB for the logits file (per run), small otherwise.
- CPU: 6 threads by default; the thread sweep tries 6, 8, 12. Close other heavy processes; no power-limit change is made by the scripts (the value is recorded).

## 5. Dry-run outputs (paths shortened: $MODEL, $OUT, ./ = repo root)
### llamacpp_baseline.sh $MODEL hip $OUT --dry-run
```
[14:59:20] dry run: VRAM check would abort if used > 1024 MiB (now 16052 MiB on card1)
+ env LD_LIBRARY_PATH=<bin dir + SDK lib dirs> ./ref/llama.cpp/build-hip/bin/llama-completion --list-devices   # picks the line matching /gfx1101|7800 XT/ and passes -dev <name>
[14:59:20] stage 1: fit search (probe mode: completion)
[14:59:20] probe context: 131584
+ timeout 900 env LD_LIBRARY_PATH=<bin dir + SDK lib dirs> ./ref/llama.cpp/build-hip/bin/llama-completion -m $MODEL -ngl 99 -ncmoe 20 -fit off -fa on -c 131584 -ub 512 -ctk q8_0 -ctv q8_0 -t 6 -no-cnv -n 1 -p hello --no-warmup -s 1 --temp 0 > /dev/null 2> $OUT/logs/probe_n20_ub512_q8_0_c131584.stderr
[14:59:20] ub=512: smallest N that loads at ctx 131584: <N_min(ub=512)>
+ timeout 900 env LD_LIBRARY_PATH=<bin dir + SDK lib dirs> ./ref/llama.cpp/build-hip/bin/llama-bench -ngl 99 -ncmoe <N_min> -fa 1 -ctk q8_0 -ctv q8_0 -ub 512 -b 2048 -o json -p 2048 -n 128 -d 0 -r 2 -t 6 > $OUT/trials/speed_n<N_min>_ub512.json 2> $OUT/logs/speed_n<N_min>_ub512.stderr
+ timeout 900 env LD_LIBRARY_PATH=<bin dir + SDK lib dirs> ./ref/llama.cpp/build-hip/bin/llama-bench -ngl 99 -ncmoe <N_min+2> -fa 1 -ctk q8_0 -ctv q8_0 -ub 512 -b 2048 -o json -p 2048 -n 128 -d 0 -r 2 -t 6 > $OUT/trials/speed_n<N_min+2>_ub512.json 2> $OUT/logs/speed_n<N_min+2>_ub512.stderr
+ timeout 900 env LD_LIBRARY_PATH=<bin dir + SDK lib dirs> ./ref/llama.cpp/build-hip/bin/llama-bench -ngl 99 -ncmoe <N_min+4> -fa 1 -ctk q8_0 -ctv q8_0 -ub 512 -b 2048 -o json -p 2048 -n 128 -d 0 -r 2 -t 6 > $OUT/trials/speed_n<N_min+4>_ub512.json 2> $OUT/logs/speed_n<N_min+4>_ub512.stderr
+ timeout 900 env LD_LIBRARY_PATH=<bin dir + SDK lib dirs> ./ref/llama.cpp/build-hip/bin/llama-bench -ngl 99 -ncmoe <N_min+8> -fa 1 -ctk q8_0 -ctv q8_0 -ub 512 -b 2048 -o json -p 2048 -n 128 -d 0 -r 2 -t 6 > $OUT/trials/speed_n<N_min+8>_ub512.json 2> $OUT/logs/speed_n<N_min+8>_ub512.stderr
+ timeout 900 env LD_LIBRARY_PATH=<bin dir + SDK lib dirs> ./ref/llama.cpp/build-hip/bin/llama-completion -m $MODEL -ngl 99 -ncmoe 20 -fit off -fa on -c 131584 -ub 2048 -ctk q8_0 -ctv q8_0 -t 6 -no-cnv -n 1 -p hello --no-warmup -s 1 --temp 0 > /dev/null 2> $OUT/logs/probe_n20_ub2048_q8_0_c131584.stderr
[14:59:20] ub=2048: smallest N that loads at ctx 131584: <N_min(ub=2048)>
+ timeout 900 env LD_LIBRARY_PATH=<bin dir + SDK lib dirs> ./ref/llama.cpp/build-hip/bin/llama-bench -ngl 99 -ncmoe <N_min> -fa 1 -ctk q8_0 -ctv q8_0 -ub 2048 -b 2048 -o json -p 2048 -n 128 -d 0 -r 2 -t 6 > $OUT/trials/speed_n<N_min>_ub2048.json 2> $OUT/logs/speed_n<N_min>_ub2048.stderr
+ timeout 900 env LD_LIBRARY_PATH=<bin dir + SDK lib dirs> ./ref/llama.cpp/build-hip/bin/llama-bench -ngl 99 -ncmoe <N_min+2> -fa 1 -ctk q8_0 -ctv q8_0 -ub 2048 -b 2048 -o json -p 2048 -n 128 -d 0 -r 2 -t 6 > $OUT/trials/speed_n<N_min+2>_ub2048.json 2> $OUT/logs/speed_n<N_min+2>_ub2048.stderr
+ timeout 900 env LD_LIBRARY_PATH=<bin dir + SDK lib dirs> ./ref/llama.cpp/build-hip/bin/llama-bench -ngl 99 -ncmoe <N_min+4> -fa 1 -ctk q8_0 -ctv q8_0 -ub 2048 -b 2048 -o json -p 2048 -n 128 -d 0 -r 2 -t 6 > $OUT/trials/speed_n<N_min+4>_ub2048.json 2> $OUT/logs/speed_n<N_min+4>_ub2048.stderr
+ timeout 900 env LD_LIBRARY_PATH=<bin dir + SDK lib dirs> ./ref/llama.cpp/build-hip/bin/llama-bench -ngl 99 -ncmoe <N_min+8> -fa 1 -ctk q8_0 -ctv q8_0 -ub 2048 -b 2048 -o json -p 2048 -n 128 -d 0 -r 2 -t 6 > $OUT/trials/speed_n<N_min+8>_ub2048.json 2> $OUT/logs/speed_n<N_min+8>_ub2048.stderr
[14:59:20] stage 2: thread sweep at N=<best_N> ub=512
+ timeout 900 env LD_LIBRARY_PATH=<bin dir + SDK lib dirs> ./ref/llama.cpp/build-hip/bin/llama-bench -ngl 99 -ncmoe <best_N> -fa 1 -ctk q8_0 -ctv q8_0 -ub 512 -b 2048 -o json -p 2048 -n 128 -d 0 -r 2 -t 6\,8\,12 > $OUT/trials/threads.json 2> $OUT/logs/threads.stderr
[14:59:20] measuring q8_0 (kv=q8_0, N=<best_N>, ub=512, threads=6)
+ timeout 7200 env LD_LIBRARY_PATH=<bin dir + SDK lib dirs> ./ref/llama.cpp/build-hip/bin/llama-bench -ngl 99 -ncmoe <best_N> -fa 1 -ctk q8_0 -ctv q8_0 -ub 512 -b 2048 -o json -p 512\,4096\,16384\,32768 -n 128 -d 0 -r 5 -t 6 > $OUT/q8_0_depth0.json 2> $OUT/logs/main_q8_0.stderr
+ timeout 7200 env LD_LIBRARY_PATH=<bin dir + SDK lib dirs> ./ref/llama.cpp/build-hip/bin/llama-bench -ngl 99 -ncmoe <best_N> -fa 1 -ctk q8_0 -ctv q8_0 -ub 512 -b 2048 -o json -p 0 -n 128 -d 32768 -r 5 -t 6 > $OUT/q8_0_depth32768.json 2> $OUT/logs/deep_q8_0_d32768_n<best_N>.stderr
+ timeout 7200 env LD_LIBRARY_PATH=<bin dir + SDK lib dirs> ./ref/llama.cpp/build-hip/bin/llama-bench -ngl 99 -ncmoe <best_N> -fa 1 -ctk q8_0 -ctv q8_0 -ub 512 -b 2048 -o json -p 0 -n 128 -d 131072 -r 5 -t 6 > $OUT/q8_0_depth131072.json 2> $OUT/logs/deep_q8_0_d131072_n<best_N>.stderr
+ timeout 900 env LD_LIBRARY_PATH=<bin dir + SDK lib dirs> ./ref/llama.cpp/build-hip/bin/llama-completion -m $MODEL -ngl 99 -ncmoe <best_N> -fit off -fa on -c 131584 -ub 512 -ctk f16 -ctv f16 -t 6 -no-cnv -n 1 -p hello --no-warmup -s 1 --temp 0 > /dev/null 2> $OUT/logs/probe_n<best_N>_ub512_f16_c131584.stderr
[14:59:20] measuring f16ref (kv=f16, N=<N for f16 (raised until the probe fits)>, ub=512, threads=6)
+ timeout 7200 env LD_LIBRARY_PATH=<bin dir + SDK lib dirs> ./ref/llama.cpp/build-hip/bin/llama-bench -ngl 99 -ncmoe <N for f16 \(raised until the probe fits\)> -fa 1 -ctk f16 -ctv f16 -ub 512 -b 2048 -o json -p 512\,4096 -n 128 -d 0 -r 5 -t 6 > $OUT/f16ref_depth0.json 2> $OUT/logs/main_f16ref.stderr
+ timeout 7200 env LD_LIBRARY_PATH=<bin dir + SDK lib dirs> ./ref/llama.cpp/build-hip/bin/llama-bench -ngl 99 -ncmoe <N for f16 \(raised until the probe fits\)> -fa 1 -ctk f16 -ctv f16 -ub 512 -b 2048 -o json -p 0 -n 128 -d 32768 -r 5 -t 6 > $OUT/f16ref_depth32768.json 2> $OUT/logs/deep_f16ref_d32768_n<N for f16 (raised until the probe fits)>.stderr
+ timeout 7200 env LD_LIBRARY_PATH=<bin dir + SDK lib dirs> ./ref/llama.cpp/build-hip/bin/llama-bench -ngl 99 -ncmoe <N for f16 \(raised until the probe fits\)> -fa 1 -ctk f16 -ctv f16 -ub 512 -b 2048 -o json -p 0 -n 128 -d 131072 -r 5 -t 6 > $OUT/f16ref_depth131072.json 2> $OUT/logs/deep_f16ref_d131072_n<N for f16 (raised until the probe fits)>.stderr
[14:59:20] stage 5: family B (GPU expert cache), context 131584
+ timeout 900 env LD_LIBRARY_PATH=<bin dir + SDK lib dirs> ./ref/llama.cpp/build-hip/bin/llama-batched-bench -m $MODEL -ngl 99 -fa on -c 131584 -fitc 131584 -fitt 512 -ctk q8_0 -ctv q8_0 -ub 512 -b 2048 -t 6 -npl 1 --output-format jsonl -ncmoe 40 --moe-cache-mib auto --moe-cache-cpu-share 0 -npp 2048 -ntg 128 > $OUT/trials/moeB_n40_share0.jsonl 2> $OUT/logs/moeB_n40_share0.stderr
+ timeout 900 env LD_LIBRARY_PATH=<bin dir + SDK lib dirs> ./ref/llama.cpp/build-hip/bin/llama-batched-bench -m $MODEL -ngl 99 -fa on -c 131584 -fitc 131584 -fitt 512 -ctk q8_0 -ctv q8_0 -ub 512 -b 2048 -t 6 -npl 1 --output-format jsonl -ncmoe 40 --moe-cache-mib auto --moe-cache-cpu-share 0.5 -npp 2048 -ntg 128 > $OUT/trials/moeB_n40_share0.5.jsonl 2> $OUT/logs/moeB_n40_share0.5.stderr
+ timeout 900 env LD_LIBRARY_PATH=<bin dir + SDK lib dirs> ./ref/llama.cpp/build-hip/bin/llama-batched-bench -m $MODEL -ngl 99 -fa on -c 131584 -fitc 131584 -fitt 512 -ctk q8_0 -ctv q8_0 -ub 512 -b 2048 -t 6 -npl 1 --output-format jsonl -ncmoe <N_A_best> --moe-cache-mib auto --moe-cache-cpu-share 0 -npp 2048 -ntg 128 > $OUT/trials/moeB_n<N_A_best>_share0.jsonl 2> $OUT/logs/moeB_n<N_A_best>_share0.stderr
+ timeout 900 env LD_LIBRARY_PATH=<bin dir + SDK lib dirs> ./ref/llama.cpp/build-hip/bin/llama-batched-bench -m $MODEL -ngl 99 -fa on -c 131584 -fitc 131584 -fitt 512 -ctk q8_0 -ctv q8_0 -ub 512 -b 2048 -t 6 -npl 1 --output-format jsonl -ncmoe <N_A_best> --moe-cache-mib auto --moe-cache-cpu-share 0.5 -npp 2048 -ntg 128 > $OUT/trials/moeB_n<N_A_best>_share0.5.jsonl 2> $OUT/logs/moeB_n<N_A_best>_share0.5.stderr
+ timeout 7200 env LD_LIBRARY_PATH=<bin dir + SDK lib dirs> ./ref/llama.cpp/build-hip/bin/llama-batched-bench -m $MODEL -ngl 99 -fa on -c 131584 -fitc 131584 -fitt 512 -ctk q8_0 -ctv q8_0 -ub 512 -b 2048 -t 6 -npl 1 --output-format jsonl -ncmoe <B_N> --moe-cache-mib auto --moe-cache-cpu-share <B_share> -npp 512\,4096\,16384\,32768 -ntg 128 > $OUT/moeB_main_rep1.jsonl 2> $OUT/logs/moeB_main_rep1.stderr
+ timeout 7200 env LD_LIBRARY_PATH=<bin dir + SDK lib dirs> ./ref/llama.cpp/build-hip/bin/llama-batched-bench -m $MODEL -ngl 99 -fa on -c 131584 -fitc 131584 -fitt 512 -ctk q8_0 -ctv q8_0 -ub 512 -b 2048 -t 6 -npl 1 --output-format jsonl -ncmoe <B_N> --moe-cache-mib auto --moe-cache-cpu-share <B_share> -npp 131072 -ntg 128 > $OUT/moeB_deep_rep1.jsonl 2> $OUT/logs/moeB_deep_rep1.stderr
[14:59:20] dry run finished; nothing was executed
```
### ref_logits.sh $MODEL $OUT --n-cpu-moe 30 --dry-run (first lines)
```
[14:59:20] dry run: VRAM check would abort if used > 1024 MiB (now 16052 MiB on card1)
[14:59:20] 1/2 perplexity with --kl-divergence-base (ctx 4096, placement: -ngl 99 -ncmoe 30)
+ env LD_LIBRARY_PATH=<bin dir + SDK lib dirs> ./ref/llama.cpp/build-hip/bin/llama-perplexity -m $MODEL -f ./bench/corpus/parity_all.txt -c 4096 -b 4096 -ub 512 -ngl 99 -ncmoe 30 -fit off -fa on -ctk f16 -ctv f16 -t 6 -s 1 --kl-divergence-base $OUT/logits_c4096.kld
[14:59:20] 2/2 greedy generation, 64 tokens per prompt
+ env LD_LIBRARY_PATH=<bin dir + SDK lib dirs> ./ref/llama.cpp/build-hip/bin/llama-completion -m $MODEL -f ./bench/corpus/greedy/01_en_fact.txt -n 64 -c 2048 -ngl 99 -ncmoe 30 -fit off -fa on -ctk f16 -ctv f16 -t 6 -s 1 --temp 0 --top-k 1 --top-p 1 --min-p 0 --ignore-eos -no-cnv --no-display-prompt --no-warmup --simple-io --log-disable
+ (stdout -> $OUT/greedy/01_en_fact.txt; then: ./ref/llama.cpp/build-hip/bin/llama-tokenize -m $MODEL -f $OUT/greedy/01_en_fact.txt --ids --no-bos --log-disable > $OUT/greedy/01_en_fact.ids)
+ env LD_LIBRARY_PATH=<bin dir + SDK lib dirs> ./ref/llama.cpp/build-hip/bin/llama-completion -m $MODEL -f ./bench/corpus/greedy/02_en_story.txt -n 64 -c 2048 -ngl 99 -ncmoe 30 -fit off -fa on -ctk f16 -ctv f16 -t 6 -s 1 --temp 0 --top-k 1 --top-p 1 --min-p 0 --ignore-eos -no-cnv --no-display-prompt --no-warmup --simple-io --log-disable
```
### strata_baseline.py $OUT --dry-run (first lines; the key shows as Bearer ****)
```
server: http://127.0.0.1:8080   key: present (hidden)   launch config: ~/.local/state/strata/launch/ud-iq4_xs-128k.json
speculative decoding: {"known": true, "source": "engine log ~/.local/state/strata/launch/ud-iq4_xs-128k.engine.log", "mtp_path": "~/.local/share/strata/Strata-data/models/qwen4-35b-a3b/mtp-rt", "spec_draft_tokens": "3", "spec_min_p": "0.5", "drafting_setting": "off", "qwen4_mtp_mode": "auto", "mtp_spec_on":
NOTE: MTP speculative decoding is ON in the running server (--spec 3). Numbers below are with it on.
sampling: temperature 0, top_k 1, seed 1; thinking off; reps 5 (+1 warmup)
dry run: using an UNCALIBRATED 3.9 chars/token; a real run calibrates against the server's own tokenizer

DRY RUN: nothing is sent. Planned requests (1 warmup + 5 measured per case):
  GET  http://127.0.0.1:8080/v1/models  (headers: {"Content-Type": "application/json", "Accept": "application/json", "Connection": "close", "User-Agent": "maavo-baseline/1", "Authorization": "Bearer ****"})
  POST http://127.0.0.1:8080/v1/chat/completions  case=chat-1       {"model": "qwen4-35b-a3b-ud-iq4_xs", "messages": [{"role": "user", "content": "[run chat-1-1 513326de]\\nExplain how a hash table finds a value, includ...[107 chars total]"}], "stream": true, "stream_options": {"include_usage": true}, "max_tokens": 256, "tempera
  POST http://127.0.0.1:8080/v1/chat/completions  case=chat-2       {"model": "qwen4-35b-a3b-ud-iq4_xs", "messages": [{"role": "user", "content": "[run chat-2-1 70f7735f]\\nI am planning a three-day trip to Lisbon in Ma...[148 chars total]"}], "stream": true, "stream_options": {"include_usage": true}, "max_tokens": 256, "tempera
  POST http://127.0.0.1:8080/v1/chat/completions  case=chat-3       {"model": "qwen4-35b-a3b-ud-iq4_xs", "messages": [{"role": "user", "content": "[run chat-3-1 70ba1e32]\\nWhat are the main differences between TCP and ...[127 chars total]"}], "stream": true, "stream_options": {"include_usage": true}, "max_tokens": 256, "tempera
  POST http://127.0.0.1:8080/v1/chat/completions  case=code-1       {"model": "qwen4-35b-a3b-ud-iq4_xs", "messages": [{"role": "user", "content": "[run code-1-1 12c59381]\\nWrite a C++17 function that merges overlapping...[236 chars total]"}], "stream": true, "stream_options": {"include_usage": true}, "max_tokens": 256, "tempera
```
### build_llamacpp.sh --dry-run
```
+ mkdir -p ./ref/deps
NOTE: ref/deps/rocm-shim (hip/hipblas/rocblas cmake configs, hipblas-export.h, hipblas-version.h) and ref/deps/rocm-root
      (symlink view of the SDK with libamdhip64.so and lib/cmake/hip-lang) were written by hand; see ref/BUILD_INFO.md.
+ cmake -S ./ref/llama.cpp -B ./ref/llama.cpp/build-vulkan -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_NUMBER
+ ./scripts/bench/build_guard.sh cmake --build ./ref/llama.cpp/build-vulkan -j4 --target llama-bench llama-perplexity llama-completion llama-tokenize llama-batched-bench
+ cmake -S ./ref/llama.cpp -B ./ref/llama.cpp/build-hip -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_NUMBER=13
+ ./scripts/bench/build_guard.sh cmake --build ./ref/llama.cpp/build-hip -j4 --target llama-bench llama-perplexity llama-completion llama-tokenize llama-batched-bench
```
`bash -n` passes for all four shell scripts and `python3 -m py_compile` for the three Python scripts. The dry run of llamacpp_baseline.sh cannot show data-dependent branches (bisection steps, chosen N, retries); the first probe is shown and the placeholders `<N_min>`, `<best_N>` stand for values the search computes.

## 6. Could not verify (open problems)
1. build-hip has never been run. Possible failures: shim cmake configs insufficient at run time, hipBLAS header/library skew (headers are from rocm-libraries 2026-12-11, libraries are 7.13), hipMemAddressReserve/VMM behaviour, missing device code for an op. The scripts record the failure as unavailable; the fallback is `unsloth-hip` (limited, see section 1).
2. llama-bench `-ncmoe` plus `-ngl 99`: it is assumed that CPU-expert tensors and the per-layer PLE table are placed as the llama-completion probe predicts; the 11 GB n-gram/PLE table is assumed to stay on the CPU (it is an input-layer tensor read lazily). If it lands in VRAM, no N will fit and the script exits with UNAVAILABLE.txt.
3. Monotonicity assumption of the bisection (lower N needs more VRAM). Near the limit llama.cpp may allocate lazily during decode; the speed trials and the 128 MiB headroom check are the guard, and deep runs retry with N+2.
4. llama-batched-bench jsonl is printed with LOG() (stdout in this build, by reading common/log.cpp, not by running it). If it goes to stderr the jsonl files are empty and family B reports no measurement.
5. Family B: `--moe-cache-mib auto` with `-fitc 131584` may refuse to fit instead of lowering the context; that would show as failed trials. `--fit` behaviour was read from the help text and source only.
6. Vulkan: 128K context, `-fa`, q8_0 KV and `--n-cpu-moe` behaviour on RADV are untested; the Vulkan build prints both the dGPU and the iGPU, so `-dev` is detected from `--list-devices` at run time (name pattern "7800 XT").
7. ref_logits.sh: `-dev none` for the CPU-only mode, `--no-bos`/`--ids` for llama-tokenize and the greedy output format of llama-completion (`--simple-io --no-display-prompt --log-disable`) were read from the source, not exercised. Generated token ids are re-tokenized, not captured.
8. strata_baseline.py: the request body fields `top_k`, `min_p`, `seed`, `chat_template_kwargs` and `cache_prompt` are accepted by the Strata server according to its bench code (strata_cli/bench_standard.py uses the first four; `cache_prompt` is an unverified extra). Prefill rate includes the first decode step. No request was sent, not even GET /v1/models.
9. src/core/*.cpp files were being modified by someone else while I copied eight of them into bench/corpus/code_cpp.txt; the committed corpus snapshot (sha256 in MANIFEST.tsv) is authoritative.
10. The estimates in section 3 are guesses; no throughput of this model on this machine was measured by me.
11. Windows: nothing here touches src/platform/windows or Windows scripts. These tools are Linux-only; the second machine needs its own harness (llama.cpp HIP/Vulkan builds, the Python Strata script would work unchanged).

## 7. Exact session sequence
```
# Run from the repository root.
M=$(ls ~/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-IQ4_XS/*00001-of-00002.gguf)
R=bench/results/m0.1/ud-iq4_xs
# 1. with Strata still running (spec ON)
python3 -I scripts/bench/strata_baseline.py $R/strata-spec-on --label strata-spec-on
# 2. optional: relaunch Strata with --mtp off (see docs/TERMINAL_LAUNCH.md), rerun with --label strata-spec-off, then stop it
strata launch --stop
cat /sys/class/drm/card1/device/mem_info_vram_used     # must be < 1 GiB
# 3. llama.cpp baselines (each aborts by itself if the GPU is busy)
scripts/bench/llamacpp_baseline.sh $M hip    $R/llamacpp-hip
scripts/bench/llamacpp_baseline.sh $M vulkan $R/llamacpp-vulkan
# 4. reference logits from the HIP build, using the offload N found in step 3 (or --cpu-only for a gold reference)
scripts/bench/ref_logits.sh $M $R/ref --config $R/llamacpp-hip/best_config.env
# 5. restart Strata with the previous preset
```
Then read $R/*/summary.md, fit_trials.tsv, UNAVAILABLE.txt (if present) and the logs.

## Appendix: ref/BUILD_INFO.md

# ref/BUILD_INFO.md (task M0.1; ref/ is git-ignored, this file is reproduced in docs/reports/task_m0.1_report.md)

Built 2026-12-11 on the main machine (CachyOS, Ryzen 5 7600X, RX 7800 XT). At most 4 parallel jobs (scripts/bench/build_guard.sh also
kills a build if MemAvailable drops below 4 GiB). No system install, no admin, nothing outside the repo's ref/ directory
except reading ~/.unsloth/llama.cpp (source copy) and the uv ROCm SDK under ~/.cache/uv/archive-v0/*/.

## Source
- Copy of ~/.unsloth/llama.cpp without build/ and without the two build symlinks (82 MB), at ref/llama.cpp. It is NOT a git checkout.
- Version: Unsloth fork "b13042-mix-4eb7550" (UNSLOTH_PREBUILT_INFO.json), llama.cpp build number 13042, commit 68f578885
  (full 68f5788850317cd4d7f1d6dc08e910b956ec261b, repo unslothai/llama.cpp). The plan needs b12969 or later: 13042 >= 12969.
  The GGUF architecture string is "qwen4exp"; src/models/qwen4exp.cpp implements it. `llama-bench --version` of the Vulkan tree
  prints "version: 1.1.1-dev (build 13042, commit 68f578885)".
- Because there is no .git, build number and commit are forced with -DLLAMA_BUILD_NUMBER=13042 -DLLAMA_BUILD_COMMIT=68f578885.
- This is a fork: it has features upstream may not (GPU MoE expert cache `--moe-cache-mib`, `--moe-cache-cpu-share`, `--fit`, llama-bench `-d`/`-ncmoe`).

## Compilers and tools
- Host C/C++: gcc 16.2.1 20261122; cmake 4.5.1; ninja 1.13.2; glslc 2026.4 (shaderc); Vulkan loader 1.4.363, Mesa 26.3.1 RADV.
- HIP: AMD clang 23.0.0git (ROCm/llvm-project 43215c73, from the uv SDK rocm_sdk_core 7.13.0, HIP 7.13.99004), target gfx1101 only.
  Runtime libraries: libamdhip64.so.7, libhipblas.so.3, librocblas.so.5, libhipblaslt.so.1 from rocm_sdk_core 7.13.0 and
  rocm_sdk_libraries_gfx110X_all 7.13.0.
- Vulkan headers: KhronosGroup/Vulkan-Headers tag v1.4.363 (6802bb47...) and SPIRV-Headers 7944ae81... (installed to ref/deps/spirv-headers-inst).
  The system lacks the pacman packages vulkan-headers and spirv-headers (install with `sudo pacman -S vulkan-headers spirv-headers`);
  the build does not depend on them.
- hipBLAS headers: ROCm/rocm-libraries (sparse), commit 90bc6891 (2026-12-11), projects/hipblas/library/include/hipblas.h and
  projects/hipblas-common. These are MIT headers. They are newer than the 7.13 libraries by an unknown amount; hipblas.h only declares
  C functions and ggml uses hipblasGemmEx, hipblasGemmBatchedEx, hipblasGemmStridedBatchedEx, hipblasSgemm... (stable API).

## Why the HIP build needed shims (the uv SDK is runtime-only)
The SDK has no `hip-config.cmake`, `hipblas-config.cmake`, `rocblas-config.cmake`, no hipblas.h, and no unversioned libamdhip64.so, and
clang cannot find the device libraries on its own. Hand-written shims (ref/deps/, git-ignored):
- ref/deps/rocm-root: a directory of symlinks mirroring _rocm_sdk_core, plus `lib/libamdhip64.so -> libamdhip64.so.7` and
  `lib/cmake/hip-lang/hip-lang-config.cmake` (defines hip-lang::device, hip-lang::amdhip64; needed by CMake's HIP language).
  Used as ROCM_PATH / HIP_PATH and `--rocm-path`; `--rocm-device-lib-path=ref/deps/rocm-root/lib/llvm/amdgcn/bitcode`.
- ref/deps/rocm-shim: `lib/cmake/hip/hip-config.cmake` (hip_VERSION 7.13.99004, targets hip::host, hip::device),
  `lib/cmake/hipblas/hipblas-config.cmake` (roc::hipblas -> libhipblas.so.3 in the SDK), `lib/cmake/rocblas/rocblas-config.cmake`
  (roc::rocblas -> librocblas.so.5), `include/hipblas/{hipblas.h,hipblas-export.h,hipblas-version.h}` and `include/hipblas-common/`.
  hipblas-export.h and hipblas-version.h are hand-written (the real ones are generated by the hipBLAS build; version 3.9.0 from the soname).
- Runtime: scripts set LD_LIBRARY_PATH to the build bin dir plus the SDK lib dirs (libroctx64.so.4 is reached only through it).

## cmake flags
Common: -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF
 -DLLAMA_BUILD_APP=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_NUMBER=13042 -DLLAMA_BUILD_COMMIT=68f578885
Vulkan (ref/llama.cpp/build-vulkan): -DGGML_VULKAN=ON -DVulkan_INCLUDE_DIR=ref/deps/vulkan-headers/include -DCMAKE_PREFIX_PATH=ref/deps/spirv-headers-inst
HIP (ref/llama.cpp/build-hip): -DGGML_HIP=ON -DGPU_TARGETS=gfx1101 -DCMAKE_HIP_ARCHITECTURES=gfx1101
 -DCMAKE_HIP_COMPILER=ref/deps/rocm-root/lib/llvm/bin/clang++ "-DCMAKE_HIP_FLAGS=--rocm-path=ref/deps/rocm-root --rocm-device-lib-path=ref/deps/rocm-root/lib/llvm/amdgcn/bitcode"
 -DCMAKE_PREFIX_PATH="ref/deps/rocm-shim;ref/deps/rocm-root" -DCMAKE_BUILD_RPATH=<sdk core lib>;<sdk core lib/llvm/lib>;<sdk libraries lib>
 plus env ROCM_PATH=HIP_PATH=ref/deps/rocm-root and HIPFLAGS (same --rocm-path/--rocm-device-lib-path, needed for CMake's compiler detection).
 Resulting cache values: GGML_HIP=ON, GGML_CUDA_FA=ON, GGML_CUDA_FA_ALL_QUANTS=OFF, GGML_CUDA_GRAPHS=ON, GGML_HIP_GRAPHS=ON.
 Not enabled: rocWMMA flash attention (rocwmma headers are not available), RCCL. VMM stays at the default.
Targets built in both trees: llama-bench llama-perplexity llama-completion llama-tokenize llama-batched-bench (llama-cli does not exist in
this fork's build; llama-completion is the non-interactive tool).
Command record: scripts/bench/build_llamacpp.sh (prints every command with --dry-run). Logs: ref/{vulkan,hip}_{configure,build}.log.

## Build result
- build-vulkan: built, 5 tools. Not run beyond `llama-bench --version` (that initialised the Vulkan devices: 7800 XT and the iGPU were listed)
  and `llama-tokenize` (vocab only).
- build-hip: built, gfx1101 code objects present in libggml-hip.so (strings), `ldd` resolves with the scripts' LD_LIBRARY_PATH.
  NOT executed at all (no HIP initialisation beyond what AGENTS.md permits, which is nothing from llama.cpp). Whether it runs and
  whether the hand-written shims are sufficient at run time is unverified until the baseline session.
- Fallback if build-hip fails to run: `llamacpp_baseline.sh <model> unsloth-hip <outdir>` uses ~/.unsloth/llama.cpp/build/bin (same source
  commit; it has llama-bench and llama-server only, no llama-completion/perplexity/batched-bench, HIP runtime 7.18).
