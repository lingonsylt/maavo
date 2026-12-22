# M7.21a: Where desktop-mode decode time goes, and what to try next

Research only. Nothing was built, no GPU work was run, no process was started or stopped, and only this file was written.

**Setup analysed:** UD-IQ4_XS, monitors on the dGPU, `--wgs 52`, reserve 5120 MiB, `--spec 3 --spec-adaptive`, 119 expert slots of 256 per layer (116 at 18K to 20K positions).

**Labels**
- **[MEASURED]**: read from an existing log. The source is named.
- **[ESTIMATE]**: arithmetic, shown.
- **[SIMULATED]**: a CPU replay of recorded routing through a model of the cache policy. It is weaker evidence than a measurement. See section 2.

## Answer in short

- Expert misses cost about 19 to 29% of a decode round [ESTIMATE from measured regressions]. Hit compute is the largest part, drafts are 6 to 8%, and the host outside the GPU wait is about 1% or less.
- The cheapest gain is not in the cache. The adaptive draft controller times k=3 once, in the first round after prefill, when that round is several times slower than normal. It then rarely corrects the value. High-acceptance text stays at k=2.
- The next target is refill after prefill: how many refills can be in flight, what gets restored, and how much of the prompt feeds the policy.

## 1. Time budget per decode round

Source for the measured columns: `journalctl --user -u maavo-server`, greedy requests, medians per group. Medians are taken separately, so the parts need not add up exactly.

| [MEASURED] | code_1, k=1 (N=2) | math_1, k=2 (N=3) | 17881-token prompt, k=2 (N=3) |
|---|---|---|---|
| Requests | 9 | 9 | 8 |
| Decode, tok/s | 106.86 | 124.18 | 93.94 |
| Round, ms | 16.572 | 21.846 | 25.707 |
| Draft, ms | 0.934 | 1.627 | 1.763 |
| Verify, ms | 15.633 | 20.255 | 23.877 |
| GPU wait inside verify, ms | 15.546 | 20.108 | 23.701 |
| Engram gather, ms | 0.025 | 0.033 | 0.208 |
| Expert selections missed per round | 54.06 | 80.81 | 129.03 |
| Selection hit rate | 0.916 | 0.916 | 0.866 |
| Tokens per round | 1.778 | 2.723 | 2.462 |

Split of the GPU wait [ESTIMATE]. Miss stall = missed selections × 0.05786 ms, the slope of GPU wait against misses in the 8 long N=3 requests:

| [ESTIMATE] | code_1 | math_1 | long |
|---|---|---|---|
| Miss stall, ms | 3.13 (18.9% of round) | 4.68 (21.4%) | 7.47 (29.0%) |
| Everything else on the GPU, ms | 12.42 | 15.43 | 16.24 |
| tok/s if every miss were free | 131.7 | 158.0 | 132.4 |

- **Slope uncertainty.** Pooling short and long N=3 requests gives 0.0710 ms per miss (n=23), and N=2 gives 0.0681 (n=16). With those, the stalls are 3.68, 5.74 and 9.16 ms. The pooled fits mix prompt depth with misses, so the lower slope is used here. The short requests alone cannot determine a slope.
- **Misses are paid almost serially.** The slope is close to the zero-copy read time of about 63 µs for one expert (M0.2) and the 65 µs per miss in M7.7. There is little sign of overlap with hit compute.
- **Hits still dominate.** Removing every miss would give at most about +23 to +41%.

### The first round

Per-round traces from M9.5b (`bench/results/m9.5b/`, headless) show the first k=3 verification at a median of 64.45, 64.22 and 67.02 ms in three run sets [MEASURED]. Steady k=3 verification is 19.86 ms [MEASURED]. That is about 45 ms lost once per request [ESTIMATE]. The desktop value was not measured.

## 2. Evidence for the cache part

A simulator replayed the M2.3 routing corpus and the M10.1 real-traffic windows with 119 slots, the 64-refill cap and a refill delay in passes. With N=3 and a 2-pass delay it gives 91.73% distinct hits and 79.4 missed selections per pass. Production measures 91.6% and 80.81. The delay was chosen among a few values, so this is a consistency check, not independent validation.

| [SIMULATED] corpus, N=3, 119 slots | Distinct misses per pass |
|---|---|
| 64 in flight, 2-pass delay (closest to production) | 61.5, with 36.3 refill candidates dropped per pass |
| 128 in flight, 2-pass delay | 47.9 |
| 256 in flight, 2-pass delay | 44.0 |
| Refills land instantly | 37.6 |
| Perfect foresight (Belady) | 18.6 |

A second simulation covers the 85 passes after a prefill that borrowed 24 slot rows, with a 1-pass delay:

| [SIMULATED] | Distinct misses per pass |
|---|---|
| Today: 64 in flight, old contents restored, last 128 prompt tokens fed to the policy | 37.0 |
| 256 in flight only | 34.2 |
| Restore by current score only | 34.3 |
| 512 prompt tokens only | 32.4 |
| All three | 26.6 (−28%) |
| Today's policy with 134 slots | 28.6 |
| All three with 134 slots | 19.5 |

**Production drops are unknown.** The server does not report dropped refills, and the logs at 178 or more slots show 0 dropped [MEASURED]. The cap may matter only at small slot counts, or not at all. Experiment 2 settles this.

## 3. Ranked improvements

Items 2, 3, 4 and 6 all reduce the same miss stall. **Their gains do not add.**

All commands run from the repo root. `maavo-server` holds the GPU lock, so stop it first. `scripts/serve.sh` takes the lock itself; do not wrap it again.

### 1. Stop the first round from fixing the draft length

**Problem.** `DraftController::choose()` tries k=3, then 2, then 1 in the first three rounds. `update()` stores the first timing as is, and later corrects only the k that was used (weight 0.1). k=3 is therefore charged with the slow first round.
- In 47 of 54 production requests the draft count equals exactly 6 + (rounds − 3) × k, meaning k never changed after the three trial rounds [MEASURED counts].
- In all 36 adaptive requests of the M9.5b traces, k=3 was never chosen after round 20 [MEASURED].

**Change.** Leave the first rounds after prefill out of the cost estimate. Track one shared slowdown factor over a table of per-k cost ratios, so a slow period affects every k equally. Re-time a k that has not been used for a while.

**Expected gain**
- **math_1:** up to about +13 tok/s [ESTIMATE]. The k=3 round is 20.26 + 1.49 (extra hit compute, M7.20 N=3 to N=4) + 1.04 (17 more misses × 61 µs) + 2.2 (draft) = 24.98 ms. At 3.446 tokens per round (M5.5) that is 138.0 tok/s against 124.18. The older headless M5.5 comparison showed only 172.59 against 165.49, or +4.3%.
- **chat_1:** up to 5.5%. The same output ran at 111.73 tok/s when settled near k=1 and 105.865 at k=2 [MEASURED; 3 and 6 requests].
- **code_1 and T=1 sampling:** about 0. An earlier headless T=1 test of the static cost table gave −1.57 tok/s, CI [−4.78, +1.63] [MEASURED], so sampling must be checked for a loss.

**Risk:** low. Draft length can affect floating-point paths, so greedy hashes must be compared.
**Files:** `src/engine/spec.h`, `src/engine/spec.cpp`, controller unit test.

**Experiment, no code change.** Compare today's controller with the existing static cost table and with fixed k=3:

```bash
systemctl --user stop maavo-server
mkdir -p bench/results/m7.21
cat > bench/results/m7.21/k_ab.sh <<'EOF'
MODEL=$(ls "$HOME"/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf | head -1)
COMMON="--model $MODEL --model-id qwen4-35b-a3b --exec window --coop --experts cache --cache-profile bench/results/m2.3/expert_profile_iq4xs.bin --ctx 131344 --mtp-vocab 32768 --mtp-list config/draft_vocab_corpus.i32 --prefix-reuse --sessions 4 --port 8081 --cache-reserve 5120 --wgs 52 --park-mib 2048"
i=0
for arm in "--spec 3 --spec-adaptive" "--spec 3 --spec-adaptive --spec-static-cost" "--spec 3" "--spec 3" "--spec 3 --spec-adaptive --spec-static-cost" "--spec 3 --spec-adaptive"; do
  i=$((i+1)); L=bench/results/m7.21/k_$i.log; echo "arm: $arm; $(uptime)" > $L; grep MemAvailable /proc/meminfo >> $L
  MAAVO_M95B_ROUNDS=1 build_release/maavo-server $COMMON $arm >> $L 2>&1 &
  S=$!
  until curl -sf localhost:8081/health >/dev/null; do kill -0 $S || break; sleep 1; done
  for r in 1 2 3; do for p in chat_1 code_1 math_1; do
    python3 -c 'import json,sys; print(json.dumps(dict(model="qwen4-35b-a3b",messages=[dict(role="user",content=open(sys.argv[1]).read())],max_tokens=256,temperature=0)))' bench/prompts/$p.txt |
      curl -s localhost:8081/v1/chat/completions -H 'Content-Type: application/json' -d @- |
      python3 -c 'import json,sys,hashlib; m=json.load(sys.stdin)["choices"][0]["message"]; print(sys.argv[1], hashlib.sha256(((m.get("reasoning_content") or "")+"|"+(m.get("content") or "")).encode()).hexdigest()[:12])' $p >> $L
  done; done
  kill -INT $S; wait $S
done
EOF
scripts/gpu_run.sh bash bench/results/m7.21/k_ab.sh
```

The whole batch holds one GPU lock. The script has not been executed. It gives two servers and six timed requests per prompt and arm; read tok/s from the server lines in `k_*.log`.
**Kill if** neither alternative beats today's controller by at least 3% on math_1. Before acceptance, also run T=1 sampling.

### 2. Faster and better-aimed refills after prefill

**Change**
- Raise `max_inflight` from 64 to 256.
- After prefill, restore experts by current score instead of putting the old contents back.
- Feed the policy the last 512 prompt tokens instead of 128 (`kRouteKeep`).
- Report refills, rejections and drops in the server timing line.

**Expected gain [ESTIMATE from SIMULATED −28% misses]**
- math_1: 0.28 × 4.68 = 1.31 ms per round, about +8 tok/s.
- Long: 0.28 × 7.47 = 2.09 ms per round, about +8 tok/s.
- This assumes misses fall equally in production. It could be 0 if refills are not being dropped or delayed.
- It may also shorten the slow first round. That part has no estimate.

**Risk:** medium. More refills in flight compete with demand misses for the same PCIe link. The simulator does not model that.
**Files:** `src/engine/expert_cache.{h,cpp}`, `src/engine/prefill.cpp`, `src/server/engine_backend.cpp`.

**Experiment, no code change:**

```bash
MODEL=$(ls "$HOME"/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf | head -1)
mkdir -p bench/results/m7.21
scripts/gpu_run.sh build_release/maavo-long --model "$MODEL" --mode depth --lens 4096,16384 --ctx 131344 --n 256 --runs 3 --no-plain --fixk 2 \
  --cache-slots 119 --cache-reserve 5120 --cache-profile bench/results/m2.3/expert_profile_iq4xs.bin \
  --mtp-file "$HOME/ai/models/gguf/unsloth-qwen4/MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf" \
  --vram-file /sys/class/drm/card1/device/mem_info_vram_used > bench/results/m7.21/drops_119.log 2>&1
grep 'policy:' bench/results/m7.21/drops_119.log
```

`maavo-long` uses 60 workgroups, so use the counters and not the speed. **Kill the cap change if** drops are below about 2 per pass. The other two changes need a one-line prototype each.

### 3. Use idle VRAM for slots, and give it back when the desktop needs it

**Evidence.** One slot row costs about 66.7 MiB (7936 / 119). At 119 slots, the lowest free VRAM seen was 2569 to 3606 MiB [MEASURED, `bench/results/displaytune/`]. A 4096 MiB reserve gives 134 slots. In one pilot pair at 52 workgroups it gained 4.4% (chat), 5.3% (code), 9.8% (math) and 5.0% (long) [MEASURED, one pair only].

**What changed since the rejection.** The tests ruled out a *fixed* 4096 MiB reserve because 1287 MiB was left after normal browser growth. That stands. The untried idea is to start larger and shrink when needed:
- **Safer version:** the launcher watches free VRAM in sysfs and, when the server is idle, restarts it with the larger reserve. No new driver calls, but VRAM stays low until the server is idle, and a restart must preserve sessions.
- **Faster version:** release slot rows at runtime. **This conflicts with the M7.4c rule** that map, unmap and release are never called at runtime, which was made after GPU faults. It needs a design decision.

**Expected gain:** about +4 to +12 tok/s for 15 more slots, from the pilot pair (4.4% to 9.8%) [ESTIMATE].
**Risk:** medium for the restart version, high for runtime release.
**Files:** `scripts/maavo.sh` for the restart version; also `src/engine/engine.cpp`, `src/gpu/vmm.h`, `src/engine/expert_cache.cpp` and the platform layer for runtime release.

**Experiment** (takes the lock through `serve.sh`; stops the server if free VRAM falls below 1536 MiB):

```bash
python3 bench/results/displaytune/run.py bench/results/displaytune/m721_reserve.jsonl 4 cur=5120:52 res4=4096:52
```

**Kill if** the gain is below 3% over 4 pairs.

### 4. Copy missing experts while the hits compute

**Change.** Once a layer's experts are known, a few workgroups copy the missing ones to VRAM staging while the rest compute the hits. Prefill already does this (M6.6a). Decode does not.

**Expected gain.** Upper bound of 1.8 to 2.0 ms per N=3 round, from a per-layer overlap model on the simulated misses. That is about +7 to +12 tok/s; half is more realistic [ESTIMATE]. After item 2 there is less left to win.
**Risk:** high. It adds synchronisation inside the persistent kernel, takes workgroups from hit compute, and earlier edits to this kernel moved timing by 0.1 to 0.9 ms through code generation alone.
**Files:** `src/kernels/hip/window_common.h`, `decode_window.hip`, the speculative window kernels, and the staging allocation in `src/engine/engine.cpp`.

**Experiment, no code change.** Measure the per-phase cost of misses at 119 slots against 188:

```bash
MODEL=$(ls "$HOME"/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf | head -1)
for s in 119 188; do scripts/gpu_run.sh build_release/maavo-long --model "$MODEL" --mode passes --lens 4096 --ns 2,3,4 --prof --ctx 131344 --runs 3 \
  --cache-slots $s --cache-reserve 512 --cache-profile bench/results/m2.3/expert_profile_iq4xs.bin \
  --vram-file /sys/class/drm/card1/device/mem_info_vram_used > bench/results/m7.21/phase_$s.log 2>&1; done
```

The 188-slot arm needs the monitors off the dGPU. If it does not fit, run only 119 and compare with the M7.7 188-slot profile. **Kill if** the expert phases grow by less than 2 ms per N=3 pass.

### 5. 56 or 60 workgroups with monitors attached

**Evidence.** Going from 40 to 52 workgroups raised pooled short greedy decode from 104.22767542694007 to 113.74936827801622 tok/s [MEASURED]. The plan lists 60 with monitors as untested.
**Expected gain:** about +2 to +4%, or +2 to +5 tok/s [ESTIMATE, a judgement from the diminishing 40 to 52 gain]. It cannot reduce the miss stall.
**Risk:** the desktop may stutter or the GPU may fault. Greedy text at 23815 tokens already differed between 40 and 52 workgroups.
**Files:** `scripts/maavo.sh` only.

```bash
python3 bench/results/displaytune/run.py bench/results/displaytune/m721_wg.jsonl 4 wg52=5120:52 wg56=5120:56 wg60=5120:60
```

**Kill if** any amdgpu fault is logged, frame times get worse, or the gain is below 2%.

### 6. Offer UD-IQ3_XXS as a desktop speed option

**Evidence.** The file is on disk. Its experts total about 14.1 GB against 17.45 GB, which gives about 147 slots at the same reserve and about 19% fewer bytes per miss [ESTIMATE from file sizes]. The simulator gives 23.1 distinct misses per pass at 147 slots against 37.0 at 119 [SIMULATED].
**Expected gain [ESTIMATE].** The miss stall scales by 23.1/37.0 × 0.81 = 0.51. That saves about 2.3 ms on math_1 (+15 tok/s) and 3.7 ms on long (+16 tok/s). Different kernels for the smaller format could change this either way.
**Risk:** lower output quality. It ranks last for that reason, not for its size. The IQ4 expert profile may also not suit it.
**Files:** `scripts/maavo.sh` and `scripts/serve.sh` for a model option.

```bash
IQ3=$(ls "$HOME"/ai/models/gguf/unsloth-qwen4/UD-IQ3_XXS/*.gguf | head -1)
scripts/gpu_run.sh build_release/maavo-long --model "$IQ3" --mode depth --lens 4096,16384 --ctx 131344 --n 256 --runs 3 --no-plain --fixk 2 --cache-reserve 5120 \
  --mtp-file "$HOME/ai/models/gguf/unsloth-qwen4/MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf" \
  --vram-file /sys/class/drm/card1/device/mem_info_vram_used > bench/results/m7.21/iq3.log 2>&1
```

Compare with the log from experiment 2. **Kill if** the gain is below 10%, or the quality loss is unacceptable.

## 4. Considered and not proposed

| Idea | Why not |
|---|---|
| CPU computes missed experts (rejected in M9.6) | It saves about 18 µs per miss. About 20 distinct misses per token gives at most about 1.1 ms per N=3 round [ESTIMATE], while using six cores the desktop also needs, and it is not bit-exact. |
| Prefetch from experts that occur together | The best 4 guesses per routed expert catch only 21.7 to 28.4% of misses and cost far more copies than they save [SIMULATED]. |
| Prefetch with an early router pass | It catches 62.9 to 66% of misses (M2.3), but the extra work costs about 2.3 ms per N=3 pass [ESTIMATE from M7.7 phase times], which removes the gain. |
| Different cache half-life | 64 to 250 tokens are nearly equal in simulation, and M7.7 found no effect at larger slot counts. |
| Never admitting some experts | Not better in simulation. |
| DMA refills | Forbidden after wrong tokens and a GPU hang (M4.1). |
| Smaller encoding for cold experts only | Lossy, needs a KL gate and approval. Even at about 0.53 of the size, a layer needs about 238 MB and has about 203 MB [ESTIMATE]. |
| Saving KV memory | KV growth takes only 3 slots at 18K to 20K tokens, worth about 1 to 2% [ESTIMATE]. |

## 5. What the data cannot answer

- **Distinct misses in production.** The server counts selections, so an expert picked by two tokens counts twice. The last passes of a request may also be counted in the next one.
- **Dropped refills and refill delay in production.** Neither is reported.
- **Per-phase timings at 52 workgroups with monitors.** The split between miss stall and other GPU work comes from a regression.
- **The desktop cost of the first round and of k=3 on short prompts.** Both come from headless data or estimates.
- **Whether the changes add up.** No combination was simulated beyond those shown in section 2.
- **Frame smoothness above 52 workgroups.**

## 6. Suggested order

Run experiments 1 and 2 first. They need no code and decide the two best candidates. Add the refill counters to the server with whichever change comes first. Start item 4 only if a large miss stall remains after item 2.
