# M7.18 report: the cost of a kernel boundary on one stream (research)

Task: find out why an extra kernel boundary in the window costs about 19 µs (M7.17, section 4.1) instead of the 2–3 µs the design assumed, and how to make it cheaper.

Method: standalone microbenchmarks under `scripts/study/m7_18_*`. They measure on the GPU clock, not with rocprofv3 (see "Not done").

Machine state:
- The production server and Strata were stopped.
- Other agents' GPU jobs ran between my lock holds, so the load average was 2.1–4.1 during the runs. Each group's file logs it.
- Every number below is a median over 60 to 6000 boundaries from one lock hold. Configurations inside a hold are interleaved (rounds ABAB…).
- The numbers are therefore relative comparisons. They are not quiet-machine absolutes.

## 1. Summary

- **A plain dependent boundary on one HIP stream costs 2.2 µs on the GPU.** This is kernel A's last instruction to kernel B's first instruction, with a 60-WG kernel that uses scratch like the production kernels. All HIP launch APIs give the same number: `hipModuleLaunchKernel`, `hipLaunchKernel`, `hipExtLaunchKernel` and `hipExtModuleLaunchKernel`. A hipGraph gives the same as well. The design's 2–3 µs is right for this path.
- **A cooperative launch (`hipModuleLaunchCooperativeKernel` / `hipLaunchCooperativeKernel`) costs 11.7–11.9 µs per boundary.** That is 9.5 µs more than a plain launch.
  - The cost is the same from 1 WG to 120 WGs and for every kernel footprint I tried.
  - No HIP or ROCr environment knob changes it.
  - Graph capture makes it worse: 16.3 µs.
  - The packet log shows why. HIP sends each cooperative kernel to a second hardware queue and hands off between the two queues with barrier-AND packets (section 3.3).
  - `maavo-long` always launches cooperatively (`src/tools/long/main.cpp:170`), and so do `--coop` runs. The M7.17 segments were cooperative unless `MAAVO_SPEC_SEG_COOP=0`.
- **Fence scopes are a small part of the cost.**
  - With direct AQL dispatch (ROCr, user level) the same boundary costs 2.46 µs with system-scope fences and 2.19 µs with agent scope. This matches what HIP emits.
  - Acquire `none` with release `agent` gives 1.32 µs.
  - So the acquire-side cache invalidate costs about 0.9 µs and a system-scope release about 0.3 µs.
- **The code the kernels execute matters.** When the kernel executes a large straight-line code stream, the gap grows: 64 KB executed gives 6.4 µs (agent scope), 256 KB gives 22.9 µs, 1 MB gives 62.7–79.1 µs. With acquire `none`, 64 KB costs nothing extra; from 256 KB up the cost appears even without fences. The mechanism is not attributed. The production window code object is 1.2 MB, so this is a likely part of the rest of the 19 µs.
- **Side finding: workgroup placement.**
  - A 256-thread kernel **without scratch** (16 or more WGs, HIP launch) gets WGs on only 18 of the 30 WGPs at first, two WGs each. The remaining WGs wait until earlier WGs finish.
  - The same kernel with scratch uses all 30 WGPs.
  - The M7.17 class kernels match this pattern (256 threads, scratch 0). This may explain the MoE-down class kernel's unexplained +70 µs per layer. It is not attributed or confirmed in the engine (section 3.6).
- **Best achievable boundary cost, measured.**
  - 2.2 µs: plain HIP launch.
  - 1.3 µs: direct AQL dispatch with acquire `none` and release `agent`.
  - Against the measured 11.7–11.9 µs cooperative boundary that is −9.5 µs per boundary with a plain launch, or about −10.4 µs with AQL.
  - The rest of the 19 µs is kernel start-up in the real window kernel. These microbenchmarks did not measure it (section 4).

## 2. Harness

- `m7_18_gap.hip` (HIP):
  - Launches M (100–200) back-to-back dependent kernels on one non-blocking stream.
  - Every WG stamps `s_memrealtime` (100 MHz) at its first and last instruction into per-launch min/max slots.
  - **gap** = earliest first stamp of kernel i+1 − latest last stamp of kernel i.
  - Also printed: **durExtra** (kernel duration minus the spin time), **wgSpread** (latest − earliest WG start within one kernel), wall time and host enqueue time per launch, and an idle lock-step cycle (one launch + `hipStreamSynchronize`, minus the kernel duration).
  - Every WG spins for `spin` µs so that the next launch is always queued before the previous one ends.
- `m7_18_aql.cpp`: the same kernels and stamps, dispatched directly through ROCr (`hsa_queue_create`, hand-written AQL packets).
  - It sets the barrier bit, the acquire/release fence scopes, the doorbell policy, completion signals and optional barrier-AND packets between kernels.
  - It uses no root and no driver change.
- `m7_18_shim.cpp` + `m7_18_pkts.py`: an `LD_PRELOAD` shim. It copies every AQL packet HIP writes, at doorbell time, without changing any packet.
- `m7_18_k.h` / `m7_18_k.hip`: the study kernels.
  - `k_scratch`: 1040 B/lane scratch. **This is the reference kernel**, because the production window kernels spill and therefore use scratch.
  - `k_big`: LDS 31472 B + VGPR ~252 + scratch + 272 B kernarg.
  - `k_base`, `k_lds`, `k_vgpr`, `k_pad256/1024/3000`: footprint variants without scratch.
  - `k_code16k/64k/256k/1m`: straight-line code executed once per WG.
  - `k_skip256k/1m`: the same code in an uncalled function.
  - `k_gbar_t/_s`: a software grid barrier with a bounded 5 ms wait.
  - `k_wg`: per-WG start, end and hardware-id dump.
- `m7_18_build.sh` builds the binaries (CPU only). `m7_18_run.sh <group>` runs one group, which is one lock hold. Outputs go to `bench/results/m7.18/<group>.txt`.

All tables use 256 threads per WG and a spin of 30 µs, unless a row says otherwise. Values are in µs and are medians unless marked. Every row in a table comes from the same lock hold.

## 3. Measurements

### 3.1 Launch API (HIP, `k_scratch`, 60 WGs; `api.txt`, `graph.txt`)

| API | gap p10 / med / p90 | wall per launch | host enqueue per launch | idle cycle |
|---|--:|--:|--:|--:|
| hipModuleLaunchKernel | 2.16 / 2.20 / 2.24 | 37.79 | 0.53 | 15.80 |
| hipLaunchKernel | 2.16 / 2.20 / 2.24 | 37.77 | 0.57 | 15.89 |
| hipExtLaunchKernel | 2.16 / 2.20 / 2.24 | 37.76 | 0.58 | 15.73 |
| hipExtModuleLaunchKernel | 2.16 / 2.20 / 2.24 | 37.72 | 0.53 | 15.71 |
| hipModuleLaunchCooperativeKernel | 11.23 / 11.88 / 12.68 | 48.32 | 1.11 | 22.83 |
| hipLaunchCooperativeKernel | 11.20 / 11.88 / 12.68 | 48.28 | 1.14 | 22.90 |
| hipExtLaunchKernel + `hipExtAnyOrderLaunch` | negative (−136.52 med) | 37.91 | 0.59 | 16.02 |
| hipGraph replay of 200 normal launches (`graph.txt`) | 2.18 / 2.23 / 2.28 | 40.61 | 0.01 | – |
| hipGraph replay of 200 cooperative launches | 15.76 / 16.36 / 17.23 | 53.07 | 1.94 | – |

- `hipExtAnyOrderLaunch` drops the dependency: the kernels overlap, so the gap is negative. It cannot be used between dependent phases.
- A graph does not lower the GPU-side gap. For a normal launch it only moves the host enqueue cost (0.53 → 0.01 µs per launch).
- With spin 0 (the host-bound case, `api.txt` second block) the gaps are the same: 2.18–2.19 normal, 11.76–11.79 cooperative.

### 3.2 AQL fence scopes, barrier bit, extra packets (direct ROCr dispatch, `k_scratch`, 60 WGs; `aql.txt`, `code.txt`, `code2.txt`)

Scope 2 = system, 1 = agent, 0 = none. All rows have the barrier bit set and a single doorbell, unless stated.

| acquire / release | gap p10 / med / p90 |
|---|--:|
| system / system | 2.43 / 2.46 / 2.49 |
| system / agent | 2.16 / 2.20 / 2.24 |
| system / none | 2.16 / 2.20 / 2.24 |
| agent / system | 2.43 / 2.45 / 2.51 |
| **agent / agent (what HIP emits, 3.3)** | 2.16 / 2.19 / 2.24 |
| agent / none | 2.16 / 2.19 / 2.23 |
| none / system | 1.55 / 1.59 / 1.64 |
| **none / agent** | 1.29 / 1.32 / 1.36 |
| none / none | 1.30 / 1.32 / 1.35 |
| system / system, one doorbell per packet | 2.43 / 2.44 / 2.48 |
| system / system, completion signal on every packet | 4.08 / 4.12 / 4.27 |
| system / system, barrier-AND packet between kernels | 4.67 / 4.71 / 4.76 |
| agent / agent, barrier-AND packet between kernels | 4.20 / 4.24 / 4.28 |
| barrier bit off (system or none) | negative: the kernels overlap |

- Release none or agent at the end of kernel i saves 0.26 µs against a system-scope release (the L2 writeback).
- Acquire none at the start of kernel i+1 saves 0.87 µs against agent or system scope (the L1 / K$ / I$ invalidate). System and agent acquire cost the same here.
- Each extra packet the CP must process costs about 1.7–2.3 µs: a completion signal costs 1.66, a barrier-AND 2.25 (system) or 2.05 (agent).
- The doorbell policy does not matter on the GPU side.
- Grid size with the same fences (`aql.txt` third block):
  - 1 WG: 2.48 / 2.08 / 1.20 µs (sys / agent / none).
  - 60 WGs: 2.44 / 2.17 / 1.32 µs.
  - 120 WGs: 6.94 / 6.98 / 1.32 µs.
  - 480 WGs: 2.71 / 2.48 / 1.56 µs.
  - The 120-WG case (two WGs per WGP) costs about 4.7 µs more with fences, and nothing more with acquire none. Not attributed.
- Acquire `none` on a dependent kernel is safe only when kernel i+1 needs no invalidated cache.
  - Data written by kernel i reaches L2 through the release of kernel i. The per-CU vector L0 and the scalar cache of kernel i+1 start with whatever lines they still hold from before.
  - Engine kernels that read buffers the previous kernel wrote would have to use loads that bypass or invalidate L0 (`glc`/`dlc`, or a `buffer_gl0_inv` / `buffer_gl1_inv` at kernel start).

### 3.3 Packets HIP emits (`shim.txt`, `pk_*.bin`)

Counts over one shim run (`M=50`, 4 kernel batches including warm-ups; queue 1 is HIP's internal blit/utility queue):

| launch | stream queue | other queue | per launch |
|---|---|---|---|
| normal (`modk`, `hipk`) | KERNEL, barrier 1, acquire agent, release agent, no completion signal; a system-scope BARRIER_AND only at synchronization points (41 per 237 kernels) | – | 1 packet |
| graph (normal) | the same KERNEL packets; 19 barrier-AND for 203 kernels | – | 1 packet |
| cooperative (`modcoop`) | one system-scope BARRIER_AND per launch (237) | queue 2: BARRIER_AND (scope none, waits on the stream), KERNEL (agent/agent), BARRIER_AND (system, signals back) per launch | 4 packets on 2 queues |
| graph (cooperative) | 411 BARRIER_AND for 200 kernels | as above | 4+ packets |

- **The cooperative path is a cross-queue handoff with signals.** Each launch waits for a signal from the other queue and also pays one or two extra packet costs (3.2: about 2 µs each). That adds up to the measured +9.5 µs.
- The cooperative KERNEL packet itself has the same agent/agent header as a normal one.
- A plain launch emits exactly the packet that 3.2 measures at 2.19 µs.

### 3.4 Kernel footprint and kernarg size (HIP, 60 WGs; `kern.txt`, `aql.txt`, `grid.txt`)

| kernel | normal launch gap | cooperative gap | AQL none/none gap |
|---|--:|--:|--:|
| k_scratch (1040 B/lane scratch) | 2.19 | 11.80 | 1.31 |
| k_big (LDS 31 KB + ~252 VGPR + scratch + 272 B kernarg) | 2.18 | 11.80 | 1.31 |
| k_base, k_lds, k_vgpr, k_pad* (no scratch) | unreliable (3.6) | unreliable (3.6) | 1.15–1.16 |

- With scratch, the LDS / VGPR / kernarg footprint has no measurable effect on the gap: k_big equals k_scratch in every mode.
- Kernarg size on the GPU side: k_pad3000 (3000 B kernarg) has the same AQL none/none gap as k_base (1.16 µs).
- The host enqueue times of the `k_pad*` / `k_big` rows (3.5 to 110 µs per launch) are **a harness artifact**, not a kernarg cost. The harness passed a device pointer as the by-value struct argument, so the runtime read the pad from VRAM over the BAR. They are not used.

Grid size (`grid.txt`, `k_scratch`, normal / cooperative):

| WGs | 1 | 15 | 60 | 90 | 120 | 240 | 480 |
|---|--:|--:|--:|--:|--:|--:|--:|
| normal launch | 2.19 | 2.16 | 2.18 | 2.18 | 6.40 | 2.48 | 2.48 |
| cooperative | 11.64 | 11.76 | 11.72 | 11.69 | 11.67 | n/a (limit) | n/a (limit) |
| k_big normal | 2.20 | 2.07 | 2.19 | 9.76 | 6.40 | 6.44 | 6.44 |

- The cooperative launch refused 240 and 480 WGs ("too many blocks in cooperative launch"). k_big refused above 60.

### 3.5 Code footprint (`code.txt`, `code2.txt`; `k_code*` execute N bytes of straight-line `v_add` once per WG, scratch on)

| executed code | AQL sys/sys | AQL agent/agent | AQL none/agent | AQL none/none | HIP normal | HIP cooperative |
|---|--:|--:|--:|--:|--:|--:|
| none (k_scratch) | 2.48 | 2.20 | 1.34 | 1.34 | 2.18 | 11.68 |
| 16 KB | 4.04 | 2.11 | 1.24 | 1.24 | – | – |
| 64 KB | 8.47 | 6.44 | 1.32 | 1.34 | 6.47 | 12.51 |
| 256 KB | 24.68 | 22.86 | 21.83 (p10 1.23) | 21.84 (p10 1.23) | 23.03 | 12.06 |
| 1 MB | 62.68 | 79.07 | 63.88 | 63.85 | 32.72 | 15.22 |
| 1 MB in the object but never called (k_skip1m) | – | 6.42 (with WG serialization, 3.6) | – | 1.31 | 6.44 | 12.55 |

- The start stamps come before the code block in the ISA (checked with `llvm-objdump`). The extra time is therefore before kernel i+1's first instruction, or at kernel i's end.
- Code that is only present in the object costs nothing (k_skip1m with none/none: 1.31 µs).
- Executed code costs time.
  - Up to 64 KB, the cost depends only on the acquire scope, which points to the instruction-cache invalidate.
  - From 256 KB up, the cost is there even without any fence. Its mechanism is **not attributed**.
- The cooperative path is not slower for 64–256 KB: the cost is hidden inside its own handoff time.
- How much code one window segment executes is not known. The production code object is 1.2 MB, and one segment runs a contiguous part of it.

### 3.6 Side finding: WG placement of no-scratch kernels (`placement.txt`, k_wg per-WG dump)

60 WGs × 256 threads, spin 30 µs, HIP launch:

| kernel | WGs that start at t = 0 | WGPs used at t = 0 |
|---|--:|--:|
| no scratch (sleep spin, busy spin, LDS, no `__syncthreads`: all the same) | 36 | 18 of 30, two WGs each |
| with scratch (scratch access before or after the spin) | 60 | 30 of 30, two WGs each |
| no scratch, 64 or 32 threads per WG | 60 | – |

- The other 24 WGs start only when earlier WGs finish, at +30, +60 and +90 µs. 16 WGs give 12 at t = 0; 120 WGs give 30.
- The unused WGPs are the same in every run: hardware ids 0x0 and 0x2 in each of the six shader arrays, plus some more at 120 WGs.
- In the AQL runs, the effect depends on the fences.
  - `k_lds` and `k_pad3000` without fences run all WGs at once (wgSpread 1.7 and 3.2 µs).
  - With agent or system fences they serialize (wgSpread 92 and 152 µs).
  - `k_vgpr` serializes in all modes.
- Not attributed. Candidates: an SPI wave-launch or CU-reservation rule that applies only to dispatches without scratch, or WGP power state.
- Relevance:
  - The production window kernels use scratch and are not affected; their grid barrier works.
  - The M7.17 class kernels (256 threads, VGPR 163–252, scratch 0, 60–90 WGs) fit the affected pattern.
  - A 60-WG class kernel whose WGs run in two or three waves of placement would take two to three times its solo time. That could be the "MoE-down class kernel adds about 70 µs per layer" of M7.17 section 6. This is a hypothesis to test, not a result.

### 3.7 Grid barrier with a normal launch (`gbar.txt`)

**Inconclusive. The test is faulty.**

- Setup: `k_gbar_t` (no scratch) and `k_gbar_s` (scratch), 60 WGs, normal and cooperative HIP launches and three AQL fence modes, with a 5 ms bound on the barrier wait.
- Result: every configuration reached the bound (durExtra 5003–5004 µs). This includes the cooperative launches, and `modk k_gbar_s`, where all 60 WGs started within 1.76 µs.
  - Exception: AQL agent/agent `k_gbar_s` had a median durExtra of 218.92 µs.
- A barrier that fails with every WG resident is a bug in my kernel or harness. It is not a co-residency result. One suspect: the HIP harness clears the counters with `hipMemset` on the null stream while the kernels run on a non-blocking stream.
- Not debugged further. The question stays open: is a plain launch of the persistent grid safe? Section 5, option 2 depends on it.
- The engine's own barrier with `persistent_coop = false` is the default path of `maavo-run` / `maavo-server`, and the M7.17 report ran `MAAVO_SPEC_SEG_COOP=0` without a reported hang. That is indirect evidence only.

### 3.8 Environment knobs (`env.txt`, `env2.txt`; normal / cooperative `k_scratch` gap, graph gap)

| setting | normal | cooperative | graph |
|---|--:|--:|--:|
| none (baseline) | 2.19 | 11.72 | 2.19 |
| HIP_FORCE_DEV_KERNARG=0 / =1 | 2.19 / 2.19 | 11.74 / 11.75 | 2.19 / 2.19 |
| DEBUG_CLR_KERNARG_HDP_FLUSH_WA=0 / =1 | 2.19 / 2.19 | 11.72 / 11.75 | 2.19 / 2.19 |
| AMD_DIRECT_DISPATCH=0 / =1 | 2.19 / 2.19 | 11.74 / 11.76 | 2.18 / 2.19 |
| GPU_FLUSH_ON_EXECUTION=1 | 11.04 | 21.50 | 2.19 |
| ROC_SYSTEM_SCOPE_SIGNAL=1 | 2.19 | 11.72 | 2.20 |
| ROC_SYSTEM_SCOPE_SIGNAL=0 | **did not finish** (the 290 s group timeout killed it; no leftover process afterwards) | | |
| ROC_USE_FGS_KERNARG=0 | 2.20 | 11.72 | 2.18 |
| ROC_SKIP_KERNEL_ARG_COPY=1 | 2.19 | 11.76 | 2.19 |
| DEBUG_CLR_DOORBELL_SKIP=1 | 2.19 | 11.76 | 2.18 |
| AMD_OPT_FLUSH=0 (system-scope fences) | 2.45 | 12.04 | 2.48 |
| HIP_LAUNCH_BLOCKING=0 | 2.19 | 11.79 | 2.20 |
| DEBUG_CLR_GRAPH_PACKET_CAPTURE=0 / =1 | 2.19 / 2.20 | 11.73 / 11.76 | 2.19 / 2.18 |
| HSA_ENABLE_SCRATCH_ALT=1 | 2.19 | 11.72 | 2.19 |
| HSA_ENABLE_INTERRUPT=0 | 2.19 | 11.74 | 2.19 |

- No knob lowers either gap. `AMD_OPT_FLUSH=0` switches HIP to system scope (+0.26 µs, matching 3.2).
- `GPU_FLUSH_ON_EXECUTION=1` makes every launch synchronous.
- The ROCr scratch knobs (`HSA_NO_SCRATCH_RECLAIM=1`, `HSA_SCRATCH_SINGLE_LIMIT`, `HSA_SCRATCH_SINGLE_LIMIT_ASYNC`, `HSA_ENABLE_SCRATCH_ASYNC_RECLAIM=0`) change neither the gap nor the scratch kernel's duration (`scratch_env.txt`).

## 4. Attribution of the 19 µs

What the microbenchmarks show, for one added boundary in a cooperative chain like M7.17's:

| part | µs | source |
|---|--:|---|
| CP packet processing + end-of-kernel / start-of-kernel cache maintenance (agent scope), plain launch | 2.2 | 3.1, 3.2 |
| of which the acquire invalidate | 0.87 | 3.2 |
| of which a system-scope release (not used by HIP) | +0.26 | 3.2 |
| cooperative-launch extra: second queue, barrier-AND handoff | +9.5 | 3.1, 3.3 |
| **cooperative boundary, measured** | **11.7–11.9** | 3.1, 3.4 |
| executed-code effect (64 KB: +4.3 at agent scope; ≥256 KB: +20 and more) | not known for the real segments | 3.5 |
| rest of M7.17's 19.2 / 19.5 / 18.9 µs: window-kernel start-up (state reload at segment start, cold I$/K$/L0 after the acquire, wave launch of 8 × 60 waves at 256 VGPR, first scratch touch) | about 7 (19.2 − 11.8, my subtraction) | not measured here |

- **The packet processor itself is not the bottleneck:** a single plain dispatch packet costs 1.3 µs including the wave launch.
- **The cooperative path is the dominant part:** about half of the 19 µs.
- The cache writeback/invalidate costs about 0.9 µs at agent scope (1.1 µs at system scope).
- Wave launch of a large footprint (LDS 31 KB, 252 VGPR, scratch) adds nothing measurable, provided the kernel uses scratch.
- The roughly 7 µs rest is inside the real kernel and needs a trace of the real kernel (section 6).

## 5. What is achievable and how to get it in the engine

Measured boundary costs, best first:

1. **AQL dispatch with acquire `none`, release `agent`, barrier bit set: 1.32 µs** (−10.4 µs against cooperative). To use it, the engine would need:
   - A ROCr queue of its own (`hsa_queue_create`), its own kernarg buffers and packet writes, in the platform layer (D11). The harness `m7_18_aql.cpp` is about 120 lines of the needed code.
   - The code object loaded through `hsa_executable_*` (a raw ELF; the HIP fat binary is not accepted: "The code object is invalid"). Alternatively the HIP module stays and the kernel object handle is obtained some other way, which is not studied.
   - Every dependent kernel must start with an explicit L0/L1 invalidate, or read the previous kernel's outputs with coherent loads, because acquire none skips the invalidate (3.2). Getting this wrong gives stale data, so it needs the exactness tests.
   - Synchronization with HIP work (copies, the sampler) on the same queue, through signals or barrier-AND packets. Those cost about 2 µs each (3.2), so they belong only at the ends of a chain.
   - This is a large change for about 0.9 µs over option 2.
2. **Plain `hipModuleLaunchKernel` for every launch of the persistent grid: 2.2 µs** (−9.5 µs per boundary against cooperative). This needs no new code: it is the engine's default without `--coop` (`engine.cpp:1930`, `persistent_coop = false`).
   - Co-residency is then checked by the engine's own occupancy test (`engine.cpp:1841`), not guaranteed by the runtime.
   - It holds only if no other process runs on the GPU at the same time and every WG is actually placed at once. Section 3.6 shows that the second condition fails for kernels without scratch. The window kernels use scratch. My grid-barrier test is inconclusive (3.7).
   - `maavo-long` hard-codes `persistent_coop = true`. A per-tool or per-launch switch would be needed to use the plain launch there.
   - For M7.17-style segments: `MAAVO_SPEC_SEG_COOP=0` already exists in the attempt patch. It was measured only on the first (126 µs) version, not on the final 19 µs version.
3. hipGraph: no gain on the GPU side (2.2 µs normal, 16.3 µs cooperative). It only removes host enqueue time, which is not the problem here.
4. HIP / ROCr environment knobs: none helps (3.8).

**Expected effect for M7.17-style splits, as an estimate only (not measured):** about 19 − 9.5 = 9.5 µs per boundary with plain launches, or about 8.6 µs with AQL none/agent. The executed-code effect and the real kernel's start-up remain.

## 6. Not done / open

- **No rocprofv3 trace.** The GPU-clock stamps measure the same interval, first instruction to last instruction, more directly, so I did not add the tracer. Neither the M7.17 split build nor a rocprofv3 trace of it was made. The remaining ~7 µs of the real window kernel's start-up is therefore not attributed.
- Measurement, with the server stopped: rebuild the M7.17 attempt in a scratch worktree (`git apply docs/reports/task_m7.17_full.patch`) and repeat the split screen once with `MAAVO_SPEC_SEG_COOP=0`. Same command as M7.17 section 4.1, mask 0 and mask 31, at N=2..4. The difference between masks 31 and 0, divided by 110, then gives the plain-launch boundary cost in the real kernel.
- The grid-barrier co-residency test (3.7) is faulty and needs fixing before plain launches of the persistent grid are relied on.
- The executed-code effect from 256 KB up (3.5) and the WG placement of no-scratch kernels (3.6) are measured but not explained.
- The 120-WG fence cost (+4.7 µs, 3.2 / 3.4) is not explained.
- `ROC_SYSTEM_SCOPE_SIGNAL=0`: the test process did not finish; not investigated.
- Kernarg size on the host side was not measured validly (3.4: harness artifact). On the GPU side it has no effect up to 3000 B.
- `hipExtLaunchKernel` was tried with flags 0 and `hipExtAnyOrderLaunch` only. I did not check for other flags.

## 7. Files

Study code, new and uncommitted:
- `scripts/study/m7_18_k.h`, `scripts/study/m7_18_k.hip`: kernels.
- `scripts/study/m7_18_gap.hip`: HIP harness.
- `scripts/study/m7_18_aql.cpp`: direct ROCr AQL harness.
- `scripts/study/m7_18_shim.cpp`, `scripts/study/m7_18_pkts.py`: AQL packet logger and decoder.
- `scripts/study/m7_18_build.sh`: build (CPU only).
- `scripts/study/m7_18_run.sh`: measurement groups `api kern grid spin graph env aql shim code code2 gbar`, one lock hold each. The `spin` group was not run.

Results in `bench/results/m7.18/` (git-ignored, main tree):
- `api.txt`, `kern.txt`, `grid.txt`, `graph.txt`, `aql.txt`, `shim.txt` + `pk_*.bin`, `code.txt`, `code2.txt`, `env.txt` (up to the unfinished `ROC_SYSTEM_SCOPE_SIGNAL=0` run), `env2.txt`, `scratch_env.txt`, `placement.txt`, `gbar.txt`.
- `b/`: binaries and the small helper scripts used for `placement.txt`, `scratch_env.txt`, `env2.txt` and `gbar.txt`.
- `kern.txt` comes from the earlier part of this task: no-scratch kernels with `--warm 300`, at load 3.2–3.8.

Not changed: `src/`, `docs/archive/MASTER_PLAN.md`.
