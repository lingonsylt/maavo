# Task M7.10 report: the GDN step imbalance

**Status: stopped early on "grid barrier timed out". Nothing is kept, and the kernel sources are back at HEAD `167ab9f`.** The imbalance is measured and its structure is understood. Every variant I built was bit-exact where it was hashed, but none beat the noise, and the last one (software-pipelined chains) was slower. I did not run the final-build deliverables: the 4K/32K A/B table, the quick.sh pair, the KL gate and ctest. There is no final build different from HEAD to run them on.

Tree: HEAD `167ab9f`, clean except for new scripts and one patch file (section 8). Build dir `build_m710` (HEAD sources). Nothing was committed and `docs/archive/MASTER_PLAN.md` was not touched. Every GPU command went through `scripts/gpu_run.sh`.

## 0. Grid barrier timeout (stopped as the rules require)

- **When:** 2026-12-15 about 09:47, `maavo-long --mode passes --prof --ns 3` with a debug variant (`p1s.co` = the pipelined-chain variant plus extra stamps). It aborted during the first pass with `window kernel: grid barrier timed out (abort flag set)`, exit 134.
- **Logs saved:** `bench/results/m7.10/timeout_p1s/m710_p1s_n3.log` and `kernel_log_0944_0950.txt`.
- **Not retried.** I stopped GPU work after this.
- **Kernel log:** at 09:47:02 the kernel logged `maavo-long: page allocation failure: order:0, mode:0xc0de0 (GFP_KERNEL|__GFP_HIGH|__GFP_ZERO...)` from the same process (PID 2454012). It came from the swap-out path of memory reclaim, followed by a `Mem-Info` dump showing 17.5 GB shmem, active swap and about 22 GB available at the time of the later `free`. I read this from `journalctl -k`; `dmesg` is not permitted.
- **Not proven:** that the page-allocation failure caused the hang. It is only the same process in the same minute.
- **Not shown:** that my kernel change is innocent. The same code object without the extra stamps ran 9 hash runs, 6 A/B processes and a per-WG run at N=3 and N=4 with no timeout.
- **Other stalls seen** (unexplained): one A/B process at N=3 (variant `h2m1`, rep 1) reported 44.125 ms per pass against 16.7 normal, and M7.9 reported a 1.4 s stall once. All three events (the timeout, this stall, the 1.4 s one) may share one cause. I did not investigate.
- **Suggested check:** memory pressure at engine open. The pinned expert store is about 17 GB on a 30 GB machine with active swap.

## 1. Per-WG imbalance of the GDN step (`MAAVO_WG_KIND=7`, 4K, build_m710 = HEAD)

Logs: `bench/results/m7.10/m710_base_n1.log`, `m710_base_n3.log`. Mean work per workgroup over all occurrences (3840 at N=1, 1260 at N=3):

| N | WGs 0..31 | WGs 32..59 | phase per occurrence |
|---|---|---|---|
| 1 | 16.5 to 17.2 µs (WGs 0, 1, 30, 31: 20.0 to 20.5) | 0.8 to 1.4 µs | 21.26 µs, 637.7 µs per pass |
| 3 | 26.9 µs (WGs 0, 1, 30, 31: 27.2 to 27.3) | 5.0 to 5.2 µs | 27.81 µs, 834.2 µs per pass |

**Imbalance:** one head per WG over 32 V heads, so 28 of 60 WGs have no step work.
- The slow set is not a "bad WGP". It is all 32 working WGs, with a flat profile. WGs 0, 1, 30, 31 are 3 to 4 µs later at N=1. I did not find the cause; the same 4 WGs are also first and last in the phase ordering.
- The head count cannot be spread over more WGs without a cross-WG exchange. Splitting the 128 state rows of a head over WGs is bit-exact per row, but the output norm needs the four wave partials of the head in a fixed order (section 6).

**Where the time goes inside one step (WG 0, head 0, stamps in `gdn_head_win`; register-resident path, 4K):**

| segment | N=1 (µs) | N=3 (µs) |
|---|---:|---:|
| state load, u load, q/k block sums | 4.75 to 5.1 | 5.9 to 7.0 |
| q/k normalisation + LDS write + sync | 0.3 | 1.1 |
| state update (the two 128-element dependent FMA chains per token) | 5.5 to 6.2 | 10.9 to 13.6 (3 tokens) |
| output block sum | 0.3 | 0.7 |
| gating + two-term quantisation + `put_q` + sync | 0.85 | 4.7 |

Clock during the run (hwmon, sampled): 2592 to 2712 MHz while busy, so the shader clock is not the explanation.

## 2. Cause: what I tested

All of these are timing experiments with code objects; the numerics were wrong in the first four, which is why only phase times are quoted.

| hypothesis | experiment | result |
|---|---|---|
| strided state accesses (512 B between lanes) limit loads and stores | a lane-contiguous state layout in `gdn_head_win` (timing only, wrong results) | N=3 phase 27.2 → 26.4 µs, N=1 about unchanged. **Not the cause.** A layout change would also touch the prefill scan, the per-op path, the persistent kernel, save/load and the debug dumps, so it was not pursued |
| state stores limit the update | stores removed (timing only) | N=1 update 6.15 → 5.5 µs. At most 0.65 µs. **Not the main cost.** The N=3 run is invalid: the garbled state changed expert routing |
| the update is a dependent-latency chain | ISA of the update loop (`decode_window_n3`) | no scratch accesses in the loop. Per 16-element chunk: LDS-read latency (the `sched_barrier` every `M36_GDN_CH` = 4 float4 forbids hoisting), then 16 dependent FMAs. Update per token is 3.6 µs at N=3 and 5.5 µs at N=1. **This is the main cost** |
| global-load latencies (ba, dt, A, z, ssm_norm, state pointer) queue behind barriers | all hoisted before the state loads (`M710_HOIST`) | N=3 phase 27.81 → 26.79 µs, N=1 register path 15.28 → 14.65 µs. The last-block quantisation (`quant_wave_n`, three blocks interleaved) changed nothing more (26.94 µs) |
| the register-resident path (`M36_GDN_MINN=1`) at N=1 | phase 21.26 → 15.28 µs (14.39 with hoisting) | but the pass does not get faster: see below |

**Register-resident path at N=1: the saving moves to other phases.** With `M36_GDN_MINN=1` the n1 scratch grows from 712 to 1272 B per lane. Same-session phase sums per pass, N=1: GDN step −91 µs, `qkvz` GEMV −164 µs, `qsa q/k/v` −54 µs; `ssm_out` +105 µs, hc phases about +25 to +30 each, MoE phases +120 in total. The pass time is unchanged. Interleaved A/B (variant with hoisting, `MINN=1`): +0.049 ms per pass at N=1, +0.051 at N=3. M7.8 measured −0.111 ms at N=1 with the same switch. Whether this is spill code or time moving across the barrier I did not separate.

**Marginal value of a microsecond of step time (artificial delay of thread 0 at the end of the step in all 32 WGs, interleaved A/B, same session, 4K):**

| added delay per phase | N=1 pass | N=3 pass |
|---|---:|---:|
| 2 µs | +0.060 ms | +0.162 ms |
| 5 µs | +0.230 ms | +0.373 ms (an earlier session gave +0.481) |

Reading: at N=1, 1 µs per phase costs about 1 to 1.5 µs of pass per phase. At N=3 it costs about 2.5 times that. The amplification at N=3 is unexplained. It means savings in the step could pay more than the 30 × saved µs at N=3, but my two real changes saved about 1 µs and showed nothing.

## 3. What changed

Nothing. The experimental edits to `src/kernels/hip/window_common.h` are in `docs/reports/task_m7.10_tried.patch` (hoisting, pipelined chains, the timing-only switches `M710_ST`, `M710_DELAY_TICKS`). The tree was reverted to HEAD.

## 4. A/B table

Not produced for a final build because there is none. The measured A/Bs are in section 5 (4K only; no 32K run). Per-pass numbers of the HEAD code object in this task: 4K, N=1 9.862 to 9.875 ms, N=3 16.665 to 16.716 ms, N=2 13.411, N=4 18.734 (each a median of 3 processes).

## 5. Tried and not kept

Interleaved A/B against `head.co` (HEAD sources compiled as a code object, `git archive HEAD`), 3 processes per variant, 4K, ms per pass, negative is faster. Raw: `bench/results/m7.10/ab1.json`, `ab_dly*.json`, `ab_p1.json`.

| variant | N=1 | N=2 | N=3 | N=4 | note |
|---|---:|---:|---:|---:|---|
| hoisted loads + `quant_wave_n` (`h2d`) | −0.050 | n/m | +0.012 | n/m | not hashed; the arithmetic is unchanged by construction. Scratch n3 844 vs 852, n4 584 vs 432 B/lane |
| the same plus `M36_GDN_MINN=1` (`h2m1`) | +0.049 | n/m | +0.051 | n/m | n1 scratch 1288 B/lane |
| pipelined chains, the sum chain of token n+1 inside the out loop of token n (`p1`) | n/a (N≥2 only) | +0.261 | +0.266 | +1.098 | bit-exact: logit hashes equal HEAD for chat_1 / code_1 / math_1 at N=2, 3, 4 (`hash_p1.txt`). Step phase N=3 27.81 → 30.85 µs, N=4 33.80 → 35.91 µs. Scratch n2/n3/n4 996/988/820 vs 968/852/432 B/lane. The ISA of the loop has no scratch accesses; why it is slower I did not find |
| `M36_GDN_NOINLINE=1` with `MINN=1` | not run | | | | scratch 1008 to 1276 B/lane at n1..ns1, worse than HEAD (712) |
| lane-contiguous state layout | timing only, see section 2 | | | | would need all state consumers changed |

"n/m" is not measured. Noise level of these A/Bs: about ±0.1 ms (see M7.8 and M7.9 reports).

## 6. Not tried (analysis only)

- **Rows split over two WGs per head** (using the 28 idle WGs): the per-row arithmetic is independent, so rows can be split bit-exactly, but the head output norm needs the four wave partials summed in order, `((0 + w0) + w1) + w2) + w3`. That needs a cross-WG exchange inside the phase (a flag and a poll, roughly 1 µs). The row chains themselves do not get shorter, so the update segment (the largest one) would not shrink. I estimate the gain only in the load segment and did not build it.
- **State prefetch into L2 or MALL by idle WGs** during the preceding GEMV: M7.8 and M3.7 found no gain for descriptor and weight touches; the state is 2 MB per layer and the LRU lifetime between GDN layers is longer than the 64 MB MALL turnover. Not built.
- **Staging the state through LDS** (4 idle waves load, 4 active waves read): the LDS budget would go from 31.5 KB to about 49 KB for a double-buffered 16-column chunk. The coalescing experiment suggests load pattern is not the limit, so I did not expect a gain.
- **Dropping the per-position snapshot writes** for rollback (N−1 of the N slot writes): needs a different rollback design, not a kernel tweak.

## 7. Correctness

- No kept change, so the HEAD logits are unchanged by construction. The KL gate was **not** run in this task.
- Variant `p1` was hashed (9 of 9 equal to HEAD at N=2, 3, 4). Variants `h2d` and `h2m1` were not hashed: their arithmetic is the HEAD arithmetic in the same order, and they were dropped on speed.
- `ctest -L full`: not run (no final build to test).
- `scripts/bench/quick.sh`: not run (nothing kept).

## 8. Open items

- The grid barrier timeout (section 0) and the two unexplained stalls remain unresolved; I did not retry.
- The GDN step is a three-part latency chain: load and block sums about 5 to 7 µs, the update about 5.5 (N=1) to 11 (N=3), quantisation 0.85 (N=1) to 4.7 µs (N=3). Only the quantisation part has an untried lever left: why interleaving three blocks (`quant_wave_n`) did not shorten it.
- The amplification at N=3 (about 2.5× per µs of delay) is unexplained and may point at an overlap between the step phase and something outside the kernel (expert cache, host) or at the neighbour phases; I did not separate it.
- The reg-path N=1 saving (phase −6 µs) being eaten by other phases is worth a separate look at what the allocator does to the n1 instantiation (scratch 712 → 1272 B/lane).

## 9. Files

Changed: none (kernel sources at HEAD).

New:
- `scripts/bench/m710_wg.sh`, `m710_wgv.sh`: per-WG phase profile at N=1 and N=3, optionally with a code object (set `KIND` for another phase kind).
- `scripts/bench/m710_clk.sh`: samples the GPU clock and power during a run.
- `docs/reports/task_m7.10_tried.patch`: the experimental kernel edits, against `167ab9f`.
- `docs/reports/task_m7.10_report.md`.
- Results in `bench/results/m7.10/` (gitignored): logs, hashes, `co/` (about 10 code objects, a few MB each; can be deleted), `head_src/` (a `git archive` copy; can be deleted), `timeout_p1s/`.
- Build dir `build_m710` (HEAD sources, can be deleted).

Debug switches added: all inside the patch only (`M710_HOIST`, `M710_PIPE`, `M710_ST`, `M710_DELAY_TICKS`), none in the tree.
