# Task M0.2 report: dispatch and bandwidth spike

Date: 2026-12-11. Status: **tasks 1 to 7 all measured** (task 7, the stretch, included).

The report has: a summary, method and environment, the exact commands, the data (key tables here, every record in the appendices), the interpretation, and a list of deviations and gaps. **The interpretation (section 5) is kept apart from the data.** Where a number is derived rather than measured, it says so.


## 1. Summary of the key numbers

All figures are medians of n=20 measured runs (3 warmup runs discarded) unless the table says otherwise. Timers are named per row.

| item | result | timer |
| --- | --- | --- |
| 1a empty kernel, sustained back to back (hipModuleLaunchKernel) | 2.606 µs/launch | hipEvent over 10,000 launches |
| 1b one launch plus hipStreamSynchronize round trip | 17.55 µs | chrono |
| 1c dependent chain of 400 tiny kernels | 1,175 µs/chain (2.938 µs/kernel) | hipEvent |
| 1d the same chain as a hipGraph replay | 1,041 µs/replay (sustained 1,038) | hipEvent |
| 2 persistent kernel, 400 phases + dependent work, 60 / 120 / 240 WGs | 420.3 / 530.8 / 682.2 µs/step (launch included) | hipEvent |
| 2 device-wide barrier cost (atomic counter + generation), 60 / 120 / 240 WGs | 0.7436 / 0.9830 / 1.458 µs/barrier | device wall_clock64, 20,000 barriers |
| 2c hipModuleLaunchCooperativeKernel + grid.sync(), 60 / 120 / 240 WGs | supported; 0.7143 / 0.8806 / 1.372 µs/barrier | device wall_clock64 |
| 3 GPU↔CPU flag ping-pong round trip (hipHostMalloc default and Coherent, hipHostRegister) | 1.720 µs median, p10 1.680, p90 2.080; **hipHostMallocNonCoherent: the CPU never saw the GPU write** | device wall_clock64, n=40,000 |
| 3 GPU system-scope load from host memory | 0.8301 µs | device wall_clock64 |
| 4 VRAM streaming read / write / copy kernel, 8 GiB (best config) | 616.3 GB/s (98.8% of 624) / 581.2 GB/s (93.1%) / copy 4 GiB 486.2 GB/s read+write traffic (77.9%) | hipEvent |
| 4 re-read caches: 1.7 MB / 32 MiB / 64 MiB / 128 MiB+ | 2,662 / 1,806 / 1,874 / 596.6 GB/s | hipEvent |
| 5 kernel reading 1.7 MB (1,782,576 B) straight from pinned host memory | 63.12 µs in-kernel, 71.52 µs launch+kernel (hipEvent); H2D copy of 1,782,579 B: 72.52 µs single, 68.68 µs sustained | wall_clock64 / hipEvent |
| 5 host-memory read bandwidth by kernel; H2D copy bandwidth, 256 MiB | 28.75 GB/s; 28.44 GB/s | hipEvent |
| 6 copies running next to a 4 GiB read kernel (SDMA, default) | kernel 1.085x slower (+8.5%), copies 1.025x (68.85 → 70.54 µs/copy) | hipEvent / chrono |
| 6 same with HSA_ENABLE_SDMA=0 (copies as blit kernels) | kernel 1.017x, **copies 3.053x slower** (86.61 → 266.0 µs/copy) | hipEvent / chrono |
| 6b zero-copy kernel read and H2D copies at the same time | total 28.69 GB/s (alone: kernel 28.70, copies 25.88); copies drop to 1.952 GB/s | hipEvent / chrono |
| 7 HSA/AQL: empty dispatch, sustained (barrier bit / no barrier bit) | 2.441 / 2.226 µs/packet | chrono |
| 7 HSA/AQL: chain of 400 dependent tiny kernels (barrier bit) | 1,258 µs/chain (3.146 µs/kernel) | chrono |

## 2. Environment and method

**Machine state.**

- Reference system, CachyOS, kernel 7.3.7-2-cachyos. GPU RX 7800 XT (gfx1101); the HIP runtime reports 30 multiprocessors (WGPs), which are the 60 CUs.
- HIP runtime/driver version code 71399004 (HIP 7.13.99004), library `~/.local/opt/rocm-sdk-7.13/lib/libamdhip64.so.7`. hipcc: HIP 7.13.99004-3309c6114a, AMD clang 23.0.0git.
- Power cap 212 W (default 212, min 190, max 244), `power_dpm_force_performance_level` = auto, PCIe link 16.0 GT/s x16. Clocks are in the table below. The GPU was **not** pinned to a clock; it ran at the stock "auto" profile.
- Strata was stopped (the run script refuses to start if a `strata` or `llama-server` process exists or VRAM use is above 1 GiB). `maavo-refcpu` was inactive. **`maavo-dl` (model download) was active during every measurement**, as announced; it uses network and disk, and about 1 min of CPU in 36 min.
- **CPU load was not quiet.** The 1-minute load average was 11.5 when the final run started and 12.9 when it ended (`environment_before_main.txt`, `environment_after_main.txt`). I could not identify the process. It was not `maavo-refcpu`, the download, or a job of mine. The unit `maavo-m21-rest`, which is running a `maavo-ref` job, started at 20:35 CET, after my runs ended at 20:22 CET, so it is not the cause. The effect is on host-side numbers: the `chrono` rows of tasks 1c and 1d show long upper tails (for example p90 of 1c host issue+drain is 1.9 ms against a GPU-timed p90 of 1.2 ms). GPU-timed rows (hipEvent, wall_clock64) were stable. Where host issue cost matters I quote the **minimum**. A re-run on a quiet machine takes about 4 minutes (section 3).

Environment snapshots from sysfs (card1), taken at the start and after each section of the final run:

| when | sclk | mclk | power avg (W) | temp (°C) |
| --- | --- | --- | --- | --- |
| start | S: 43Mhz * | 0: 96Mhz * | 9 | 28 |
| after section 1 | 1: 2741Mhz * | 0: 96Mhz * | 46 | 31 |
| after section 2 | 1: 2701Mhz * | 0: 96Mhz * | 86 | 35 |
| after section 3 | 1: 2557Mhz * | 0: 96Mhz * | 41 | 32 |
| after section 4 | 1: 2727Mhz * | 3: 1218Mhz * | 197 | 60 |
| after section 5 | 1: 2410Mhz * | 2: 772Mhz * | 59 | 52 |
| after section 6 | 1: 2741Mhz * | 3: 1218Mhz * | 104 | 57 |
| after section 7 | 1: 2692Mhz * | 0: 96Mhz * | 55 | 55 |

The sclk value is the starred line of `pp_dpm_sclk` at that moment. It ran at about 2.4 to 2.7 GHz while busy, above the 2124 MHz the plan lists as the maximum engine clock. I report what sysfs says and do not explain it. mclk was at its idle step (96 MHz) in the sections that do not touch VRAM.

**Method.**

- Device code is compiled offline with `hipcc --offload-arch=gfx1101 --genco -O3` and loaded with `hipModuleLoadData` (spec section 1). Launches use `hipModuleLaunchKernel` (`hipModuleLaunchCooperativeKernel` for 2c). Host code is built with g++ -O2 -march=znver4 and linked against `libamdhip64.so.7` and `libhsa-runtime64.so.1` from the SDK. Task 7 uses a second, unbundled code object (`--no-gpu-bundle-output`) loaded through HSA.
- Every metric uses 3 warmup runs and 20 measured runs. Percentiles use linear interpolation between order statistics (numpy default). Rows with n greater than 20 pool individual iterations from the 20 runs (n=40,000 for the ping-pong round trips, n=100 to 200 for single reads and copies). The timer of each row is given in its last column: `hipEvent`, `chrono` (steady_clock), or `device wall_clock64` (the on-GPU 100 MHz counter, 10 ns resolution).
- Every kernel result that can be checked is checked: chain results (init+400), persistent-kernel dependent computation against a host replica, summed reads against the expected word sum, and copies by summing the destination. A failed check aborts the run. None failed in the final run.
- Hang protection: the persistent kernels have a spin limit and a host abort flag, and the host has a 20 s watchdog. **No deadlock occurred in any configuration**, including 240 workgroups (occupancy 8 WGs of 256 threads per WGP, so 240 is exactly the resident capacity).

## 3. Exact commands

```sh
# Run from the repository root.
bench/spikes/m0.2/build.sh                                    # hipcc --genco for kernels.hip and hsa_kernels.hip, then g++
bench/spikes/m0.2/run.sh --sections 1,2,3,4,5,6,7 --label main  # ~4 min; writes bench/results/m0.2/
```

`run.sh` checks the preconditions, records `environment_before_main.txt` and `environment_after_main.txt`, runs the binary, then re-runs sections 5 and 6 with `HSA_ENABLE_SDMA=0` (label `sdma0`), and finally calls `report_md.py`. The command lines it ran are stored in the JSON `meta.command`; the first is:

```sh
bench/spikes/m0.2/build/m02_spike --sections 1,2,3,4,5,6,7 --co bench/spikes/m0.2/build/kernels.co --hsa-co bench/spikes/m0.2/build/hsa_kernels.co --out bench/results/m0.2 --label main
HSA_ENABLE_SDMA=0 HSA_ENABLE_SDMA=0 bench/spikes/m0.2/build/m02_spike --sections 5,6 --co bench/spikes/m0.2/build/kernels.co --out bench/results/m0.2 --label sdma0
```

Outputs (all in `bench/results/m0.2/`; the directory is git-ignored by repo policy): `results_main.json`, `results_sdma0.json`, `results.md` (every record as a table, generated), `run_main.log`, `run_sdma0.log`, `environment_*.txt`. Sources are in `bench/spikes/m0.2/`: `kernels.hip`, `hsa_kernels.hip`, `common.h`, `main.cpp`, `sec_launch.cpp`, `sec_persist.cpp`, `sec_signal.cpp`, `sec_bw.cpp` (tasks 4, 5, 6), `sec_hsa.cpp`, `build.sh`, `run.sh`, `report_md.py`.


## 4. Data

Key rows by task. The appendix at the end of this file lists every record with its note.


### 4.1 Launch overhead (task 1)

| metric | n | median | p10 | p90 | min | unit | timer |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1a empty kernel sustained, GPU stream span (10,000 launches) | 20 | 2.606 | 2.601 | 2.806 | 2.598 | us/launch | hipEvent (record before first, after last launch) |
| 1a empty kernel sustained, host issue+drain | 20 | 2.615 | 2.605 | 2.926 | 2.601 | us/launch | chrono (steady_clock, issue start to sync return) |
| 1a empty kernel sustained, host issue only (loop returns before the GPU is done) | 20 | 1.931 | 0.7540 | 2.684 | 0.4644 | us/launch | chrono (steady_clock, issue loop only; GPU may still be running) |
| 1b launch + hipStreamSynchronize (per-run median of 2,000) | 20 | 17.55 | 17.23 | 18.66 | 17.15 | us | chrono (steady_clock) |
| 1b same, per-run p99 | 20 | 23.55 | 20.10 | 34.11 | 19.58 | us | chrono (steady_clock) |
| 1c 400 tiny kernels, GPU stream span | 20 | 1,175 | 1,175 | 1,237 | 1,174 | us/chain | hipEvent |
| 1c 400 tiny kernels, per kernel | 20 | 2.938 | 2.937 | 3.093 | 2.935 | us/kernel | hipEvent (span/400) |
| 1c 400 tiny kernels, host issue+drain | 20 | 1,542 | 1,196 | 1,924 | 1,195 | us/chain | chrono (steady_clock, issue start to sync return) |
| 1c 400 tiny kernels, host issue only | 20 | 374.4 | 288.1 | 779.5 | 266.3 | us/chain | chrono (steady_clock, issue loop only) |
| 1d graph replay, GPU stream span | 20 | 1,041 | 1,037 | 1,047 | 1,036 | us/replay | hipEvent |
| 1d graph replay, hipGraphLaunch + sync | 20 | 1,056 | 1,052 | 1,062 | 1,051 | us/replay | chrono (steady_clock, hipGraphLaunch to sync return) |
| 1d graph replay, hipGraphLaunch call only | 20 | 8.355 | 4.987 | 12.64 | 4.689 | us/replay | chrono (steady_clock) |
| 1d graph replay sustained, 50 queued (hipEvent) | 20 | 1,038 | 1,031 | 1,042 | 1,026 | us/replay | hipEvent |

The chain kernel is `out = in + 1.0f` on 2048 floats (8 workgroups of 256), ping-pong between two buffers, verified to equal init+400. The graph has 400 kernel nodes and was captured from the same stream code. Host issue min: 1a 0.4644 µs/launch; 1c 266.3 µs per chain.


### 4.2 Persistent kernel stub (task 2)

Barrier mode 0 is the specified one (atomic arrival counter + generation flag in global memory, spin with `__builtin_amdgcn_s_sleep`). Mode 1 is a variant I added (each WG writes its own flag, WG 0 polls all flags and bumps the generation). 256 threads per WG, all WGs resident. Each phase of the "work" variant reads a neighbouring WG's previous result, so a lost barrier or missing visibility would show up in the final check. Rows below are mode 0, no sleep; the appendix has all 12 combinations of mode and sleep (none, s_sleep(1)).

| metric | n | median | p10 | p90 | min | unit | timer |
| --- | --- | --- | --- | --- | --- | --- | --- |
| W=60: 400 phases + dependent work, launch to end | 20 | 420.3 | 419.5 | 422.2 | 388.4 | us/launch | hipEvent |
| W=60: 400 phases + dependent work, loop only | 20 | 360.9 | 360.2 | 363.0 | 359.9 | us/launch | device wall_clock64 (WG0 thread0, loop start to end) |
| W=60: 400 phases, barrier only, launch to end | 20 | 357.6 | 355.9 | 359.1 | 355.7 | us/launch | hipEvent |
| W=60: per barrier (20,000 barriers, in-kernel) | 20 | 0.7436 | 0.7434 | 0.7437 | 0.7432 | us/barrier | device wall_clock64 / phases |
| W=60: per barrier, flag-array variant (mode 1) | 20 | 0.6927 | 0.6891 | 0.7101 | 0.6891 | us/barrier | device wall_clock64 / phases |
| W=60: per barrier, atomic, with s_sleep(1) in the spin | 20 | 0.7547 | 0.7518 | 0.7564 | 0.7507 | us/barrier | device wall_clock64 / phases |
| W=60: cooperative grid.sync(), 400 phases + work, launch to end | 20 | 341.8 | 339.8 | 343.7 | 326.4 | us/launch | hipEvent |
| W=60: cooperative grid.sync(), per barrier (20,000) | 20 | 0.7143 | 0.7122 | 0.7169 | 0.7075 | us/barrier | device wall_clock64 / phases |
| W=120: 400 phases + dependent work, launch to end | 20 | 530.8 | 529.3 | 531.9 | 529.0 | us/launch | hipEvent |
| W=120: 400 phases + dependent work, loop only | 20 | 470.9 | 469.8 | 472.0 | 469.7 | us/launch | device wall_clock64 (WG0 thread0, loop start to end) |
| W=120: 400 phases, barrier only, launch to end | 20 | 452.6 | 450.5 | 453.8 | 449.8 | us/launch | hipEvent |
| W=120: per barrier (20,000 barriers, in-kernel) | 20 | 0.9830 | 0.9823 | 0.9836 | 0.9802 | us/barrier | device wall_clock64 / phases |
| W=120: per barrier, flag-array variant (mode 1) | 20 | 0.9774 | 0.9709 | 0.9871 | 0.9691 | us/barrier | device wall_clock64 / phases |
| W=120: per barrier, atomic, with s_sleep(1) in the spin | 20 | 0.9831 | 0.9824 | 0.9848 | 0.9821 | us/barrier | device wall_clock64 / phases |
| W=120: cooperative grid.sync(), 400 phases + work, launch to end | 20 | 406.2 | 403.7 | 408.3 | 403.0 | us/launch | hipEvent |
| W=120: cooperative grid.sync(), per barrier (20,000) | 20 | 0.8806 | 0.8767 | 0.8842 | 0.8732 | us/barrier | device wall_clock64 / phases |
| W=240: 400 phases + dependent work, launch to end | 20 | 682.2 | 676.9 | 688.5 | 676.8 | us/launch | hipEvent |
| W=240: 400 phases + dependent work, loop only | 20 | 665.5 | 664.9 | 670.4 | 664.6 | us/launch | device wall_clock64 (WG0 thread0, loop start to end) |
| W=240: 400 phases, barrier only, launch to end | 20 | 602.4 | 601.5 | 603.3 | 601.4 | us/launch | hipEvent |
| W=240: per barrier (20,000 barriers, in-kernel) | 20 | 1.458 | 1.457 | 1.465 | 1.457 | us/barrier | device wall_clock64 / phases |
| W=240: per barrier, flag-array variant (mode 1) | 20 | 1.459 | 1.454 | 1.474 | 1.449 | us/barrier | device wall_clock64 / phases |
| W=240: per barrier, atomic, with s_sleep(1) in the spin | 20 | 1.460 | 1.458 | 1.461 | 1.455 | us/barrier | device wall_clock64 / phases |
| W=240: cooperative grid.sync(), 400 phases + work, launch to end | 20 | 594.6 | 589.4 | 621.7 | 587.4 | us/launch | hipEvent |
| W=240: cooperative grid.sync(), per barrier (20,000) | 20 | 1.372 | 1.365 | 1.383 | 1.359 | us/barrier | device wall_clock64 / phases |

### 4.3 CPU↔GPU signalling (task 3)

One GPU thread writes a sequence number to a flag in host memory with a system-scope release store and spins (system-scope acquire loads) on a reply flag; a host thread pinned to core 3 spins on the first flag and replies. 2,000 round trips per run.

| metric | n | median | p10 | p90 | min | unit | timer |
| --- | --- | --- | --- | --- | --- | --- | --- |
| hipHostMalloc(default flags=0): round trip, all iterations pooled | 40000 | 1.720 | 1.680 | 2.080 | 1.640 | us | device wall_clock64 (GPU store to GPU sees reply) |
| hipHostMalloc(default flags=0): round trip, per-run median | 20 | 1.720 | 1.680 | 1.720 | 1.680 | us | device wall_clock64 |
| hipHostMalloc(default flags=0): host turnaround (sees flag → reply store) | 40000 | 0.0300 | 0.0200 | 0.0500 | 0.0200 | us | chrono (steady_clock; includes ~2 clock reads of overhead) |
| hipHostMalloc(default flags=0): one-way estimate (RTT − turnaround)/2, **assumes symmetry** | 40000 | 0.8450 | 0.8245 | 1.025 | -4.044 | us | derived; ASSUMES symmetric directions (not independently measured) |
| hipHostMalloc(default flags=0): GPU system-scope load of the host flag | 20 | 0.8301 | 0.8199 | 0.8467 | 0.8185 | us/load | device wall_clock64 |
| hipHostMalloc(default flags=0): GPU system-scope release store | 20 | 0.0398 | 0.0386 | 0.0552 | 0.0381 | us/store | device wall_clock64 |
| hipHostMalloc(hipHostMallocCoherent): round trip, all iterations pooled | 40000 | 1.720 | 1.680 | 2.080 | 1.640 | us | device wall_clock64 (GPU store to GPU sees reply) |
| hipHostMalloc(hipHostMallocCoherent): round trip, per-run median | 20 | 1.720 | 1.680 | 1.720 | 1.680 | us | device wall_clock64 |
| hipHostMalloc(hipHostMallocCoherent): host turnaround (sees flag → reply store) | 40000 | 0.0300 | 0.0200 | 0.0500 | 0.0200 | us | chrono (steady_clock; includes ~2 clock reads of overhead) |
| hipHostMalloc(hipHostMallocCoherent): one-way estimate (RTT − turnaround)/2, **assumes symmetry** | 40000 | 0.8450 | 0.8250 | 1.025 | -0.4875 | us | derived; ASSUMES symmetric directions (not independently measured) |
| hipHostMalloc(hipHostMallocCoherent): GPU system-scope load of the host flag | 20 | 0.8284 | 0.8192 | 0.8372 | 0.8149 | us/load | device wall_clock64 |
| hipHostMalloc(hipHostMallocCoherent): GPU system-scope release store | 20 | 0.0390 | 0.0378 | 0.0414 | 0.0374 | us/store | device wall_clock64 |
| malloc+hipHostRegister(Mapped): round trip, all iterations pooled | 40000 | 1.720 | 1.680 | 2.120 | 1.640 | us | device wall_clock64 (GPU store to GPU sees reply) |
| malloc+hipHostRegister(Mapped): round trip, per-run median | 20 | 1.720 | 1.680 | 1.720 | 1.680 | us | device wall_clock64 |
| malloc+hipHostRegister(Mapped): host turnaround (sees flag → reply store) | 40000 | 0.0300 | 0.0200 | 0.0410 | 0.0200 | us | chrono (steady_clock; includes ~2 clock reads of overhead) |
| malloc+hipHostRegister(Mapped): one-way estimate (RTT − turnaround)/2, **assumes symmetry** | 40000 | 0.8450 | 0.8200 | 1.045 | 0.5170 | us | derived; ASSUMES symmetric directions (not independently measured) |
| malloc+hipHostRegister(Mapped): GPU system-scope load of the host flag | 20 | 0.8347 | 0.8258 | 0.8402 | 0.8196 | us/load | device wall_clock64 |
| malloc+hipHostRegister(Mapped): GPU system-scope release store | 20 | 0.0396 | 0.0388 | 0.0463 | 0.0383 | us/store | device wall_clock64 |
| hipHostMalloc(hipHostMallocNonCoherent) | - | - | - | - | - | - | **unavailable: host never saw GPU write within 2 s (flag not visible to the CPU)** |

The GPU→host *visibility latency* alone cannot be measured without a common clock; the CPU and GPU counters are not correlated here. The one-way row is therefore an assumption-based estimate, not a measurement. What is measured directly is the round trip (1.7 µs) and the GPU's cost of one system-scope load (0.83 µs, which is also the poll period on the GPU side) and of one system-scope store (0.04 µs, posted).


### 4.4 VRAM bandwidth roofline (task 4)

Rated 624 GB/s = 19.5 Gbps x 256 bit. GB/s here is 1e9 B/s. The sweep covered blocks {120..15,360}, threads {256,512,1024}, 1/2/4/8 vectors in flight per thread, with and without nontemporal accesses (192 configurations, 5 runs each). The winner was then re-measured with 3 warmup + 20 runs. The best configuration is in each row's note in the appendix.

| metric | n | median | p10 | p90 | min | unit | timer |
| --- | --- | --- | --- | --- | --- | --- | --- |
| read 1 GiB | 20 | 612.5 | 612.3 | 612.7 | 612.3 | GB/s (1e9 B/s) | hipEvent |
| read 1 GiB (% of 624) | 20 | 98.15 | 98.13 | 98.18 | 98.12 | % | hipEvent |
| write 1 GiB | 20 | 570.5 | 567.9 | 572.4 | 563.9 | GB/s (1e9 B/s) | hipEvent |
| write 1 GiB (% of 624) | 20 | 91.42 | 91.01 | 91.74 | 90.37 | % | hipEvent |
| read 4 GiB | 20 | 616.0 | 615.9 | 616.4 | 615.5 | GB/s (1e9 B/s) | hipEvent |
| read 4 GiB (% of 624) | 20 | 98.72 | 98.70 | 98.77 | 98.64 | % | hipEvent |
| write 4 GiB | 20 | 579.5 | 575.1 | 581.3 | 571.1 | GB/s (1e9 B/s) | hipEvent |
| write 4 GiB (% of 624) | 20 | 92.87 | 92.17 | 93.16 | 91.52 | % | hipEvent |
| read 8 GiB | 20 | 616.3 | 616.2 | 618.1 | 616.1 | GB/s (1e9 B/s) | hipEvent |
| read 8 GiB (% of 624) | 20 | 98.77 | 98.75 | 99.05 | 98.74 | % | hipEvent |
| write 8 GiB | 20 | 581.2 | 576.5 | 582.4 | 575.7 | GB/s (1e9 B/s) | hipEvent |
| write 8 GiB (% of 624) | 20 | 93.15 | 92.40 | 93.34 | 92.27 | % | hipEvent |
| copy kernel 1 GiB → 1 GiB, read+write traffic | 20 | 481.7 | 480.5 | 483.2 | 480.2 | GB/s (1e9 B/s) | hipEvent |
| copy kernel 1 GiB (% of 624, traffic) | 20 | 77.20 | 77.00 | 77.44 | 76.95 | % | hipEvent |
| hipMemcpyAsync D2D 1 GiB, read+write traffic | 20 | 472.7 | 471.6 | 473.7 | 470.9 | GB/s (1e9 B/s) | hipEvent |
| copy kernel 4 GiB → 4 GiB, read+write traffic | 20 | 486.2 | 483.1 | 492.3 | 483.0 | GB/s (1e9 B/s) | hipEvent |
| copy kernel 4 GiB (% of 624, traffic) | 20 | 77.92 | 77.43 | 78.89 | 77.40 | % | hipEvent |
| hipMemcpyAsync D2D 4 GiB, read+write traffic | 20 | 485.6 | 483.5 | 489.2 | 482.7 | GB/s (1e9 B/s) | hipEvent |
| copy kernel 8 GiB | - | - | - | - | - | - | **unavailable: 2 x 8 GiB does not fit in VRAM (total 17163091968 B): hipMalloc: out of memory** |
| hipMemcpy D2D 8 GiB | - | - | - | - | - | - | **unavailable: 2 x 8 GiB does not fit in VRAM (total 17163091968 B): hipMalloc: out of memory** |

Cache effects (repeated reads of one buffer; the 1.7 MB and 4 MiB rows repeat the pass inside one kernel with rotated offsets, larger sizes use back-to-back launches, which include launch overhead):

| metric | n | median | p10 | p90 | min | unit | timer |
| --- | --- | --- | --- | --- | --- | --- | --- |
| re-read buffer 1.7 MB | 20 | 2,662 | 2,654 | 2,684 | 2,650 | GB/s (1e9 B/s) | hipEvent |
| re-read buffer 4 MiB | 20 | 3,175 | 3,166 | 3,189 | 3,161 | GB/s (1e9 B/s) | hipEvent |
| re-read buffer 8 MiB | 20 | 1,076 | 1,051 | 1,079 | 1,043 | GB/s (1e9 B/s) | hipEvent |
| re-read buffer 16 MiB | 20 | 1,479 | 1,463 | 1,481 | 1,444 | GB/s (1e9 B/s) | hipEvent |
| re-read buffer 32 MiB | 20 | 1,806 | 1,804 | 1,806 | 1,792 | GB/s (1e9 B/s) | hipEvent |
| re-read buffer 48 MiB | 20 | 1,939 | 1,936 | 1,940 | 1,700 | GB/s (1e9 B/s) | hipEvent |
| re-read buffer 64 MiB | 20 | 1,874 | 1,844 | 1,986 | 1,774 | GB/s (1e9 B/s) | hipEvent |
| re-read buffer 96 MiB | 20 | 592.8 | 592.5 | 593.4 | 591.0 | GB/s (1e9 B/s) | hipEvent |
| re-read buffer 128 MiB | 20 | 596.6 | 596.3 | 596.8 | 595.7 | GB/s (1e9 B/s) | hipEvent |
| re-read buffer 256 MiB | 20 | 603.3 | 602.7 | 603.9 | 602.1 | GB/s (1e9 B/s) | hipEvent |
| re-read buffer 512 MiB | 20 | 606.9 | 605.9 | 607.3 | 605.7 | GB/s (1e9 B/s) | hipEvent |

### 4.5 Zero-copy host reads (task 5)

| metric | n | median | p10 | p90 | min | unit | timer |
| --- | --- | --- | --- | --- | --- | --- | --- |
| baseline: empty kernel, one launch | 200 | 7.680 | 7.440 | 7.800 | 7.360 | us | hipEvent |
| 1.7 MB (1,782,576 B) from VRAM: launch+kernel | 100 | 10.72 | 10.64 | 10.88 | 10.60 | us | hipEvent (launch+kernel) |
| 1.7 MB from VRAM: in-kernel | 100 | 2.340 | 2.320 | 2.360 | 2.280 | us | device wall_clock64 (min start to max end over WGs) |
| 1.7 MB from hipHostMalloc(default): launch+kernel | 100 | 71.52 | 71.40 | 71.68 | 71.32 | us | hipEvent (launch+kernel) |
| 1.7 MB from hipHostMalloc(default): in-kernel | 100 | 63.12 | 63.08 | 63.21 | 62.96 | us | device wall_clock64 (min start to max end over WGs) |
| 1.7 MB from hipHostMalloc(default): launch to sync | 100 | 85.00 | 84.03 | 88.04 | 83.40 | us | chrono |
| 1.7 MB from hipHostMalloc(default): 200 passes in one kernel | 20 | 25.53 | 25.22 | 25.57 | 25.13 | GB/s (1e9 B/s) | hipEvent |
| 256 MiB from hipHostMalloc(default): bandwidth | 20 | 28.78 | 28.49 | 28.79 | 28.31 | GB/s (1e9 B/s) | hipEvent |
| 256 MiB from hipHostMalloc(default): tuned generic read kernel | 20 | 28.75 | 28.47 | 28.75 | 28.31 | GB/s (1e9 B/s) | hipEvent |
| 1.7 MB from hipHostMalloc(NonCoherent): launch+kernel | 100 | 72.02 | 71.88 | 72.24 | 71.76 | us | hipEvent (launch+kernel) |
| 1.7 MB from hipHostMalloc(NonCoherent): in-kernel | 100 | 63.09 | 63.00 | 63.17 | 62.92 | us | device wall_clock64 (min start to max end over WGs) |
| 1.7 MB from hipHostMalloc(NonCoherent): launch to sync | 100 | 86.13 | 85.21 | 94.42 | 84.61 | us | chrono |
| 1.7 MB from hipHostMalloc(NonCoherent): 200 passes in one kernel | 20 | 1,577 | 1,572 | 1,601 | 1,571 | GB/s (1e9 B/s) | hipEvent |
| 256 MiB from hipHostMalloc(NonCoherent): bandwidth | 20 | 28.78 | 28.48 | 28.79 | 28.35 | GB/s (1e9 B/s) | hipEvent |
| 256 MiB from hipHostMalloc(NonCoherent): tuned generic read kernel | 20 | 28.75 | 28.74 | 28.75 | 28.48 | GB/s (1e9 B/s) | hipEvent |
| 1.7 MB from malloc+hipHostRegister(Mapped): launch+kernel | 100 | 72.00 | 71.92 | 72.28 | 71.80 | us | hipEvent (launch+kernel) |
| 1.7 MB from malloc+hipHostRegister(Mapped): in-kernel | 100 | 63.08 | 63.02 | 63.17 | 62.92 | us | device wall_clock64 (min start to max end over WGs) |
| 1.7 MB from malloc+hipHostRegister(Mapped): launch to sync | 100 | 85.59 | 85.03 | 93.88 | 84.65 | us | chrono |
| 1.7 MB from malloc+hipHostRegister(Mapped): 200 passes in one kernel | 20 | 25.48 | 25.28 | 25.53 | 25.19 | GB/s (1e9 B/s) | hipEvent |
| 256 MiB from malloc+hipHostRegister(Mapped): bandwidth | 20 | 28.78 | 28.48 | 28.79 | 28.36 | GB/s (1e9 B/s) | hipEvent |
| 256 MiB from malloc+hipHostRegister(Mapped): tuned generic read kernel | 20 | 28.75 | 28.46 | 28.75 | 28.31 | GB/s (1e9 B/s) | hipEvent |
| hipMemcpyAsync H2D 1,782,579 B, single (hipEvent) | 200 | 72.52 | 71.92 | 73.20 | 71.32 | us | hipEvent (around the copy) |
| hipMemcpyAsync H2D 1,782,579 B, single (chrono, call to sync) | 200 | 88.05 | 86.27 | 89.74 | 85.37 | us | chrono (call to sync return) |
| hipMemcpyAsync H2D 1,782,579 B, sustained back to back | 20 | 68.68 | 68.62 | 69.33 | 68.58 | us/copy | hipEvent |
| hipMemcpyAsync H2D 256 MiB | 20 | 28.44 | 28.42 | 28.53 | 28.29 | GB/s (1e9 B/s) | hipEvent |
| H2D copy + kernel reading the 1.7 MB from VRAM, one stream | 100 | 80.34 | 79.80 | 80.96 | 79.44 | us | hipEvent (before copy to after kernel) |
| kernel reading the 1.7 MB directly from pinned memory | 100 | 72.44 | 72.32 | 72.64 | 72.24 | us | hipEvent (launch+kernel) |
| dependent-load latency, VRAM (random, 64 KiB apart, 256 MiB) | 20 | 184.5 | 178.6 | 188.5 | 177.9 | ns/hop | device wall_clock64 / hops |
| dependent-load latency, hipHostMalloc(default) (random, 64 KiB apart, 256 MiB) | 20 | 862.8 | 858.8 | 866.9 | 854.2 | ns/hop | device wall_clock64 / hops |
| dependent-load latency, hipHostMalloc(NonCoherent) (random, 64 KiB apart, 256 MiB) | 20 | 862.8 | 857.5 | 865.9 | 854.9 | ns/hop | device wall_clock64 / hops |
| dependent-load latency, malloc+hipHostRegister(Mapped) (random, 64 KiB apart, 256 MiB) | 20 | 861.3 | 858.2 | 874.2 | 855.7 | ns/hop | device wall_clock64 / hops |

Doctor measured 73.1 µs for the same 1,782,579 B H2D copy; this run gives 72.52 µs (hipEvent), consistent.


### 4.6 Copy/compute overlap (task 6)

Kernel: 4 GiB streaming read as back-to-back single-pass launches totalling about 150 ms (stream A). Copies: 1,782,579 B H2D from pinned memory in batches of 20 (stream B). Copy figures during the kernel use only batches that finished while the kernel was still running.

| metric | n | median | p10 | p90 | min | unit | timer |
| --- | --- | --- | --- | --- | --- | --- | --- |
| default (SDMA): read kernel alone | 20 | 152.5 | 152.4 | 152.8 | 152.4 | ms | hipEvent |
| default (SDMA): read kernel with copies on stream B | 20 | 165.4 | 165.3 | 165.4 | 165.2 | ms | hipEvent |
| default (SDMA): kernel slowdown | 20 | 1.085 | 1.083 | 1.085 | 1.082 | ratio | hipEvent |
| default (SDMA): copy alone | 20 | 68.85 | 68.76 | 68.99 | 68.72 | us/copy | chrono (issue+sync per batch)/20 |
| default (SDMA): copy during the kernel | 20 | 70.54 | 70.50 | 70.59 | 70.50 | us/copy | chrono (issue+sync per batch)/20 |
| default (SDMA): copy slowdown | 20 | 1.025 | 1.022 | 1.026 | 0.9257 | ratio | chrono |
| default (SDMA): copy rate alone | 20 | 25.89 | 25.84 | 25.93 | 23.40 | GB/s (1e9 B/s) | chrono |
| default (SDMA): copy rate during the kernel | 20 | 25.27 | 25.25 | 25.28 | 25.22 | GB/s (1e9 B/s) | chrono |
| default (SDMA): copies completed inside the kernel window | 20 | 2,320 | 2,320 | 2,320 | 2,280 | copies | count |
| HSA_ENABLE_SDMA=0: read kernel alone | 20 | 152.9 | 151.4 | 154.1 | 150.4 | ms | hipEvent |
| HSA_ENABLE_SDMA=0: read kernel with copies on stream B | 20 | 155.4 | 155.3 | 155.8 | 155.2 | ms | hipEvent |
| HSA_ENABLE_SDMA=0: kernel slowdown | 20 | 1.017 | 1.010 | 1.026 | 1.006 | ratio | hipEvent |
| HSA_ENABLE_SDMA=0: copy alone | 20 | 86.61 | 85.16 | 87.65 | 84.46 | us/copy | chrono (issue+sync per batch)/20 |
| HSA_ENABLE_SDMA=0: copy during the kernel | 20 | 266.0 | 255.5 | 271.3 | 244.7 | us/copy | chrono (issue+sync per batch)/20 |
| HSA_ENABLE_SDMA=0: copy slowdown | 20 | 3.053 | 2.929 | 3.174 | 2.823 | ratio | chrono |
| HSA_ENABLE_SDMA=0: copy rate alone | 20 | 20.58 | 20.34 | 20.93 | 20.29 | GB/s (1e9 B/s) | chrono |
| HSA_ENABLE_SDMA=0: copy rate during the kernel | 20 | 6.702 | 6.571 | 6.976 | 6.445 | GB/s (1e9 B/s) | chrono |
| HSA_ENABLE_SDMA=0: copies completed inside the kernel window | 20 | 580.0 | 560.0 | 600.0 | 560.0 | copies | count |

6b: does a zero-copy kernel read share the PCIe link with H2D copies? Stream A: ten back-to-back kernel reads of 256 MiB pinned host memory. Stream B: the same 1.7 MB copies as above.

| metric | n | median | p10 | p90 | min | unit | timer |
| --- | --- | --- | --- | --- | --- | --- | --- |
| default (SDMA): zero-copy kernel read, alone | 20 | 28.70 | 28.66 | 28.74 | 28.65 | GB/s (1e9 B/s) | hipEvent |
| default (SDMA): zero-copy kernel read, while copies run | 20 | 26.73 | 26.68 | 26.77 | 24.18 | GB/s (1e9 B/s) | hipEvent |
| default (SDMA): H2D copy rate, alone | 20 | 25.88 | 22.83 | 25.93 | 14.71 | GB/s (1e9 B/s) | chrono (issue+sync per batch) |
| default (SDMA): H2D copy rate, while the zero-copy kernel runs | 20 | 1.952 | 1.931 | 1.974 | 1.900 | GB/s (1e9 B/s) | chrono (issue+sync per batch) |
| default (SDMA): sum of both rates, together | 20 | 28.69 | 28.62 | 28.72 | 26.18 | GB/s (1e9 B/s) | hipEvent + chrono |
| HSA_ENABLE_SDMA=0: zero-copy kernel read, alone | 20 | 28.70 | 28.65 | 28.74 | 28.64 | GB/s (1e9 B/s) | hipEvent |
| HSA_ENABLE_SDMA=0: zero-copy kernel read, while copies run | 20 | 27.65 | 27.60 | 27.73 | 27.58 | GB/s (1e9 B/s) | hipEvent |
| HSA_ENABLE_SDMA=0: H2D copy rate, alone | 20 | 20.77 | 20.43 | 20.96 | 20.33 | GB/s (1e9 B/s) | chrono (issue+sync per batch) |
| HSA_ENABLE_SDMA=0: H2D copy rate, while the zero-copy kernel runs | 20 | 0.8875 | 0.8654 | 0.9105 | 0.8640 | GB/s (1e9 B/s) | chrono (issue+sync per batch) |
| HSA_ENABLE_SDMA=0: sum of both rates, together | 20 | 28.53 | 28.49 | 28.64 | 28.47 | GB/s (1e9 B/s) | hipEvent + chrono |

### 4.7 HSA AQL dispatch (task 7, stretch)

Own queue (HSA_QUEUE_TYPE_SINGLE, 4096 entries) on the gfx1101 agent, kernel objects from an unbundled code object, kernarg memory from the kernarg region, kernel-dispatch packets written by the host thread (release store of the header, then the doorbell). The tiny-kernel chain is the same kernel body as task 1c and is verified to equal init+400. All timing is `chrono` from the first packet write to the return of the wait on the last packet's completion signal (active polling).

| metric | n | median | p10 | p90 | min | unit | timer |
| --- | --- | --- | --- | --- | --- | --- | --- |
| HSA empty dispatch sustained: no barrier bit, doorbell per packet, agent scope fences | 20 | 2.226 | 2.222 | 2.229 | 2.221 | us/packet | chrono (first packet write to last completion signal) |
| HSA empty dispatch sustained: barrier bit on every packet (serialised), doorbell per packet, agent scope fences | 20 | 2.441 | 2.440 | 2.454 | 2.440 | us/packet | chrono (first packet write to last completion signal) |
| HSA empty dispatch sustained: no barrier bit, one doorbell per 64 packets | 20 | 2.276 | 2.228 | 2.278 | 2.226 | us/packet | chrono (first packet write to last completion signal) |
| HSA empty dispatch sustained: barrier bit on every packet, one doorbell per 64 packets | 20 | 2.552 | 2.548 | 2.560 | 2.546 | us/packet | chrono (first packet write to last completion signal) |
| HSA empty dispatch sustained: barrier bit on every packet, doorbell per packet, SYSTEM scope fences | 20 | 2.924 | 2.924 | 2.937 | 2.923 | us/packet | chrono (first packet write to last completion signal) |
| HSA empty dispatch sustained: barrier bit on every packet, doorbell per packet, NO fences (floor; unsafe for dependent data) | 20 | 1.635 | 1.631 | 1.648 | 1.629 | us/packet | chrono (first packet write to last completion signal) |
| HSA single dispatch + completion-signal wait (per-run median) | 20 | 14.20 | 14.16 | 14.24 | 14.13 | us | chrono |
| HSA chain of 400 tiny kernels, barrier bit ordering, doorbell per packet | 20 | 1,258 | 1,252 | 1,282 | 1,248 | us/chain | chrono (first packet write to last completion signal) |
| HSA chain of 400 tiny kernels, barrier bit ordering, per kernel | 20 | 3.146 | 3.131 | 3.205 | 3.121 | us/kernel | chrono / 400 |
| HSA chain of 400 tiny kernels, barrier bit ordering, ONE doorbell at the end | 20 | 1,265 | 1,262 | 1,271 | 1,261 | us/chain | chrono (first packet write to last completion signal) |
| HSA chain of 400 tiny kernels, barrier bit, NO acquire/release fences between kernels (last one SYSTEM release) [RESULT WRONG: needs the fences] | 20 | 669.5 | 668.2 | 671.0 | 667.5 | us/chain | chrono (first packet write to last completion signal) |
| HSA chain of 400 tiny kernels, per-kernel completion signal + barrier-AND packet, default (interrupt-capable) signals | 20 | 3,112 | 3,101 | 3,156 | 3,096 | us/chain | chrono (first packet write to last completion signal) |
| HSA chain of 400 tiny kernels, per-kernel completion signal + barrier-AND packet, default (interrupt-capable) signals [per kernel] | 20 | 7.780 | 7.753 | 7.889 | 7.741 | us/kernel | chrono / 400 |
| HSA chain of 400 tiny kernels, per-kernel completion signal + barrier-AND packet, AMD GPU-only signals | 20 | 2,955 | 2,952 | 2,979 | 2,951 | us/chain | chrono (first packet write to last completion signal) |
| HSA chain of 400 tiny kernels, per-kernel completion signal + barrier-AND packet, AMD GPU-only signals [per kernel] | 20 | 7.389 | 7.380 | 7.446 | 7.378 | us/kernel | chrono / 400 |

Fence scopes: agent scope for acquire and release unless stated; the last packet of a chain releases at system scope so the host can read the result. In the "no fences" chain the data check failed or passed as the row name says. Barrier-AND chains use one completion signal per kernel; "default" signals are interrupt-capable, "AMD GPU-only" signals are `hsa_amd_signal_create(..., HSA_AMD_SIGNAL_AMD_GPU_ONLY)`.


## 5. Interpretation (separate from the data)

These are my readings of the numbers above for D4 and D5. They are not decisions. Anything that depends on a quantity I did not measure is marked.


### 5.1 D4: persistent kernel versus graph replay

- **Dispatch has a floor of about 2.6 µs per dependent kernel on the GPU side.** Back-to-back empty kernels cost 2.606 µs each; a dependent chain of tiny kernels costs 2.938 µs each (1,175 µs for 400). The host side is not the limit: issuing 400 launches takes 266.3 to 374.4 µs while the GPU needs 1,175 µs.
- **A hipGraph replay only trims this by 11.5%** (1,041 vs 1,175 µs per 400-kernel step; 2.601 µs per kernel). A graph does not remove the per-kernel cost; it removes host work that was already hidden. For a decode step made of about 400 dependent operations, graph replay is the fallback, but it leaves roughly 1.04 ms per step in dispatch.
- **The persistent stub costs less per phase boundary, and the cost grows with the number of workgroups.** Barrier cost without work: 0.7436 µs at 60 WGs, 0.9830 at 120, 1.458 at 240. A full 400-phase step with a trivial dependent computation took 420.3, 530.8 and 682.2 µs including the launch. Against the graph replay (1,041 µs), this saves 620.2 / 509.7 / 358.3 µs per 400-phase step at 60 / 120 / 240 WGs.
- **Scale of the saving (derived, not measured):** the plan's all-resident ceiling is about 229 tok/s, that is 4.37 ms per token (section 4.3). Against that, the saving is 8.2% (240 WGs) to 14.2% (60 WGs) of a token. At 100 tok/s (10 ms) it is 3.6% to 6.2%. This stub has no load imbalance, no real work per phase and no register pressure. A real persistent kernel adds the cost of waiting for the slowest workgroup at each barrier, which I did not measure.
- **The barrier is not limited by atomic contention.** The flag-array variant (no contended read-modify-write) is within noise of the atomic counter at 120 and 240 WGs (0.9774 vs 0.9830, 1.459 vs 1.458 µs) and 7% better at 60. `s_sleep` in the spin loop changes nothing measurable. The HIP cooperative-groups `grid.sync()` is faster than my hand-written barrier at every size (0.7143 / 0.8806 / 1.372 µs vs 0.7436 / 0.9830 / 1.458). It works with `hipModuleLaunchCooperativeKernel` on this stack, so it is available as a baseline to beat.
- **Forward progress held.** No hang or mismatch in any of the persistent configurations, including 240 co-resident WGs (the occupancy limit for this kernel: 8 WGs of 256 threads per WGP). I did not test a kernel with heavier register use, so the achievable number of co-resident WGs for the real kernels is unknown. The display-compositor risk from the plan (risk 7) was **not** specifically tested. The desktop was on this GPU during all runs (VRAM in use before the runs: 183 to 342 MiB) and I saw no stall or hang, but I did not provoke the compositor.
- **Fences are a large share of every boundary.** The HSA run with no acquire/release fences between kernels takes 1.635 µs per packet instead of 2.441, and the 400-kernel chain 669.5 µs instead of 1,258 µs. I checked the data of that chain, and the row name says whether it came out right. That suggests cache maintenance accounts for about 0.8063 µs of an empty packet and about 1.473 µs of each tiny-kernel boundary, rather than the command processor alone; I did not isolate this further. A persistent kernel pays a similar cost in its barrier (two fences plus L2 round trips). I did not test whether a barrier with narrower fences is both faster and correct; that is the first thing to try if the barrier cost matters.

### 5.2 D2 Tier B (HSA dispatch) for dispatch overhead

- Raw AQL dispatch does **not** beat the HIP stream. Sustained empty dispatch is 2.226 µs/packet without the barrier bit and 2.441 with it (HIP: 2.606 µs). The 400-kernel dependent chain takes 1,258 µs, which is 7.1% **slower** than the HIP stream (1,175 µs) and 20.9% slower than the graph. One doorbell per 64 packets or one for the whole chain makes no difference.
- Barrier-AND packets with per-kernel completion signals are much worse: 2,955 µs per chain with GPU-only signals and 3,112 µs with default signals, 2.348 and 2.473 times the barrier-bit chain.
- On this evidence the 2.2 to 2.6 µs per dispatch comes from the hardware path (packet processor, fences and wave launch), not from the HIP runtime. On this data I see no support for adopting Tier B for dispatch overhead under the 5% rule. It could still matter for other D2 candidates (separate SDMA queues, CU masking), which this spike did not examine. This is a conclusion about dispatch only.

### 5.3 D5: the three miss lanes

- **PCIe is one lane, however it is used.** A kernel reading pinned host memory reaches 28.75 GB/s; `hipMemcpyAsync` reaches 28.44 GB/s. When both run at the same time (6b) the total stays at 28.69 GB/s: the zero-copy kernel keeps 26.73 of its 28.70 GB/s and the copy engine drops from 25.88 to 1.952 GB/s. Running the "PCIe copy" lane and the "zero-copy" lane concurrently therefore adds nothing; they compete for one 28.5 to 28.8 GB/s link, and the kernel reads win.
- **Per expert, zero-copy is no faster than a copy.** One 1.7 MB expert read directly takes 63.12 µs inside the kernel (71.52 µs launch+kernel); a copy takes 72.52 µs single or 68.68 µs sustained. Reading directly is 9.8% shorter than copy-then-read from VRAM (72.44 vs 80.34 µs, both with one kernel launch), and it needs no VRAM slot. Latency of one dependent read from host memory is 862.8 ns against 184.5 ns in VRAM, so zero-copy only works for bulk streaming reads with many loads in flight, not for pointer-style access.
- **PCIe budget per token (derived).** With 8 routed experts in each of 40 layers, 320 expert reads per token at about 1.71 MB each. At 28.44 GB/s, each miss costs about 60.12 µs of link time. A token with hit rate h spends 320 x (1 - h) x 60.12 µs on the link: 0.9619 ms at h = 95%, 1.924 ms at 90%, 3.848 ms at 80%. Against the all-resident ceiling of 4.37 ms per token that is 22.0%, 44.0% and 88.0% of a token. Whether the copies hide behind compute depends on prefetch timing, which this spike did not test. The link time is for copy or zero-copy, not both (see the first bullet). The hit rates are the plan's estimates, not measurements.
- **The CPU lane is the only lane independent of this link.** It uses host RAM bandwidth (59 GB/s read, from `doctor`, not re-measured here) and CPU compute. Signalling to it is cheap: a GPU↔CPU round trip through hipHostMalloc memory is 1.720 µs, far below the 29 µs the plan estimates for the CPU to read one expert. I did not measure the CPU expert compute, nor the contention between the CPU reading experts and the GPU zero-copy reading the same RAM; both are open.
- **Flags must be in coherent host memory.** hipHostMalloc with default flags and with `hipHostMallocCoherent`, and `hipHostRegister` on malloc memory, all work with the same 1.720 µs round trip. With `hipHostMallocNonCoherent` the CPU never saw the GPU's flag write (2 s timeout), so that mode cannot be used for signalling. For plain data reads the non-coherent mode is the interesting one: it is cached in the GPU L2, so repeated reads of a small buffer ran at 1,577 GB/s against 25.53 GB/s for the default type. A one-pass read is 63.09 µs for both.
- **Overlap with compute (task 6).** With the default SDMA copy path, a 4 GiB streaming kernel slows by 8.5% while 1.7 MB copies run at 25.27 GB/s next to it, and the copies slow by 2.5%. The copy traffic (about 25 GB/s) is 4% of the VRAM bandwidth, so part of the 8.5% is unexplained by bandwidth alone; I did not investigate it. With `HSA_ENABLE_SDMA=0` the copies run as blit kernels: the compute kernel slows by only 1.7%, but **the copies take 3.053 times as long** and their rate falls to 6.702 GB/s, probably because they queue behind the busy compute kernel (I did not look inside the scheduler to confirm). So miss copies need the SDMA engine; the blit-kernel path starves.
- **Memory ceiling.** The best VRAM read is 616.3 GB/s (98.8% of 624), write 581.2 GB/s (93.1%), kernel copy 486.2 GB/s of read+write traffic (77.9%), and `hipMemcpy` D2D is the same as the best copy kernel. The usable streaming read ceiling is therefore about 616 GB/s, not 624. For the plan's section 4.3 arithmetic (2.725 GB per token) the all-resident bound becomes about 226.2 tok/s at depth 0 instead of 229, **if** the dense kernels could reach the best streaming read; no kernel has been measured against this yet. Data that fits in the Infinity Cache (16 to 64 MiB buffers) re-reads at 1.5 to 1.9 TB/s (8 MiB is launch-bound at 1.1 TB/s) and L2-sized data at 2.7 to 3.2 TB/s, so small hot tensors (routers, norms, indexer state) can run faster than the VRAM roofline when they stay resident between uses.

## 6. Deviations, limits and what was not done

- **Host CPU was busy** during the final run (section 2); GPU-timed numbers are unaffected as far as I can see, host-timed `chrono` rows have long tails. A quiet-machine rerun is cheap (`run.sh`, about 4 minutes) but I could not get one: another agent's CPU job started right after.
- One `hipcc` compile (nice 19, about 5 s) ran during an **earlier** full run's section 4. That run was discarded; the final run was started afterwards with no compile running. The final run itself had no other builds from me.
- Section 1 was changed during development: the first version reset the buffer with a pageable `hipMemcpy` and a device sync before every timed run, which made graph-replay launch+sync bimodal (median 1,960 µs, p90 2,996). The final version resets once before the timed loop and verifies the result in a separate run. Early versions of the cache re-read test (several passes inside one kernel) overstated bandwidth (up to 2 TB/s for a 512 MiB buffer) because each block re-read its own slice; the final version rotates the offsets between passes and uses back-to-back launches above 4 MiB, and all sums are verified.
- **GPU→host visibility latency is not measured**, only the round trip and the GPU's own load/store costs (section 4.3). The one-way row is an assumption.
- 8 GiB copy kernel and 8 GiB `hipMemcpy` D2D are unavailable: two 8 GiB buffers do not fit in 16 GiB VRAM. 4 GiB to 4 GiB was measured instead.
- The 1.7 MB buffers use 1,782,576 B (the expert size 1,782,579 B rounded down to a multiple of 16 B, the vector width of the kernels). The H2D copies use exactly 1,782,579 B.
- hipHostMalloc(NonCoherent) signalling failed by design of the memory type (section 4.3); it was reported, not worked around. The hardware-timed CPU↔GPU result applies to one Zen 4 core at 'performance' governor, not to a loaded machine.
- Not done: DMA-queue or SDMA-engine selection (only default and `HSA_ENABLE_SDMA=0`); CU masking; real dense-kernel measurements; the CPU expert compute; contention between the CPU lane and zero-copy; NVMe; more than one GPU stream priority.
- Experiment files were under `bench/spikes/m0.2/`, `bench/results/m0.2/` (git-ignored) and this report.


## Appendix A. Every record, final run (`results_main.json`)

Statistics columns: n, median, p10, p90 and min over the n values; units and timers as listed. The "note" is the configuration of the row.

**Section 1a**

| metric | n | median | p10 | p90 | min | unit | timer | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| empty kernel sustained, host issue+drain | 20 | 2.615 | 2.605 | 2.926 | 2.601 | us/launch | chrono (steady_clock, issue start to sync return) | N=10000 empty kernels (1 WG x 64 thr) back to back on one stream; value = total/N |
| empty kernel sustained, host issue only | 20 | 1.931 | 0.7540 | 2.684 | 0.4644 | us/launch | chrono (steady_clock, issue loop only; GPU may still be running) | N=10000 empty kernels (1 WG x 64 thr) back to back on one stream; value = total/N |
| empty kernel sustained, GPU stream span | 20 | 2.606 | 2.601 | 2.806 | 2.598 | us/launch | hipEvent (record before first, after last launch) | N=10000 empty kernels (1 WG x 64 thr) back to back on one stream; value = total/N |

**Section 1b**

| metric | n | median | p10 | p90 | min | unit | timer | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| launch + hipStreamSynchronize round trip (per-run median) | 20 | 17.55 | 17.23 | 18.66 | 17.15 | us | chrono (steady_clock) | each run: median (resp. p99) over N=2000 sequences of {launch empty kernel; hipStreamSynchronize}; n counts runs |
| launch + hipStreamSynchronize round trip (per-run p99) | 20 | 23.55 | 20.10 | 34.11 | 19.58 | us | chrono (steady_clock) | each run: median (resp. p99) over N=2000 sequences of {launch empty kernel; hipStreamSynchronize}; n counts runs |

**Section 1c**

| metric | n | median | p10 | p90 | min | unit | timer | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| chain of 400 tiny kernels, host issue+drain | 20 | 1,542 | 1,196 | 1,924 | 1,195 | us/chain | chrono (steady_clock, issue start to sync return) | 400 dependent k_tiny launches (8 WG x 256 thr, out=in+1 on 2048 floats, ping-pong buffers); result verified = init+400 on a freshly reset buffer in a separate run; timed runs do not reset between runs |
| chain of 400 tiny kernels, host issue only | 20 | 374.4 | 288.1 | 779.5 | 266.3 | us/chain | chrono (steady_clock, issue loop only) | 400 dependent k_tiny launches (8 WG x 256 thr, out=in+1 on 2048 floats, ping-pong buffers); result verified = init+400 on a freshly reset buffer in a separate run; timed runs do not reset between runs |
| chain of 400 tiny kernels, GPU stream span | 20 | 1,175 | 1,175 | 1,237 | 1,174 | us/chain | hipEvent | 400 dependent k_tiny launches (8 WG x 256 thr, out=in+1 on 2048 floats, ping-pong buffers); result verified = init+400 on a freshly reset buffer in a separate run; timed runs do not reset between runs |
| chain of 400 tiny kernels, GPU stream span per kernel | 20 | 2.938 | 2.937 | 3.093 | 2.935 | us/kernel | hipEvent (span/400) | 400 dependent k_tiny launches (8 WG x 256 thr, out=in+1 on 2048 floats, ping-pong buffers); result verified = init+400 on a freshly reset buffer in a separate run; timed runs do not reset between runs |

**Section 1d**

| metric | n | median | p10 | p90 | min | unit | timer | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| graph replay of the 400-kernel chain, launch+sync | 20 | 1,056 | 1,052 | 1,062 | 1,051 | us/replay | chrono (steady_clock, hipGraphLaunch to sync return) | graph of 400 kernel nodes captured from the 400-kernel chain; instantiate took 755 us (one-off); replay result verified |
| graph replay, host hipGraphLaunch call only | 20 | 8.355 | 4.987 | 12.64 | 4.689 | us/replay | chrono (steady_clock) | graph of 400 kernel nodes captured from the 400-kernel chain; instantiate took 755 us (one-off); replay result verified |
| graph replay, GPU stream span | 20 | 1,041 | 1,037 | 1,047 | 1,036 | us/replay | hipEvent | graph of 400 kernel nodes captured from the 400-kernel chain; instantiate took 755 us (one-off); replay result verified |
| graph replay sustained (back to back) | 20 | 1,038 | 1,032 | 1,043 | 1,027 | us/replay | chrono (steady_clock) | 50 graph replays queued back to back, value = total/50 |
| graph replay sustained (back to back) | 20 | 1,038 | 1,031 | 1,042 | 1,026 | us/replay | hipEvent | 50 graph replays queued back to back, value = total/50 |

**Section 2**

| metric | n | median | p10 | p90 | min | unit | timer | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| W=60 bar=atomic-counter+gen sleep=none, 400 phases + dependent work [launch+kernel, hipEvent] | 20 | 420.3 | 419.5 | 422.2 | 388.4 | us/launch | hipEvent | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; result verified against host replica each run |
| W=60 bar=atomic-counter+gen sleep=none, 400 phases + dependent work [in-kernel loop, device] | 20 | 360.9 | 360.2 | 363.0 | 359.9 | us/launch | device wall_clock64 (WG0 thread0, loop start to end) | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; result verified against host replica each run |
| W=60 bar=atomic-counter+gen sleep=none, 400 phases + dependent work [per barrier, in-kernel] | 20 | 0.9023 | 0.9006 | 0.9075 | 0.8997 | us/barrier | device wall_clock64 / phases | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; result verified against host replica each run |
| W=60 bar=atomic-counter+gen sleep=none, 400 phases, barrier only [launch+kernel, hipEvent] | 20 | 357.6 | 355.9 | 359.1 | 355.7 | us/launch | hipEvent | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; no data work |
| W=60 bar=atomic-counter+gen sleep=none, 400 phases, barrier only [in-kernel loop, device] | 20 | 297.2 | 296.6 | 299.0 | 296.5 | us/launch | device wall_clock64 (WG0 thread0, loop start to end) | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; no data work |
| W=60 bar=atomic-counter+gen sleep=none, 400 phases, barrier only [per barrier, in-kernel] | 20 | 0.7429 | 0.7416 | 0.7474 | 0.7413 | us/barrier | device wall_clock64 / phases | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; no data work |
| W=60 bar=atomic-counter+gen sleep=none, 20000 phases, barrier only [launch+kernel, hipEvent] | 20 | 15,235 | 15,220 | 15,270 | 15,129 | us/launch | hipEvent | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; no data work |
| W=60 bar=atomic-counter+gen sleep=none, 20000 phases, barrier only [in-kernel loop, device] | 20 | 14,872 | 14,868 | 14,874 | 14,864 | us/launch | device wall_clock64 (WG0 thread0, loop start to end) | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; no data work |
| W=60 bar=atomic-counter+gen sleep=none, 20000 phases, barrier only [per barrier, in-kernel] | 20 | 0.7436 | 0.7434 | 0.7437 | 0.7432 | us/barrier | device wall_clock64 / phases | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; no data work |
| W=60 bar=atomic-counter+gen sleep=s_sleep(1), 400 phases + dependent work [launch+kernel, hipEvent] | 20 | 421.0 | 419.7 | 422.5 | 419.0 | us/launch | hipEvent | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; result verified against host replica each run |
| W=60 bar=atomic-counter+gen sleep=s_sleep(1), 400 phases + dependent work [in-kernel loop, device] | 20 | 361.5 | 360.1 | 363.6 | 359.3 | us/launch | device wall_clock64 (WG0 thread0, loop start to end) | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; result verified against host replica each run |
| W=60 bar=atomic-counter+gen sleep=s_sleep(1), 400 phases + dependent work [per barrier, in-kernel] | 20 | 0.9038 | 0.9002 | 0.9091 | 0.8983 | us/barrier | device wall_clock64 / phases | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; result verified against host replica each run |
| W=60 bar=atomic-counter+gen sleep=s_sleep(1), 400 phases, barrier only [launch+kernel, hipEvent] | 20 | 360.5 | 359.0 | 361.0 | 358.6 | us/launch | hipEvent | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; no data work |
| W=60 bar=atomic-counter+gen sleep=s_sleep(1), 400 phases, barrier only [in-kernel loop, device] | 20 | 300.8 | 300.0 | 301.4 | 299.7 | us/launch | device wall_clock64 (WG0 thread0, loop start to end) | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; no data work |
| W=60 bar=atomic-counter+gen sleep=s_sleep(1), 400 phases, barrier only [per barrier, in-kernel] | 20 | 0.7519 | 0.7500 | 0.7536 | 0.7493 | us/barrier | device wall_clock64 / phases | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; no data work |
| W=60 bar=atomic-counter+gen sleep=s_sleep(1), 20000 phases, barrier only [launch+kernel, hipEvent] | 20 | 15,467 | 15,390 | 15,603 | 15,361 | us/launch | hipEvent | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; no data work |
| W=60 bar=atomic-counter+gen sleep=s_sleep(1), 20000 phases, barrier only [in-kernel loop, device] | 20 | 15,094 | 15,036 | 15,128 | 15,014 | us/launch | device wall_clock64 (WG0 thread0, loop start to end) | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; no data work |
| W=60 bar=atomic-counter+gen sleep=s_sleep(1), 20000 phases, barrier only [per barrier, in-kernel] | 20 | 0.7547 | 0.7518 | 0.7564 | 0.7507 | us/barrier | device wall_clock64 / phases | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; no data work |
| W=60 bar=per-WG-flags+leader sleep=none, 400 phases + dependent work [launch+kernel, hipEvent] | 20 | 429.8 | 427.4 | 432.1 | 426.5 | us/launch | hipEvent | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; result verified against host replica each run |
| W=60 bar=per-WG-flags+leader sleep=none, 400 phases + dependent work [in-kernel loop, device] | 20 | 369.9 | 367.8 | 372.0 | 367.6 | us/launch | device wall_clock64 (WG0 thread0, loop start to end) | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; result verified against host replica each run |
| W=60 bar=per-WG-flags+leader sleep=none, 400 phases + dependent work [per barrier, in-kernel] | 20 | 0.9247 | 0.9195 | 0.9299 | 0.9189 | us/barrier | device wall_clock64 / phases | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; result verified against host replica each run |
| W=60 bar=per-WG-flags+leader sleep=none, 400 phases, barrier only [launch+kernel, hipEvent] | 20 | 342.4 | 336.9 | 343.6 | 305.7 | us/launch | hipEvent | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; no data work |
| W=60 bar=per-WG-flags+leader sleep=none, 400 phases, barrier only [in-kernel loop, device] | 20 | 282.5 | 277.8 | 283.9 | 277.7 | us/launch | device wall_clock64 (WG0 thread0, loop start to end) | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; no data work |
| W=60 bar=per-WG-flags+leader sleep=none, 400 phases, barrier only [per barrier, in-kernel] | 20 | 0.7063 | 0.6944 | 0.7098 | 0.6942 | us/barrier | device wall_clock64 / phases | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; no data work |
| W=60 bar=per-WG-flags+leader sleep=none, 20000 phases, barrier only [launch+kernel, hipEvent] | 20 | 14,239 | 14,159 | 14,584 | 14,058 | us/launch | hipEvent | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; no data work |
| W=60 bar=per-WG-flags+leader sleep=none, 20000 phases, barrier only [in-kernel loop, device] | 20 | 13,854 | 13,783 | 14,201 | 13,781 | us/launch | device wall_clock64 (WG0 thread0, loop start to end) | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; no data work |
| W=60 bar=per-WG-flags+leader sleep=none, 20000 phases, barrier only [per barrier, in-kernel] | 20 | 0.6927 | 0.6891 | 0.7101 | 0.6891 | us/barrier | device wall_clock64 / phases | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; no data work |
| W=60 bar=per-WG-flags+leader sleep=s_sleep(1), 400 phases + dependent work [launch+kernel, hipEvent] | 20 | 433.0 | 429.9 | 436.5 | 422.0 | us/launch | hipEvent | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; result verified against host replica each run |
| W=60 bar=per-WG-flags+leader sleep=s_sleep(1), 400 phases + dependent work [in-kernel loop, device] | 20 | 373.8 | 370.2 | 376.6 | 362.6 | us/launch | device wall_clock64 (WG0 thread0, loop start to end) | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; result verified against host replica each run |
| W=60 bar=per-WG-flags+leader sleep=s_sleep(1), 400 phases + dependent work [per barrier, in-kernel] | 20 | 0.9344 | 0.9255 | 0.9415 | 0.9066 | us/barrier | device wall_clock64 / phases | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; result verified against host replica each run |
| W=60 bar=per-WG-flags+leader sleep=s_sleep(1), 400 phases, barrier only [launch+kernel, hipEvent] | 20 | 344.0 | 341.2 | 348.8 | 340.8 | us/launch | hipEvent | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; no data work |
| W=60 bar=per-WG-flags+leader sleep=s_sleep(1), 400 phases, barrier only [in-kernel loop, device] | 20 | 284.5 | 281.6 | 289.5 | 281.2 | us/launch | device wall_clock64 (WG0 thread0, loop start to end) | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; no data work |
| W=60 bar=per-WG-flags+leader sleep=s_sleep(1), 400 phases, barrier only [per barrier, in-kernel] | 20 | 0.7111 | 0.7039 | 0.7239 | 0.7031 | us/barrier | device wall_clock64 / phases | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; no data work |
| W=60 bar=per-WG-flags+leader sleep=s_sleep(1), 20000 phases, barrier only [launch+kernel, hipEvent] | 20 | 14,821 | 14,500 | 14,936 | 14,460 | us/launch | hipEvent | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; no data work |
| W=60 bar=per-WG-flags+leader sleep=s_sleep(1), 20000 phases, barrier only [in-kernel loop, device] | 20 | 14,415 | 14,131 | 14,514 | 14,095 | us/launch | device wall_clock64 (WG0 thread0, loop start to end) | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; no data work |
| W=60 bar=per-WG-flags+leader sleep=s_sleep(1), 20000 phases, barrier only [per barrier, in-kernel] | 20 | 0.7207 | 0.7066 | 0.7257 | 0.7047 | us/barrier | device wall_clock64 / phases | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; no data work |
| W=120 bar=atomic-counter+gen sleep=none, 400 phases + dependent work [launch+kernel, hipEvent] | 20 | 530.8 | 529.3 | 531.9 | 529.0 | us/launch | hipEvent | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; result verified against host replica each run |
| W=120 bar=atomic-counter+gen sleep=none, 400 phases + dependent work [in-kernel loop, device] | 20 | 470.9 | 469.8 | 472.0 | 469.7 | us/launch | device wall_clock64 (WG0 thread0, loop start to end) | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; result verified against host replica each run |
| W=120 bar=atomic-counter+gen sleep=none, 400 phases + dependent work [per barrier, in-kernel] | 20 | 1.177 | 1.175 | 1.180 | 1.174 | us/barrier | device wall_clock64 / phases | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; result verified against host replica each run |
| W=120 bar=atomic-counter+gen sleep=none, 400 phases, barrier only [launch+kernel, hipEvent] | 20 | 452.6 | 450.5 | 453.8 | 449.8 | us/launch | hipEvent | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; no data work |
| W=120 bar=atomic-counter+gen sleep=none, 400 phases, barrier only [in-kernel loop, device] | 20 | 392.8 | 391.1 | 394.0 | 390.6 | us/launch | device wall_clock64 (WG0 thread0, loop start to end) | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; no data work |
| W=120 bar=atomic-counter+gen sleep=none, 400 phases, barrier only [per barrier, in-kernel] | 20 | 0.9820 | 0.9779 | 0.9850 | 0.9765 | us/barrier | device wall_clock64 / phases | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; no data work |
| W=120 bar=atomic-counter+gen sleep=none, 20000 phases, barrier only [launch+kernel, hipEvent] | 20 | 20,030 | 19,966 | 20,063 | 19,723 | us/launch | hipEvent | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; no data work |
| W=120 bar=atomic-counter+gen sleep=none, 20000 phases, barrier only [in-kernel loop, device] | 20 | 19,661 | 19,646 | 19,673 | 19,604 | us/launch | device wall_clock64 (WG0 thread0, loop start to end) | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; no data work |
| W=120 bar=atomic-counter+gen sleep=none, 20000 phases, barrier only [per barrier, in-kernel] | 20 | 0.9830 | 0.9823 | 0.9836 | 0.9802 | us/barrier | device wall_clock64 / phases | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; no data work |
| W=120 bar=atomic-counter+gen sleep=s_sleep(1), 400 phases + dependent work [launch+kernel, hipEvent] | 20 | 520.8 | 519.7 | 523.4 | 518.5 | us/launch | hipEvent | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; result verified against host replica each run |
| W=120 bar=atomic-counter+gen sleep=s_sleep(1), 400 phases + dependent work [in-kernel loop, device] | 20 | 461.1 | 460.1 | 463.2 | 458.8 | us/launch | device wall_clock64 (WG0 thread0, loop start to end) | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; result verified against host replica each run |
| W=120 bar=atomic-counter+gen sleep=s_sleep(1), 400 phases + dependent work [per barrier, in-kernel] | 20 | 1.153 | 1.150 | 1.158 | 1.147 | us/barrier | device wall_clock64 / phases | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; result verified against host replica each run |
| W=120 bar=atomic-counter+gen sleep=s_sleep(1), 400 phases, barrier only [launch+kernel, hipEvent] | 20 | 451.9 | 450.3 | 452.8 | 449.1 | us/launch | hipEvent | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; no data work |
| W=120 bar=atomic-counter+gen sleep=s_sleep(1), 400 phases, barrier only [in-kernel loop, device] | 20 | 392.1 | 391.4 | 393.0 | 389.8 | us/launch | device wall_clock64 (WG0 thread0, loop start to end) | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; no data work |
| W=120 bar=atomic-counter+gen sleep=s_sleep(1), 400 phases, barrier only [per barrier, in-kernel] | 20 | 0.9802 | 0.9786 | 0.9825 | 0.9746 | us/barrier | device wall_clock64 / phases | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; no data work |
| W=120 bar=atomic-counter+gen sleep=s_sleep(1), 20000 phases, barrier only [launch+kernel, hipEvent] | 20 | 20,041 | 20,012 | 20,114 | 20,007 | us/launch | hipEvent | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; no data work |
| W=120 bar=atomic-counter+gen sleep=s_sleep(1), 20000 phases, barrier only [in-kernel loop, device] | 20 | 19,662 | 19,647 | 19,695 | 19,641 | us/launch | device wall_clock64 (WG0 thread0, loop start to end) | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; no data work |
| W=120 bar=atomic-counter+gen sleep=s_sleep(1), 20000 phases, barrier only [per barrier, in-kernel] | 20 | 0.9831 | 0.9824 | 0.9848 | 0.9821 | us/barrier | device wall_clock64 / phases | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; no data work |
| W=120 bar=per-WG-flags+leader sleep=none, 400 phases + dependent work [launch+kernel, hipEvent] | 20 | 521.2 | 515.9 | 523.5 | 513.6 | us/launch | hipEvent | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; result verified against host replica each run |
| W=120 bar=per-WG-flags+leader sleep=none, 400 phases + dependent work [in-kernel loop, device] | 20 | 461.8 | 455.7 | 463.9 | 453.3 | us/launch | device wall_clock64 (WG0 thread0, loop start to end) | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; result verified against host replica each run |
| W=120 bar=per-WG-flags+leader sleep=none, 400 phases + dependent work [per barrier, in-kernel] | 20 | 1.154 | 1.139 | 1.160 | 1.133 | us/barrier | device wall_clock64 / phases | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; result verified against host replica each run |
| W=120 bar=per-WG-flags+leader sleep=none, 400 phases, barrier only [launch+kernel, hipEvent] | 20 | 451.9 | 446.6 | 454.8 | 445.9 | us/launch | hipEvent | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; no data work |
| W=120 bar=per-WG-flags+leader sleep=none, 400 phases, barrier only [in-kernel loop, device] | 20 | 392.6 | 386.9 | 394.5 | 385.8 | us/launch | device wall_clock64 (WG0 thread0, loop start to end) | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; no data work |
| W=120 bar=per-WG-flags+leader sleep=none, 400 phases, barrier only [per barrier, in-kernel] | 20 | 0.9815 | 0.9673 | 0.9863 | 0.9644 | us/barrier | device wall_clock64 / phases | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; no data work |
| W=120 bar=per-WG-flags+leader sleep=none, 20000 phases, barrier only [launch+kernel, hipEvent] | 20 | 19,921 | 19,803 | 20,105 | 19,774 | us/launch | hipEvent | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; no data work |
| W=120 bar=per-WG-flags+leader sleep=none, 20000 phases, barrier only [in-kernel loop, device] | 20 | 19,548 | 19,419 | 19,741 | 19,382 | us/launch | device wall_clock64 (WG0 thread0, loop start to end) | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; no data work |
| W=120 bar=per-WG-flags+leader sleep=none, 20000 phases, barrier only [per barrier, in-kernel] | 20 | 0.9774 | 0.9709 | 0.9871 | 0.9691 | us/barrier | device wall_clock64 / phases | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; no data work |
| W=120 bar=per-WG-flags+leader sleep=s_sleep(1), 400 phases + dependent work [launch+kernel, hipEvent] | 20 | 530.5 | 523.8 | 533.6 | 522.0 | us/launch | hipEvent | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; result verified against host replica each run |
| W=120 bar=per-WG-flags+leader sleep=s_sleep(1), 400 phases + dependent work [in-kernel loop, device] | 20 | 471.1 | 463.5 | 473.7 | 462.8 | us/launch | device wall_clock64 (WG0 thread0, loop start to end) | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; result verified against host replica each run |
| W=120 bar=per-WG-flags+leader sleep=s_sleep(1), 400 phases + dependent work [per barrier, in-kernel] | 20 | 1.178 | 1.159 | 1.184 | 1.157 | us/barrier | device wall_clock64 / phases | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; result verified against host replica each run |
| W=120 bar=per-WG-flags+leader sleep=s_sleep(1), 400 phases, barrier only [launch+kernel, hipEvent] | 20 | 453.7 | 451.5 | 456.8 | 449.1 | us/launch | hipEvent | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; no data work |
| W=120 bar=per-WG-flags+leader sleep=s_sleep(1), 400 phases, barrier only [in-kernel loop, device] | 20 | 394.0 | 392.0 | 397.4 | 389.5 | us/launch | device wall_clock64 (WG0 thread0, loop start to end) | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; no data work |
| W=120 bar=per-WG-flags+leader sleep=s_sleep(1), 400 phases, barrier only [per barrier, in-kernel] | 20 | 0.9849 | 0.9800 | 0.9934 | 0.9738 | us/barrier | device wall_clock64 / phases | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; no data work |
| W=120 bar=per-WG-flags+leader sleep=s_sleep(1), 20000 phases, barrier only [launch+kernel, hipEvent] | 20 | 20,014 | 19,903 | 20,173 | 19,875 | us/launch | hipEvent | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; no data work |
| W=120 bar=per-WG-flags+leader sleep=s_sleep(1), 20000 phases, barrier only [in-kernel loop, device] | 20 | 19,641 | 19,540 | 19,809 | 19,511 | us/launch | device wall_clock64 (WG0 thread0, loop start to end) | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; no data work |
| W=120 bar=per-WG-flags+leader sleep=s_sleep(1), 20000 phases, barrier only [per barrier, in-kernel] | 20 | 0.9821 | 0.9770 | 0.9905 | 0.9756 | us/barrier | device wall_clock64 / phases | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; no data work |
| W=240 bar=atomic-counter+gen sleep=none, 400 phases + dependent work [launch+kernel, hipEvent] | 20 | 682.2 | 676.9 | 688.5 | 676.8 | us/launch | hipEvent | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; result verified against host replica each run |
| W=240 bar=atomic-counter+gen sleep=none, 400 phases + dependent work [in-kernel loop, device] | 20 | 665.5 | 664.9 | 670.4 | 664.6 | us/launch | device wall_clock64 (WG0 thread0, loop start to end) | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; result verified against host replica each run |
| W=240 bar=atomic-counter+gen sleep=none, 400 phases + dependent work [per barrier, in-kernel] | 20 | 1.664 | 1.662 | 1.676 | 1.662 | us/barrier | device wall_clock64 / phases | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; result verified against host replica each run |
| W=240 bar=atomic-counter+gen sleep=none, 400 phases, barrier only [launch+kernel, hipEvent] | 20 | 602.4 | 601.5 | 603.3 | 601.4 | us/launch | hipEvent | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; no data work |
| W=240 bar=atomic-counter+gen sleep=none, 400 phases, barrier only [in-kernel loop, device] | 20 | 585.5 | 585.0 | 585.8 | 584.9 | us/launch | device wall_clock64 (WG0 thread0, loop start to end) | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; no data work |
| W=240 bar=atomic-counter+gen sleep=none, 400 phases, barrier only [per barrier, in-kernel] | 20 | 1.464 | 1.462 | 1.465 | 1.462 | us/barrier | device wall_clock64 / phases | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; no data work |
| W=240 bar=atomic-counter+gen sleep=none, 20000 phases, barrier only [launch+kernel, hipEvent] | 20 | 29,183 | 29,157 | 29,315 | 29,149 | us/launch | hipEvent | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; no data work |
| W=240 bar=atomic-counter+gen sleep=none, 20000 phases, barrier only [in-kernel loop, device] | 20 | 29,168 | 29,142 | 29,297 | 29,136 | us/launch | device wall_clock64 (WG0 thread0, loop start to end) | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; no data work |
| W=240 bar=atomic-counter+gen sleep=none, 20000 phases, barrier only [per barrier, in-kernel] | 20 | 1.458 | 1.457 | 1.465 | 1.457 | us/barrier | device wall_clock64 / phases | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; no data work |
| W=240 bar=atomic-counter+gen sleep=s_sleep(1), 400 phases + dependent work [launch+kernel, hipEvent] | 20 | 679.1 | 676.5 | 682.0 | 674.6 | us/launch | hipEvent | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; result verified against host replica each run |
| W=240 bar=atomic-counter+gen sleep=s_sleep(1), 400 phases + dependent work [in-kernel loop, device] | 20 | 662.4 | 661.5 | 666.4 | 661.0 | us/launch | device wall_clock64 (WG0 thread0, loop start to end) | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; result verified against host replica each run |
| W=240 bar=atomic-counter+gen sleep=s_sleep(1), 400 phases + dependent work [per barrier, in-kernel] | 20 | 1.656 | 1.654 | 1.666 | 1.653 | us/barrier | device wall_clock64 / phases | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; result verified against host replica each run |
| W=240 bar=atomic-counter+gen sleep=s_sleep(1), 400 phases, barrier only [launch+kernel, hipEvent] | 20 | 598.2 | 595.5 | 604.0 | 594.7 | us/launch | hipEvent | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; no data work |
| W=240 bar=atomic-counter+gen sleep=s_sleep(1), 400 phases, barrier only [in-kernel loop, device] | 20 | 584.2 | 582.9 | 585.5 | 582.0 | us/launch | device wall_clock64 (WG0 thread0, loop start to end) | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; no data work |
| W=240 bar=atomic-counter+gen sleep=s_sleep(1), 400 phases, barrier only [per barrier, in-kernel] | 20 | 1.460 | 1.457 | 1.464 | 1.455 | us/barrier | device wall_clock64 / phases | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; no data work |
| W=240 bar=atomic-counter+gen sleep=s_sleep(1), 20000 phases, barrier only [launch+kernel, hipEvent] | 20 | 29,207 | 29,170 | 29,236 | 29,113 | us/launch | hipEvent | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; no data work |
| W=240 bar=atomic-counter+gen sleep=s_sleep(1), 20000 phases, barrier only [in-kernel loop, device] | 20 | 29,192 | 29,155 | 29,218 | 29,096 | us/launch | device wall_clock64 (WG0 thread0, loop start to end) | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; no data work |
| W=240 bar=atomic-counter+gen sleep=s_sleep(1), 20000 phases, barrier only [per barrier, in-kernel] | 20 | 1.460 | 1.458 | 1.461 | 1.455 | us/barrier | device wall_clock64 / phases | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; no data work |
| W=240 bar=per-WG-flags+leader sleep=none, 400 phases + dependent work [launch+kernel, hipEvent] | 20 | 685.2 | 679.8 | 688.5 | 677.6 | us/launch | hipEvent | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; result verified against host replica each run |
| W=240 bar=per-WG-flags+leader sleep=none, 400 phases + dependent work [in-kernel loop, device] | 20 | 668.3 | 666.0 | 670.8 | 665.4 | us/launch | device wall_clock64 (WG0 thread0, loop start to end) | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; result verified against host replica each run |
| W=240 bar=per-WG-flags+leader sleep=none, 400 phases + dependent work [per barrier, in-kernel] | 20 | 1.671 | 1.665 | 1.677 | 1.664 | us/barrier | device wall_clock64 / phases | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; result verified against host replica each run |
| W=240 bar=per-WG-flags+leader sleep=none, 400 phases, barrier only [launch+kernel, hipEvent] | 20 | 595.6 | 592.5 | 600.8 | 591.2 | us/launch | hipEvent | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; no data work |
| W=240 bar=per-WG-flags+leader sleep=none, 400 phases, barrier only [in-kernel loop, device] | 20 | 581.3 | 579.9 | 582.4 | 579.2 | us/launch | device wall_clock64 (WG0 thread0, loop start to end) | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; no data work |
| W=240 bar=per-WG-flags+leader sleep=none, 400 phases, barrier only [per barrier, in-kernel] | 20 | 1.453 | 1.450 | 1.456 | 1.448 | us/barrier | device wall_clock64 / phases | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; no data work |
| W=240 bar=per-WG-flags+leader sleep=none, 20000 phases, barrier only [launch+kernel, hipEvent] | 20 | 29,198 | 29,086 | 29,504 | 28,998 | us/launch | hipEvent | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; no data work |
| W=240 bar=per-WG-flags+leader sleep=none, 20000 phases, barrier only [in-kernel loop, device] | 20 | 29,178 | 29,073 | 29,490 | 28,979 | us/launch | device wall_clock64 (WG0 thread0, loop start to end) | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; no data work |
| W=240 bar=per-WG-flags+leader sleep=none, 20000 phases, barrier only [per barrier, in-kernel] | 20 | 1.459 | 1.454 | 1.474 | 1.449 | us/barrier | device wall_clock64 / phases | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; no data work |
| W=240 bar=per-WG-flags+leader sleep=s_sleep(1), 400 phases + dependent work [launch+kernel, hipEvent] | 20 | 687.3 | 680.7 | 691.4 | 679.7 | us/launch | hipEvent | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; result verified against host replica each run |
| W=240 bar=per-WG-flags+leader sleep=s_sleep(1), 400 phases + dependent work [in-kernel loop, device] | 20 | 671.0 | 667.7 | 675.6 | 667.5 | us/launch | device wall_clock64 (WG0 thread0, loop start to end) | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; result verified against host replica each run |
| W=240 bar=per-WG-flags+leader sleep=s_sleep(1), 400 phases + dependent work [per barrier, in-kernel] | 20 | 1.677 | 1.669 | 1.689 | 1.669 | us/barrier | device wall_clock64 / phases | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; result verified against host replica each run |
| W=240 bar=per-WG-flags+leader sleep=s_sleep(1), 400 phases, barrier only [launch+kernel, hipEvent] | 20 | 604.0 | 600.5 | 609.5 | 600.0 | us/launch | hipEvent | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; no data work |
| W=240 bar=per-WG-flags+leader sleep=s_sleep(1), 400 phases, barrier only [in-kernel loop, device] | 20 | 590.1 | 586.9 | 592.2 | 585.8 | us/launch | device wall_clock64 (WG0 thread0, loop start to end) | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; no data work |
| W=240 bar=per-WG-flags+leader sleep=s_sleep(1), 400 phases, barrier only [per barrier, in-kernel] | 20 | 1.475 | 1.467 | 1.481 | 1.464 | us/barrier | device wall_clock64 / phases | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; no data work |
| W=240 bar=per-WG-flags+leader sleep=s_sleep(1), 20000 phases, barrier only [launch+kernel, hipEvent] | 20 | 29,510 | 29,449 | 29,661 | 29,408 | us/launch | hipEvent | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; no data work |
| W=240 bar=per-WG-flags+leader sleep=s_sleep(1), 20000 phases, barrier only [in-kernel loop, device] | 20 | 29,493 | 29,429 | 29,642 | 29,391 | us/launch | device wall_clock64 (WG0 thread0, loop start to end) | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; no data work |
| W=240 bar=per-WG-flags+leader sleep=s_sleep(1), 20000 phases, barrier only [per barrier, in-kernel] | 20 | 1.475 | 1.471 | 1.482 | 1.470 | us/barrier | device wall_clock64 / phases | occupancy (max active 256-thread WGs per multiprocessor (WGP)) = 8 -> capacity 240 WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs); 256 thr/WG; kernel launched with hipModuleLaunchKernel; no data work |

**Section 2c**

| metric | n | median | p10 | p90 | min | unit | timer | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cooperative grid.sync() W=60, 400 phases + dependent work [launch+kernel, hipEvent] | 20 | 341.8 | 339.8 | 343.7 | 326.4 | us/launch | hipEvent | hipModuleLaunchCooperativeKernel |
| cooperative grid.sync() W=60, 400 phases + dependent work [in-kernel loop, device] | 20 | 286.6 | 285.1 | 287.5 | 283.5 | us/launch | device wall_clock64 | hipModuleLaunchCooperativeKernel |
| cooperative grid.sync() W=60, 400 phases + dependent work [per barrier, in-kernel] | 20 | 0.7166 | 0.7128 | 0.7187 | 0.7088 | us/barrier | device wall_clock64 / phases | hipModuleLaunchCooperativeKernel |
| cooperative grid.sync() W=60, 20000 phases + dependent work [launch+kernel, hipEvent] | 20 | 14,342 | 14,301 | 14,395 | 14,205 | us/launch | hipEvent | hipModuleLaunchCooperativeKernel |
| cooperative grid.sync() W=60, 20000 phases + dependent work [in-kernel loop, device] | 20 | 14,287 | 14,245 | 14,338 | 14,149 | us/launch | device wall_clock64 | hipModuleLaunchCooperativeKernel |
| cooperative grid.sync() W=60, 20000 phases + dependent work [per barrier, in-kernel] | 20 | 0.7143 | 0.7122 | 0.7169 | 0.7075 | us/barrier | device wall_clock64 / phases | hipModuleLaunchCooperativeKernel |
| cooperative grid.sync() W=120, 400 phases + dependent work [launch+kernel, hipEvent] | 20 | 406.2 | 403.7 | 408.3 | 403.0 | us/launch | hipEvent | hipModuleLaunchCooperativeKernel |
| cooperative grid.sync() W=120, 400 phases + dependent work [in-kernel loop, device] | 20 | 351.2 | 348.5 | 352.7 | 348.2 | us/launch | device wall_clock64 | hipModuleLaunchCooperativeKernel |
| cooperative grid.sync() W=120, 400 phases + dependent work [per barrier, in-kernel] | 20 | 0.8779 | 0.8713 | 0.8817 | 0.8705 | us/barrier | device wall_clock64 / phases | hipModuleLaunchCooperativeKernel |
| cooperative grid.sync() W=120, 20000 phases + dependent work [launch+kernel, hipEvent] | 20 | 17,669 | 17,589 | 17,739 | 17,518 | us/launch | hipEvent | hipModuleLaunchCooperativeKernel |
| cooperative grid.sync() W=120, 20000 phases + dependent work [in-kernel loop, device] | 20 | 17,612 | 17,533 | 17,684 | 17,463 | us/launch | device wall_clock64 | hipModuleLaunchCooperativeKernel |
| cooperative grid.sync() W=120, 20000 phases + dependent work [per barrier, in-kernel] | 20 | 0.8806 | 0.8767 | 0.8842 | 0.8732 | us/barrier | device wall_clock64 / phases | hipModuleLaunchCooperativeKernel |
| cooperative grid.sync() W=240, 400 phases + dependent work [launch+kernel, hipEvent] | 20 | 594.6 | 589.4 | 621.7 | 587.4 | us/launch | hipEvent | hipModuleLaunchCooperativeKernel |
| cooperative grid.sync() W=240, 400 phases + dependent work [in-kernel loop, device] | 20 | 549.8 | 545.2 | 553.2 | 542.8 | us/launch | device wall_clock64 | hipModuleLaunchCooperativeKernel |
| cooperative grid.sync() W=240, 400 phases + dependent work [per barrier, in-kernel] | 20 | 1.375 | 1.363 | 1.383 | 1.357 | us/barrier | device wall_clock64 / phases | hipModuleLaunchCooperativeKernel |
| cooperative grid.sync() W=240, 20000 phases + dependent work [launch+kernel, hipEvent] | 20 | 27,480 | 27,344 | 27,710 | 27,217 | us/launch | hipEvent | hipModuleLaunchCooperativeKernel |
| cooperative grid.sync() W=240, 20000 phases + dependent work [in-kernel loop, device] | 20 | 27,444 | 27,303 | 27,663 | 27,175 | us/launch | device wall_clock64 | hipModuleLaunchCooperativeKernel |
| cooperative grid.sync() W=240, 20000 phases + dependent work [per barrier, in-kernel] | 20 | 1.372 | 1.365 | 1.383 | 1.359 | us/barrier | device wall_clock64 / phases | hipModuleLaunchCooperativeKernel |

**Section 3**

| metric | n | median | p10 | p90 | min | unit | timer | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ping-pong hipHostMalloc(default flags=0) round trip (all iterations pooled) | 40000 | 1.720 | 1.680 | 2.080 | 1.640 | us | device wall_clock64 (GPU store to GPU sees reply) | 1 GPU thread (system-scope release store + acquire load) <-> pinned host thread on core 3; 2000 round trips per run; GPU wall_clock64 resolution 10.000000 ns |
| ping-pong hipHostMalloc(default flags=0) round trip (per-run median) | 20 | 1.720 | 1.680 | 1.720 | 1.680 | us | device wall_clock64 | 1 GPU thread (system-scope release store + acquire load) <-> pinned host thread on core 3; 2000 round trips per run; GPU wall_clock64 resolution 10.000000 ns |
| ping-pong hipHostMalloc(default flags=0) host turnaround (sees flag to reply issued) | 40000 | 0.0300 | 0.0200 | 0.0500 | 0.0200 | us | chrono (steady_clock; includes ~2 clock reads of overhead) | 1 GPU thread (system-scope release store + acquire load) <-> pinned host thread on core 3; 2000 round trips per run; GPU wall_clock64 resolution 10.000000 ns |
| ping-pong hipHostMalloc(default flags=0) one-way visibility estimate (RTT-turnaround)/2 | 40000 | 0.8450 | 0.8245 | 1.025 | -4.044 | us | derived; ASSUMES symmetric directions (not independently measured) | 1 GPU thread (system-scope release store + acquire load) <-> pinned host thread on core 3; 2000 round trips per run; GPU wall_clock64 resolution 10.000000 ns |
| ping-pong hipHostMalloc(default flags=0) GPU system-scope acquire load of host memory | 20 | 0.8301 | 0.8199 | 0.8467 | 0.8185 | us/load | device wall_clock64 | single GPU thread, 20000 back-to-back ops per run; value = loop/iters |
| ping-pong hipHostMalloc(default flags=0) GPU system-scope release store to host memory | 20 | 0.0398 | 0.0386 | 0.0552 | 0.0381 | us/store | device wall_clock64 | single GPU thread, 20000 back-to-back ops per run; value = loop/iters |
| ping-pong hipHostMalloc(hipHostMallocCoherent) round trip (all iterations pooled) | 40000 | 1.720 | 1.680 | 2.080 | 1.640 | us | device wall_clock64 (GPU store to GPU sees reply) | 1 GPU thread (system-scope release store + acquire load) <-> pinned host thread on core 3; 2000 round trips per run; GPU wall_clock64 resolution 10.000000 ns |
| ping-pong hipHostMalloc(hipHostMallocCoherent) round trip (per-run median) | 20 | 1.720 | 1.680 | 1.720 | 1.680 | us | device wall_clock64 | 1 GPU thread (system-scope release store + acquire load) <-> pinned host thread on core 3; 2000 round trips per run; GPU wall_clock64 resolution 10.000000 ns |
| ping-pong hipHostMalloc(hipHostMallocCoherent) host turnaround (sees flag to reply issued) | 40000 | 0.0300 | 0.0200 | 0.0500 | 0.0200 | us | chrono (steady_clock; includes ~2 clock reads of overhead) | 1 GPU thread (system-scope release store + acquire load) <-> pinned host thread on core 3; 2000 round trips per run; GPU wall_clock64 resolution 10.000000 ns |
| ping-pong hipHostMalloc(hipHostMallocCoherent) one-way visibility estimate (RTT-turnaround)/2 | 40000 | 0.8450 | 0.8250 | 1.025 | -0.4875 | us | derived; ASSUMES symmetric directions (not independently measured) | 1 GPU thread (system-scope release store + acquire load) <-> pinned host thread on core 3; 2000 round trips per run; GPU wall_clock64 resolution 10.000000 ns |
| ping-pong hipHostMalloc(hipHostMallocCoherent) GPU system-scope acquire load of host memory | 20 | 0.8284 | 0.8192 | 0.8372 | 0.8149 | us/load | device wall_clock64 | single GPU thread, 20000 back-to-back ops per run; value = loop/iters |
| ping-pong hipHostMalloc(hipHostMallocCoherent) GPU system-scope release store to host memory | 20 | 0.0390 | 0.0378 | 0.0414 | 0.0374 | us/store | device wall_clock64 | single GPU thread, 20000 back-to-back ops per run; value = loop/iters |
| ping-pong hipHostMalloc(hipHostMallocNonCoherent) | - | - | - | - | - | - | **unavailable: host never saw GPU write within 2 s (flag not visible to the CPU)** | |
| ping-pong malloc+hipHostRegister(Mapped) round trip (all iterations pooled) | 40000 | 1.720 | 1.680 | 2.120 | 1.640 | us | device wall_clock64 (GPU store to GPU sees reply) | 1 GPU thread (system-scope release store + acquire load) <-> pinned host thread on core 3; 2000 round trips per run; GPU wall_clock64 resolution 10.000000 ns |
| ping-pong malloc+hipHostRegister(Mapped) round trip (per-run median) | 20 | 1.720 | 1.680 | 1.720 | 1.680 | us | device wall_clock64 | 1 GPU thread (system-scope release store + acquire load) <-> pinned host thread on core 3; 2000 round trips per run; GPU wall_clock64 resolution 10.000000 ns |
| ping-pong malloc+hipHostRegister(Mapped) host turnaround (sees flag to reply issued) | 40000 | 0.0300 | 0.0200 | 0.0410 | 0.0200 | us | chrono (steady_clock; includes ~2 clock reads of overhead) | 1 GPU thread (system-scope release store + acquire load) <-> pinned host thread on core 3; 2000 round trips per run; GPU wall_clock64 resolution 10.000000 ns |
| ping-pong malloc+hipHostRegister(Mapped) one-way visibility estimate (RTT-turnaround)/2 | 40000 | 0.8450 | 0.8200 | 1.045 | 0.5170 | us | derived; ASSUMES symmetric directions (not independently measured) | 1 GPU thread (system-scope release store + acquire load) <-> pinned host thread on core 3; 2000 round trips per run; GPU wall_clock64 resolution 10.000000 ns |
| ping-pong malloc+hipHostRegister(Mapped) GPU system-scope acquire load of host memory | 20 | 0.8347 | 0.8258 | 0.8402 | 0.8196 | us/load | device wall_clock64 | single GPU thread, 20000 back-to-back ops per run; value = loop/iters |
| ping-pong malloc+hipHostRegister(Mapped) GPU system-scope release store to host memory | 20 | 0.0396 | 0.0388 | 0.0463 | 0.0383 | us/store | device wall_clock64 | single GPU thread, 20000 back-to-back ops per run; value = loop/iters |

**Section 4**

| metric | n | median | p10 | p90 | min | unit | timer | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| VRAM write 1 GiB | 20 | 570.5 | 567.9 | 572.4 | 563.9 | GB/s (1e9 B/s) | hipEvent | best of sweep (192 configs, 5 runs each, median): blocks=120 threads=512 U=2 nontemporal=0; vs rated 624 GB/s |
| VRAM write 1 GiB | 20 | 565.3 | 562.6 | 567.4 | 558.9 | GB/s (1e9 B/s) | chrono (launch to sync return) | best of sweep (192 configs, 5 runs each, median): blocks=120 threads=512 U=2 nontemporal=0; vs rated 624 GB/s |
| VRAM write 1 GiB as % of rated 624 GB/s | 20 | 91.42 | 91.01 | 91.74 | 90.37 | % | hipEvent | best of sweep (192 configs, 5 runs each, median): blocks=120 threads=512 U=2 nontemporal=0; vs rated 624 GB/s |
| VRAM read 1 GiB | 20 | 612.5 | 612.3 | 612.7 | 612.3 | GB/s (1e9 B/s) | hipEvent | streaming sum-reduce, 128-bit loads, grid-stride; sum verified; best of sweep (192 configs, 5 runs each, median): blocks=480 threads=512 U=1 nontemporal=1; vs rated 624 GB/s |
| VRAM read 1 GiB | 20 | 607.2 | 606.7 | 607.5 | 604.4 | GB/s (1e9 B/s) | chrono (launch to sync return) | streaming sum-reduce, 128-bit loads, grid-stride; sum verified; best of sweep (192 configs, 5 runs each, median): blocks=480 threads=512 U=1 nontemporal=1; vs rated 624 GB/s |
| VRAM read 1 GiB as % of rated 624 GB/s | 20 | 98.15 | 98.13 | 98.18 | 98.12 | % | hipEvent | streaming sum-reduce, 128-bit loads, grid-stride; sum verified; best of sweep (192 configs, 5 runs each, median): blocks=480 threads=512 U=1 nontemporal=1; vs rated 624 GB/s |
| VRAM write 4 GiB | 20 | 579.5 | 575.1 | 581.3 | 571.1 | GB/s (1e9 B/s) | hipEvent | best of sweep (192 configs, 5 runs each, median): blocks=960 threads=1024 U=2 nontemporal=0; vs rated 624 GB/s |
| VRAM write 4 GiB | 20 | 577.1 | 573.6 | 579.3 | 569.2 | GB/s (1e9 B/s) | chrono (launch to sync return) | best of sweep (192 configs, 5 runs each, median): blocks=960 threads=1024 U=2 nontemporal=0; vs rated 624 GB/s |
| VRAM write 4 GiB as % of rated 624 GB/s | 20 | 92.87 | 92.17 | 93.16 | 91.52 | % | hipEvent | best of sweep (192 configs, 5 runs each, median): blocks=960 threads=1024 U=2 nontemporal=0; vs rated 624 GB/s |
| VRAM read 4 GiB | 20 | 616.0 | 615.9 | 616.4 | 615.5 | GB/s (1e9 B/s) | hipEvent | streaming sum-reduce, 128-bit loads, grid-stride; sum verified; best of sweep (192 configs, 5 runs each, median): blocks=3840 threads=256 U=1 nontemporal=1; vs rated 624 GB/s |
| VRAM read 4 GiB | 20 | 614.4 | 613.8 | 614.9 | 613.5 | GB/s (1e9 B/s) | chrono (launch to sync return) | streaming sum-reduce, 128-bit loads, grid-stride; sum verified; best of sweep (192 configs, 5 runs each, median): blocks=3840 threads=256 U=1 nontemporal=1; vs rated 624 GB/s |
| VRAM read 4 GiB as % of rated 624 GB/s | 20 | 98.72 | 98.70 | 98.77 | 98.64 | % | hipEvent | streaming sum-reduce, 128-bit loads, grid-stride; sum verified; best of sweep (192 configs, 5 runs each, median): blocks=3840 threads=256 U=1 nontemporal=1; vs rated 624 GB/s |
| VRAM write 8 GiB | 20 | 581.2 | 576.5 | 582.4 | 575.7 | GB/s (1e9 B/s) | hipEvent | best of sweep (192 configs, 5 runs each, median): blocks=960 threads=1024 U=2 nontemporal=0; vs rated 624 GB/s |
| VRAM write 8 GiB | 20 | 579.7 | 574.8 | 581.2 | 574.4 | GB/s (1e9 B/s) | chrono (launch to sync return) | best of sweep (192 configs, 5 runs each, median): blocks=960 threads=1024 U=2 nontemporal=0; vs rated 624 GB/s |
| VRAM write 8 GiB as % of rated 624 GB/s | 20 | 93.15 | 92.40 | 93.34 | 92.27 | % | hipEvent | best of sweep (192 configs, 5 runs each, median): blocks=960 threads=1024 U=2 nontemporal=0; vs rated 624 GB/s |
| VRAM read 8 GiB | 20 | 616.3 | 616.2 | 618.1 | 616.1 | GB/s (1e9 B/s) | hipEvent | streaming sum-reduce, 128-bit loads, grid-stride; sum verified; best of sweep (192 configs, 5 runs each, median): blocks=7680 threads=256 U=1 nontemporal=1; vs rated 624 GB/s |
| VRAM read 8 GiB | 20 | 615.2 | 614.6 | 616.9 | 611.6 | GB/s (1e9 B/s) | chrono (launch to sync return) | streaming sum-reduce, 128-bit loads, grid-stride; sum verified; best of sweep (192 configs, 5 runs each, median): blocks=7680 threads=256 U=1 nontemporal=1; vs rated 624 GB/s |
| VRAM read 8 GiB as % of rated 624 GB/s | 20 | 98.77 | 98.75 | 99.05 | 98.74 | % | hipEvent | streaming sum-reduce, 128-bit loads, grid-stride; sum verified; best of sweep (192 configs, 5 runs each, median): blocks=7680 threads=256 U=1 nontemporal=1; vs rated 624 GB/s |
| VRAM copy kernel 1 GiB (read+write traffic) | 20 | 481.7 | 480.5 | 483.2 | 480.2 | GB/s (1e9 B/s) | hipEvent | read S + write S; copy verified by summing dst; best of sweep: blocks=960 threads=256 U=2 nontemporal=0 |
| VRAM copy kernel 1 GiB (read+write traffic) | 20 | 479.6 | 478.2 | 481.0 | 477.6 | GB/s (1e9 B/s) | chrono (launch to sync return) | read S + write S; copy verified by summing dst; best of sweep: blocks=960 threads=256 U=2 nontemporal=0 |
| VRAM copy kernel 1 GiB (copy rate = S/t) | 20 | 240.9 | 240.2 | 241.6 | 240.1 | GB/s (1e9 B/s) | hipEvent | read S + write S; copy verified by summing dst; best of sweep: blocks=960 threads=256 U=2 nontemporal=0 |
| VRAM copy kernel 1 GiB traffic as % of rated 624 GB/s | 20 | 77.20 | 77.00 | 77.44 | 76.95 | % | hipEvent | read S + write S; copy verified by summing dst; best of sweep: blocks=960 threads=256 U=2 nontemporal=0 |
| hipMemcpy D2D 1 GiB (read+write traffic) | 20 | 472.7 | 471.6 | 473.7 | 470.9 | GB/s (1e9 B/s) | hipEvent | hipMemcpyAsync D2D on one stream; content verified |
| hipMemcpy D2D 1 GiB (read+write traffic) | 20 | 470.6 | 469.7 | 472.0 | 468.8 | GB/s (1e9 B/s) | chrono (call to sync return) | hipMemcpyAsync D2D on one stream; content verified |
| hipMemcpy D2D 1 GiB (copy rate = S/t) | 20 | 236.4 | 235.8 | 236.9 | 235.4 | GB/s (1e9 B/s) | hipEvent | hipMemcpyAsync D2D on one stream; content verified |
| VRAM copy kernel 4 GiB (read+write traffic) | 20 | 486.2 | 483.1 | 492.3 | 483.0 | GB/s (1e9 B/s) | hipEvent | read S + write S; copy verified by summing dst; best of sweep: blocks=240 threads=256 U=1 nontemporal=0 |
| VRAM copy kernel 4 GiB (read+write traffic) | 20 | 485.3 | 482.3 | 491.5 | 481.6 | GB/s (1e9 B/s) | chrono (launch to sync return) | read S + write S; copy verified by summing dst; best of sweep: blocks=240 threads=256 U=1 nontemporal=0 |
| VRAM copy kernel 4 GiB (copy rate = S/t) | 20 | 243.1 | 241.6 | 246.1 | 241.5 | GB/s (1e9 B/s) | hipEvent | read S + write S; copy verified by summing dst; best of sweep: blocks=240 threads=256 U=1 nontemporal=0 |
| VRAM copy kernel 4 GiB traffic as % of rated 624 GB/s | 20 | 77.92 | 77.43 | 78.89 | 77.40 | % | hipEvent | read S + write S; copy verified by summing dst; best of sweep: blocks=240 threads=256 U=1 nontemporal=0 |
| hipMemcpy D2D 4 GiB (read+write traffic) | 20 | 485.6 | 483.5 | 489.2 | 482.7 | GB/s (1e9 B/s) | hipEvent | hipMemcpyAsync D2D on one stream; content verified |
| hipMemcpy D2D 4 GiB (read+write traffic) | 20 | 484.4 | 482.6 | 488.4 | 481.0 | GB/s (1e9 B/s) | chrono (call to sync return) | hipMemcpyAsync D2D on one stream; content verified |
| hipMemcpy D2D 4 GiB (copy rate = S/t) | 20 | 242.8 | 241.8 | 244.6 | 241.4 | GB/s (1e9 B/s) | hipEvent | hipMemcpyAsync D2D on one stream; content verified |
| copy kernel 8 GiB -> 8 GiB | - | - | - | - | - | - | **unavailable: 2 x 8 GiB does not fit in VRAM (total 17163091968 B): hipMalloc: out of memory** | |
| hipMemcpy D2D 8 GiB | - | - | - | - | - | - | **unavailable: 2 x 8 GiB does not fit in VRAM (total 17163091968 B): hipMalloc: out of memory** | |
| VRAM re-read, buffer 1.7 MB (1,782,576 B) | 20 | 2,662 | 2,654 | 2,684 | 2,650 | GB/s (1e9 B/s) | hipEvent | 4818 passes inside one kernel (rotated offsets), total 8190 MiB read; sum verified; best of sweep: blocks=60 threads=512 U=2 nontemporal=0 |
| VRAM re-read, buffer 4 MiB | 20 | 3,175 | 3,166 | 3,189 | 3,161 | GB/s (1e9 B/s) | hipEvent | 2048 passes inside one kernel (rotated offsets), total 8192 MiB read; sum verified; best of sweep: blocks=240 threads=256 U=2 nontemporal=0 |
| VRAM re-read, buffer 8 MiB | 20 | 1,076 | 1,051 | 1,079 | 1,043 | GB/s (1e9 B/s) | hipEvent | 512 back-to-back single-pass launches (includes per-launch overhead), total 4096 MiB read; sum verified; best of sweep: blocks=60 threads=256 U=8 nontemporal=0 |
| VRAM re-read, buffer 16 MiB | 20 | 1,479 | 1,463 | 1,481 | 1,444 | GB/s (1e9 B/s) | hipEvent | 512 back-to-back single-pass launches (includes per-launch overhead), total 8192 MiB read; sum verified; best of sweep: blocks=120 threads=256 U=4 nontemporal=0 |
| VRAM re-read, buffer 32 MiB | 20 | 1,806 | 1,804 | 1,806 | 1,792 | GB/s (1e9 B/s) | hipEvent | 256 back-to-back single-pass launches (includes per-launch overhead), total 8192 MiB read; sum verified; best of sweep: blocks=60 threads=512 U=4 nontemporal=0 |
| VRAM re-read, buffer 48 MiB | 20 | 1,939 | 1,936 | 1,940 | 1,700 | GB/s (1e9 B/s) | hipEvent | 170 back-to-back single-pass launches (includes per-launch overhead), total 8160 MiB read; sum verified; best of sweep: blocks=120 threads=256 U=2 nontemporal=0 |
| VRAM re-read, buffer 64 MiB | 20 | 1,874 | 1,844 | 1,986 | 1,774 | GB/s (1e9 B/s) | hipEvent | 128 back-to-back single-pass launches (includes per-launch overhead), total 8192 MiB read; sum verified; best of sweep: blocks=60 threads=512 U=4 nontemporal=0 |
| VRAM re-read, buffer 96 MiB | 20 | 592.8 | 592.5 | 593.4 | 591.0 | GB/s (1e9 B/s) | hipEvent | 85 back-to-back single-pass launches (includes per-launch overhead), total 8160 MiB read; sum verified; best of sweep: blocks=480 threads=512 U=2 nontemporal=0 |
| VRAM re-read, buffer 128 MiB | 20 | 596.6 | 596.3 | 596.8 | 595.7 | GB/s (1e9 B/s) | hipEvent | 64 back-to-back single-pass launches (includes per-launch overhead), total 8192 MiB read; sum verified; best of sweep: blocks=960 threads=256 U=2 nontemporal=0 |
| VRAM re-read, buffer 256 MiB | 20 | 603.3 | 602.7 | 603.9 | 602.1 | GB/s (1e9 B/s) | hipEvent | 32 back-to-back single-pass launches (includes per-launch overhead), total 8192 MiB read; sum verified; best of sweep: blocks=480 threads=1024 U=2 nontemporal=0 |
| VRAM re-read, buffer 512 MiB | 20 | 606.9 | 605.9 | 607.3 | 605.7 | GB/s (1e9 B/s) | hipEvent | 16 back-to-back single-pass launches (includes per-launch overhead), total 8192 MiB read; sum verified; best of sweep: blocks=960 threads=1024 U=2 nontemporal=0 |

**Section 5**

| metric | n | median | p10 | p90 | min | unit | timer | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline: single empty kernel (60 WG x 256) | 200 | 7.680 | 7.440 | 7.800 | 7.360 | us | hipEvent | single launch, events around it; this is the floor for the 1.7 MB read numbers below |
| baseline: single empty kernel (60 WG x 256) | 200 | 20.27 | 19.85 | 20.99 | 19.35 | us | chrono (launch to sync return) | single launch |
| single read of 1.7 MB from VRAM, kernel span | 100 | 10.72 | 10.64 | 10.88 | 10.60 | us | hipEvent (launch+kernel) | 1,782,576 B read once from VRAM (L2/MALL may hold it from previous runs); grid 60x128 (tuned by median of 7) |
| single read of 1.7 MB from VRAM, in-kernel span | 100 | 2.340 | 2.320 | 2.360 | 2.280 | us | device wall_clock64 (min start to max end over WGs) | 1,782,576 B read once from VRAM (L2/MALL may hold it from previous runs); grid 60x128 (tuned by median of 7) |
| single read of 1.7 MB from VRAM, launch to sync | 100 | 23.34 | 22.85 | 23.88 | 22.58 | us | chrono | 1,782,576 B read once from VRAM (L2/MALL may hold it from previous runs); grid 60x128 (tuned by median of 7) |
| single read of hipHostMalloc(default) 1.7 MB, kernel span | 100 | 71.52 | 71.40 | 71.68 | 71.32 | us | hipEvent (launch+kernel) | single pass, sum verified; grid 240x512 (tuned by median of 7) |
| single read of hipHostMalloc(default) 1.7 MB, in-kernel span | 100 | 63.12 | 63.08 | 63.21 | 62.96 | us | device wall_clock64 (min start to max end over WGs) | single pass, sum verified; grid 240x512 (tuned by median of 7) |
| single read of hipHostMalloc(default) 1.7 MB, launch to sync | 100 | 85.00 | 84.03 | 88.04 | 83.40 | us | chrono | single pass, sum verified; grid 240x512 (tuned by median of 7) |
| single read of hipHostMalloc(default) 1.7 MB, bandwidth | 100 | 24.92 | 24.87 | 24.97 | 23.30 | GB/s (1e9 B/s) | hipEvent | single pass, sum verified; grid 240x512 (tuned by median of 7) |
| single read of hipHostMalloc(default) 1.7 MB, bandwidth | 100 | 28.24 | 28.20 | 28.26 | 28.13 | GB/s (1e9 B/s) | device wall_clock64 in-kernel span | single pass, sum verified; grid 240x512 (tuned by median of 7) |
| sustained re-read of hipHostMalloc(default) 1.7 MB (200 passes in one kernel) | 20 | 25.53 | 25.22 | 25.57 | 25.13 | GB/s (1e9 B/s) | hipEvent | best config blocks=480 threads=256 U=4 nontemporal=0; whether the GPU caches host memory between passes depends on the memory type |
| single read of hipHostMalloc(default) 256 MiB, kernel span | 20 | 9,326 | 9,325 | 9,422 | 9,324 | us | hipEvent (launch+kernel) | single pass, sum verified; grid 15x128 (tuned by median of 7) |
| single read of hipHostMalloc(default) 256 MiB, in-kernel span | 20 | 9,316 | 9,315 | 9,413 | 9,315 | us | device wall_clock64 (min start to max end over WGs) | single pass, sum verified; grid 15x128 (tuned by median of 7) |
| single read of hipHostMalloc(default) 256 MiB, launch to sync | 20 | 9,350 | 9,346 | 9,450 | 9,346 | us | chrono | single pass, sum verified; grid 15x128 (tuned by median of 7) |
| single read of hipHostMalloc(default) 256 MiB, bandwidth | 20 | 28.78 | 28.49 | 28.79 | 28.31 | GB/s (1e9 B/s) | hipEvent | single pass, sum verified; grid 15x128 (tuned by median of 7) |
| single read of hipHostMalloc(default) 256 MiB, bandwidth | 20 | 28.81 | 28.52 | 28.82 | 28.34 | GB/s (1e9 B/s) | device wall_clock64 in-kernel span | single pass, sum verified; grid 15x128 (tuned by median of 7) |
| kernel read bandwidth from hipHostMalloc(default) 256 MiB, generic read kernel (tuned) | 20 | 28.75 | 28.47 | 28.75 | 28.31 | GB/s (1e9 B/s) | hipEvent | best config blocks=60 threads=512 U=1 nontemporal=0 (grid sweep: 63 configs) |
| single read of hipHostMalloc(NonCoherent) 1.7 MB, kernel span | 100 | 72.02 | 71.88 | 72.24 | 71.76 | us | hipEvent (launch+kernel) | single pass, sum verified; grid 15x128 (tuned by median of 7) |
| single read of hipHostMalloc(NonCoherent) 1.7 MB, in-kernel span | 100 | 63.09 | 63.00 | 63.17 | 62.92 | us | device wall_clock64 (min start to max end over WGs) | single pass, sum verified; grid 15x128 (tuned by median of 7) |
| single read of hipHostMalloc(NonCoherent) 1.7 MB, launch to sync | 100 | 86.13 | 85.21 | 94.42 | 84.61 | us | chrono | single pass, sum verified; grid 15x128 (tuned by median of 7) |
| single read of hipHostMalloc(NonCoherent) 1.7 MB, bandwidth | 100 | 24.75 | 24.68 | 24.80 | 24.62 | GB/s (1e9 B/s) | hipEvent | single pass, sum verified; grid 15x128 (tuned by median of 7) |
| single read of hipHostMalloc(NonCoherent) 1.7 MB, bandwidth | 100 | 28.26 | 28.22 | 28.29 | 28.13 | GB/s (1e9 B/s) | device wall_clock64 in-kernel span | single pass, sum verified; grid 15x128 (tuned by median of 7) |
| sustained re-read of hipHostMalloc(NonCoherent) 1.7 MB (200 passes in one kernel) | 20 | 1,577 | 1,572 | 1,601 | 1,571 | GB/s (1e9 B/s) | hipEvent | best config blocks=60 threads=1024 U=2 nontemporal=0; whether the GPU caches host memory between passes depends on the memory type |
| single read of hipHostMalloc(NonCoherent) 256 MiB, kernel span | 20 | 9,326 | 9,326 | 9,425 | 9,325 | us | hipEvent (launch+kernel) | single pass, sum verified; grid 15x128 (tuned by median of 7) |
| single read of hipHostMalloc(NonCoherent) 256 MiB, in-kernel span | 20 | 9,318 | 9,317 | 9,416 | 9,316 | us | device wall_clock64 (min start to max end over WGs) | single pass, sum verified; grid 15x128 (tuned by median of 7) |
| single read of hipHostMalloc(NonCoherent) 256 MiB, launch to sync | 20 | 9,351 | 9,346 | 9,453 | 9,345 | us | chrono | single pass, sum verified; grid 15x128 (tuned by median of 7) |
| single read of hipHostMalloc(NonCoherent) 256 MiB, bandwidth | 20 | 28.78 | 28.48 | 28.79 | 28.35 | GB/s (1e9 B/s) | hipEvent | single pass, sum verified; grid 15x128 (tuned by median of 7) |
| single read of hipHostMalloc(NonCoherent) 256 MiB, bandwidth | 20 | 28.81 | 28.51 | 28.81 | 28.38 | GB/s (1e9 B/s) | device wall_clock64 in-kernel span | single pass, sum verified; grid 15x128 (tuned by median of 7) |
| kernel read bandwidth from hipHostMalloc(NonCoherent) 256 MiB, generic read kernel (tuned) | 20 | 28.75 | 28.74 | 28.75 | 28.48 | GB/s (1e9 B/s) | hipEvent | best config blocks=60 threads=256 U=1 nontemporal=0 (grid sweep: 63 configs) |
| single read of malloc+hipHostRegister(Mapped) 1.7 MB, kernel span | 100 | 72.00 | 71.92 | 72.28 | 71.80 | us | hipEvent (launch+kernel) | single pass, sum verified; grid 15x128 (tuned by median of 7) |
| single read of malloc+hipHostRegister(Mapped) 1.7 MB, in-kernel span | 100 | 63.08 | 63.02 | 63.17 | 62.92 | us | device wall_clock64 (min start to max end over WGs) | single pass, sum verified; grid 15x128 (tuned by median of 7) |
| single read of malloc+hipHostRegister(Mapped) 1.7 MB, launch to sync | 100 | 85.59 | 85.03 | 93.88 | 84.65 | us | chrono | single pass, sum verified; grid 15x128 (tuned by median of 7) |
| single read of malloc+hipHostRegister(Mapped) 1.7 MB, bandwidth | 100 | 24.76 | 24.66 | 24.79 | 23.39 | GB/s (1e9 B/s) | hipEvent | single pass, sum verified; grid 15x128 (tuned by median of 7) |
| single read of malloc+hipHostRegister(Mapped) 1.7 MB, bandwidth | 100 | 28.26 | 28.22 | 28.29 | 26.68 | GB/s (1e9 B/s) | device wall_clock64 in-kernel span | single pass, sum verified; grid 15x128 (tuned by median of 7) |
| sustained re-read of malloc+hipHostRegister(Mapped) 1.7 MB (200 passes in one kernel) | 20 | 25.48 | 25.28 | 25.53 | 25.19 | GB/s (1e9 B/s) | hipEvent | best config blocks=480 threads=512 U=2 nontemporal=0; whether the GPU caches host memory between passes depends on the memory type |
| single read of malloc+hipHostRegister(Mapped) 256 MiB, kernel span | 20 | 9,326 | 9,325 | 9,424 | 9,324 | us | hipEvent (launch+kernel) | single pass, sum verified; grid 15x128 (tuned by median of 7) |
| single read of malloc+hipHostRegister(Mapped) 256 MiB, in-kernel span | 20 | 9,317 | 9,316 | 9,416 | 9,315 | us | device wall_clock64 (min start to max end over WGs) | single pass, sum verified; grid 15x128 (tuned by median of 7) |
| single read of malloc+hipHostRegister(Mapped) 256 MiB, launch to sync | 20 | 9,350 | 9,344 | 9,457 | 9,342 | us | chrono | single pass, sum verified; grid 15x128 (tuned by median of 7) |
| single read of malloc+hipHostRegister(Mapped) 256 MiB, bandwidth | 20 | 28.78 | 28.48 | 28.79 | 28.36 | GB/s (1e9 B/s) | hipEvent | single pass, sum verified; grid 15x128 (tuned by median of 7) |
| single read of malloc+hipHostRegister(Mapped) 256 MiB, bandwidth | 20 | 28.81 | 28.51 | 28.81 | 28.39 | GB/s (1e9 B/s) | device wall_clock64 in-kernel span | single pass, sum verified; grid 15x128 (tuned by median of 7) |
| kernel read bandwidth from malloc+hipHostRegister(Mapped) 256 MiB, generic read kernel (tuned) | 20 | 28.75 | 28.46 | 28.75 | 28.31 | GB/s (1e9 B/s) | hipEvent | best config blocks=60 threads=256 U=4 nontemporal=0 (grid sweep: 63 configs) |
| hipMemcpyAsync H2D 1,782,579 B from pinned, single | 200 | 72.52 | 71.92 | 73.20 | 71.32 | us | hipEvent (around the copy) | doctor measured 73.1 us for this size |
| hipMemcpyAsync H2D 1,782,579 B from pinned, single | 200 | 88.05 | 86.27 | 89.74 | 85.37 | us | chrono (call to sync return) | doctor measured 73.1 us for this size |
| hipMemcpyAsync H2D 1,782,579 B, sustained back to back | 20 | 68.68 | 68.62 | 69.33 | 68.58 | us/copy | hipEvent | 100 copies queued, total/100 |
| hipMemcpyAsync H2D 1,782,579 B, sustained back to back | 20 | 68.95 | 68.90 | 69.92 | 68.86 | us/copy | chrono | 100 copies queued, total/100 |
| hipMemcpyAsync H2D 256 MiB from pinned | 20 | 28.44 | 28.42 | 28.53 | 28.29 | GB/s (1e9 B/s) | hipEvent | doctor measured 28.4 GB/s |
| H2D copy of 1.7 MB + kernel read from VRAM (one stream) | 100 | 80.34 | 79.80 | 80.96 | 79.44 | us | hipEvent (before copy to after kernel) | the copy-then-compute path for one expert; kernel grid 60x128 |
| kernel reads the 1.7 MB directly from pinned host memory | 100 | 72.44 | 72.32 | 72.64 | 72.24 | us | hipEvent (launch+kernel) | zero-copy path for one expert; same grid |
| dependent-load latency, VRAM | 20 | 184.5 | 178.6 | 188.5 | 177.9 | ns/hop | device wall_clock64 / hops | 4096 nodes one cycle, 64 KiB apart over 256 MiB, 1 thread; includes TLB misses |
| dependent-load latency, hipHostMalloc(default) | 20 | 862.8 | 858.8 | 866.9 | 854.2 | ns/hop | device wall_clock64 / hops | 4096 nodes one cycle, 64 KiB apart over 256 MiB, 1 thread; includes TLB misses |
| dependent-load latency, hipHostMalloc(NonCoherent) | 20 | 862.8 | 857.5 | 865.9 | 854.9 | ns/hop | device wall_clock64 / hops | 4096 nodes one cycle, 64 KiB apart over 256 MiB, 1 thread; includes TLB misses |
| dependent-load latency, malloc+hipHostRegister(Mapped) | 20 | 861.3 | 858.2 | 874.2 | 855.7 | ns/hop | device wall_clock64 / hops | 4096 nodes one cycle, 64 KiB apart over 256 MiB, 1 thread; includes TLB misses |

**Section 6**

| metric | n | median | p10 | p90 | min | unit | timer | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| read kernel alone | 20 | 152.5 | 152.4 | 152.8 | 152.4 | ms | hipEvent | kernel: streaming read of 4 GiB VRAM, 22 back-to-back single-pass launches, blocks=3840 threads=256 U=1 nontemporal=1 on stream A; copies: hipMemcpyAsync H2D 1,782,579 B pinned->VRAM on stream B in batches of 20 (issue+sync); HSA_ENABLE_SDMA=(unset; runtime default); concurrent copy figures only use batches fully inside the kernel's run |
| read kernel while copies run on stream B | 20 | 165.4 | 165.3 | 165.4 | 165.2 | ms | hipEvent | kernel: streaming read of 4 GiB VRAM, 22 back-to-back single-pass launches, blocks=3840 threads=256 U=1 nontemporal=1 on stream A; copies: hipMemcpyAsync H2D 1,782,579 B pinned->VRAM on stream B in batches of 20 (issue+sync); HSA_ENABLE_SDMA=(unset; runtime default); concurrent copy figures only use batches fully inside the kernel's run |
| read kernel slowdown (concurrent / alone) | 20 | 1.085 | 1.083 | 1.085 | 1.082 | ratio | hipEvent | kernel: streaming read of 4 GiB VRAM, 22 back-to-back single-pass launches, blocks=3840 threads=256 U=1 nontemporal=1 on stream A; copies: hipMemcpyAsync H2D 1,782,579 B pinned->VRAM on stream B in batches of 20 (issue+sync); HSA_ENABLE_SDMA=(unset; runtime default); concurrent copy figures only use batches fully inside the kernel's run |
| H2D copy alone (median of 30 batches/run) | 20 | 68.85 | 68.76 | 68.99 | 68.72 | us/copy | chrono (issue+sync per batch)/20 | kernel: streaming read of 4 GiB VRAM, 22 back-to-back single-pass launches, blocks=3840 threads=256 U=1 nontemporal=1 on stream A; copies: hipMemcpyAsync H2D 1,782,579 B pinned->VRAM on stream B in batches of 20 (issue+sync); HSA_ENABLE_SDMA=(unset; runtime default); concurrent copy figures only use batches fully inside the kernel's run |
| H2D copy during the kernel (median of batches fully inside) | 20 | 70.54 | 70.50 | 70.59 | 70.50 | us/copy | chrono (issue+sync per batch)/20 | kernel: streaming read of 4 GiB VRAM, 22 back-to-back single-pass launches, blocks=3840 threads=256 U=1 nontemporal=1 on stream A; copies: hipMemcpyAsync H2D 1,782,579 B pinned->VRAM on stream B in batches of 20 (issue+sync); HSA_ENABLE_SDMA=(unset; runtime default); concurrent copy figures only use batches fully inside the kernel's run |
| H2D copy slowdown (concurrent / alone) | 20 | 1.025 | 1.022 | 1.026 | 0.9257 | ratio | chrono | kernel: streaming read of 4 GiB VRAM, 22 back-to-back single-pass launches, blocks=3840 threads=256 U=1 nontemporal=1 on stream A; copies: hipMemcpyAsync H2D 1,782,579 B pinned->VRAM on stream B in batches of 20 (issue+sync); HSA_ENABLE_SDMA=(unset; runtime default); concurrent copy figures only use batches fully inside the kernel's run |
| H2D copy rate alone | 20 | 25.89 | 25.84 | 25.93 | 23.40 | GB/s (1e9 B/s) | chrono | kernel: streaming read of 4 GiB VRAM, 22 back-to-back single-pass launches, blocks=3840 threads=256 U=1 nontemporal=1 on stream A; copies: hipMemcpyAsync H2D 1,782,579 B pinned->VRAM on stream B in batches of 20 (issue+sync); HSA_ENABLE_SDMA=(unset; runtime default); concurrent copy figures only use batches fully inside the kernel's run |
| H2D copy rate during the kernel | 20 | 25.27 | 25.25 | 25.28 | 25.22 | GB/s (1e9 B/s) | chrono | kernel: streaming read of 4 GiB VRAM, 22 back-to-back single-pass launches, blocks=3840 threads=256 U=1 nontemporal=1 on stream A; copies: hipMemcpyAsync H2D 1,782,579 B pinned->VRAM on stream B in batches of 20 (issue+sync); HSA_ENABLE_SDMA=(unset; runtime default); concurrent copy figures only use batches fully inside the kernel's run |
| copies completed inside the kernel window per run | 20 | 2,320 | 2,320 | 2,320 | 2,280 | copies | count | kernel: streaming read of 4 GiB VRAM, 22 back-to-back single-pass launches, blocks=3840 threads=256 U=1 nontemporal=1 on stream A; copies: hipMemcpyAsync H2D 1,782,579 B pinned->VRAM on stream B in batches of 20 (issue+sync); HSA_ENABLE_SDMA=(unset; runtime default); concurrent copy figures only use batches fully inside the kernel's run |

**Section 6b**

| metric | n | median | p10 | p90 | min | unit | timer | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| zero-copy kernel read of pinned host memory, alone | 20 | 28.70 | 28.66 | 28.74 | 28.65 | GB/s (1e9 B/s) | hipEvent | stream A: 10 back-to-back reads of 256 MiB pinned host memory by a kernel (blocks=3840 threads=256 U=4 nontemporal=0); stream B: H2D copies of 1,782,579 B pinned->VRAM in batches of 20; HSA_ENABLE_SDMA=(unset; runtime default) |
| zero-copy kernel read of pinned host memory, while H2D copies run | 20 | 26.73 | 26.68 | 26.77 | 24.18 | GB/s (1e9 B/s) | hipEvent | stream A: 10 back-to-back reads of 256 MiB pinned host memory by a kernel (blocks=3840 threads=256 U=4 nontemporal=0); stream B: H2D copies of 1,782,579 B pinned->VRAM in batches of 20; HSA_ENABLE_SDMA=(unset; runtime default) |
| H2D copy rate alone | 20 | 25.88 | 22.83 | 25.93 | 14.71 | GB/s (1e9 B/s) | chrono (issue+sync per batch) | stream A: 10 back-to-back reads of 256 MiB pinned host memory by a kernel (blocks=3840 threads=256 U=4 nontemporal=0); stream B: H2D copies of 1,782,579 B pinned->VRAM in batches of 20; HSA_ENABLE_SDMA=(unset; runtime default) |
| H2D copy rate while the zero-copy kernel runs | 20 | 1.952 | 1.931 | 1.974 | 1.900 | GB/s (1e9 B/s) | chrono (issue+sync per batch) | stream A: 10 back-to-back reads of 256 MiB pinned host memory by a kernel (blocks=3840 threads=256 U=4 nontemporal=0); stream B: H2D copies of 1,782,579 B pinned->VRAM in batches of 20; HSA_ENABLE_SDMA=(unset; runtime default) |
| sum of both rates when run together (PCIe total) | 20 | 28.69 | 28.62 | 28.72 | 26.18 | GB/s (1e9 B/s) | hipEvent + chrono | stream A: 10 back-to-back reads of 256 MiB pinned host memory by a kernel (blocks=3840 threads=256 U=4 nontemporal=0); stream B: H2D copies of 1,782,579 B pinned->VRAM in batches of 20; HSA_ENABLE_SDMA=(unset; runtime default) |

**Section 7a**

| metric | n | median | p10 | p90 | min | unit | timer | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HSA empty dispatch sustained: no barrier bit, doorbell per packet, agent scope fences | 20 | 2.226 | 2.222 | 2.229 | 2.221 | us/packet | chrono (first packet write to last completion signal) | N=10000 empty kernels (1 WG x 256); own AQL queue (HSA_QUEUE_TYPE_SINGLE, 4096 entries); kernel objects from an unbundled code object loaded with hsa_code_object_reader; kernarg in the kernarg region; packets submitted by the host thread with a release store of the header and a doorbell write |
| HSA empty dispatch sustained: barrier bit on every packet (serialised), doorbell per packet, agent scope fences | 20 | 2.441 | 2.440 | 2.454 | 2.440 | us/packet | chrono (first packet write to last completion signal) | N=10000 empty kernels (1 WG x 256); own AQL queue (HSA_QUEUE_TYPE_SINGLE, 4096 entries); kernel objects from an unbundled code object loaded with hsa_code_object_reader; kernarg in the kernarg region; packets submitted by the host thread with a release store of the header and a doorbell write |
| HSA empty dispatch sustained: no barrier bit, one doorbell per 64 packets | 20 | 2.276 | 2.228 | 2.278 | 2.226 | us/packet | chrono (first packet write to last completion signal) | N=10000 empty kernels (1 WG x 256); own AQL queue (HSA_QUEUE_TYPE_SINGLE, 4096 entries); kernel objects from an unbundled code object loaded with hsa_code_object_reader; kernarg in the kernarg region; packets submitted by the host thread with a release store of the header and a doorbell write |
| HSA empty dispatch sustained: barrier bit on every packet, one doorbell per 64 packets | 20 | 2.552 | 2.548 | 2.560 | 2.546 | us/packet | chrono (first packet write to last completion signal) | N=10000 empty kernels (1 WG x 256); own AQL queue (HSA_QUEUE_TYPE_SINGLE, 4096 entries); kernel objects from an unbundled code object loaded with hsa_code_object_reader; kernarg in the kernarg region; packets submitted by the host thread with a release store of the header and a doorbell write |
| HSA empty dispatch sustained: barrier bit on every packet, doorbell per packet, SYSTEM scope fences | 20 | 2.924 | 2.924 | 2.937 | 2.923 | us/packet | chrono (first packet write to last completion signal) | N=10000 empty kernels (1 WG x 256); own AQL queue (HSA_QUEUE_TYPE_SINGLE, 4096 entries); kernel objects from an unbundled code object loaded with hsa_code_object_reader; kernarg in the kernarg region; packets submitted by the host thread with a release store of the header and a doorbell write |
| HSA empty dispatch sustained: barrier bit on every packet, doorbell per packet, NO fences (floor; unsafe for dependent data) | 20 | 1.635 | 1.631 | 1.648 | 1.629 | us/packet | chrono (first packet write to last completion signal) | N=10000 empty kernels (1 WG x 256); own AQL queue (HSA_QUEUE_TYPE_SINGLE, 4096 entries); kernel objects from an unbundled code object loaded with hsa_code_object_reader; kernarg in the kernarg region; packets submitted by the host thread with a release store of the header and a doorbell write |

**Section 7b**

| metric | n | median | p10 | p90 | min | unit | timer | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HSA single dispatch + completion-signal wait (per-run median) | 20 | 14.20 | 14.16 | 14.24 | 14.13 | us | chrono | each run: median of N=2000; completion signal is a default (interrupt-capable) signal waited with active polling; release fence SYSTEM, acquire AGENT |

**Section 7c**

| metric | n | median | p10 | p90 | min | unit | timer | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HSA chain of 400 tiny kernels, barrier bit ordering, doorbell per packet | 20 | 1,258 | 1,252 | 1,282 | 1,248 | us/chain | chrono (first packet write to last completion signal) | same kernel body as task 1c (8 WG x 256, out=in+1, 2048 floats, ping-pong); result verified = init+400; own AQL queue (HSA_QUEUE_TYPE_SINGLE, 4096 entries); kernel objects from an unbundled code object loaded with hsa_code_object_reader; kernarg in the kernarg region; packets submitted by the host thread with a release store of the header and a doorbell write |
| HSA chain of 400 tiny kernels, barrier bit ordering, per kernel | 20 | 3.146 | 3.131 | 3.205 | 3.121 | us/kernel | chrono / 400 | as above |
| HSA chain of 400 tiny kernels, barrier bit ordering, ONE doorbell at the end | 20 | 1,265 | 1,262 | 1,271 | 1,261 | us/chain | chrono (first packet write to last completion signal) | all 400 packets written before the single doorbell write; result verified; own AQL queue (HSA_QUEUE_TYPE_SINGLE, 4096 entries); kernel objects from an unbundled code object loaded with hsa_code_object_reader; kernarg in the kernarg region; packets submitted by the host thread with a release store of the header and a doorbell write |
| HSA chain of 400 tiny kernels, barrier bit, NO acquire/release fences between kernels (last one SYSTEM release) [RESULT WRONG: needs the fences] | 20 | 669.5 | 668.2 | 671.0 | 667.5 | us/chain | chrono (first packet write to last completion signal) | floor measurement; result WRONG without fences; own AQL queue (HSA_QUEUE_TYPE_SINGLE, 4096 entries); kernel objects from an unbundled code object loaded with hsa_code_object_reader; kernarg in the kernarg region; packets submitted by the host thread with a release store of the header and a doorbell write |

**Section 7d**

| metric | n | median | p10 | p90 | min | unit | timer | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HSA chain of 400 tiny kernels, per-kernel completion signal + barrier-AND packet, default (interrupt-capable) signals | 20 | 3,112 | 3,101 | 3,156 | 3,096 | us/chain | chrono (first packet write to last completion signal) | dispatch (no barrier bit, completion signal s_i) then barrier-AND(dep s_i, barrier bit) before the next dispatch: 799 packets per chain; result verified; own AQL queue (HSA_QUEUE_TYPE_SINGLE, 4096 entries); kernel objects from an unbundled code object loaded with hsa_code_object_reader; kernarg in the kernarg region; packets submitted by the host thread with a release store of the header and a doorbell write |
| HSA chain of 400 tiny kernels, per-kernel completion signal + barrier-AND packet, default (interrupt-capable) signals [per kernel] | 20 | 7.780 | 7.753 | 7.889 | 7.741 | us/kernel | chrono / 400 | as above |
| HSA chain of 400 tiny kernels, per-kernel completion signal + barrier-AND packet, AMD GPU-only signals | 20 | 2,955 | 2,952 | 2,979 | 2,951 | us/chain | chrono (first packet write to last completion signal) | dispatch (no barrier bit, completion signal s_i) then barrier-AND(dep s_i, barrier bit) before the next dispatch: 799 packets per chain; result verified; own AQL queue (HSA_QUEUE_TYPE_SINGLE, 4096 entries); kernel objects from an unbundled code object loaded with hsa_code_object_reader; kernarg in the kernarg region; packets submitted by the host thread with a release store of the header and a doorbell write |
| HSA chain of 400 tiny kernels, per-kernel completion signal + barrier-AND packet, AMD GPU-only signals [per kernel] | 20 | 7.389 | 7.380 | 7.446 | 7.378 | us/kernel | chrono / 400 | as above |

## Appendix B. Every record, `HSA_ENABLE_SDMA=0` run (`results_sdma0.json`, sections 5 and 6)

**Section 5**

| metric | n | median | p10 | p90 | min | unit | timer | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline: single empty kernel (60 WG x 256) | 200 | 8.561 | 7.560 | 8.720 | 7.520 | us | hipEvent | single launch, events around it; this is the floor for the 1.7 MB read numbers below |
| baseline: single empty kernel (60 WG x 256) | 200 | 23.36 | 21.46 | 24.60 | 20.66 | us | chrono (launch to sync return) | single launch |
| single read of 1.7 MB from VRAM, kernel span | 100 | 11.72 | 11.64 | 11.93 | 11.52 | us | hipEvent (launch+kernel) | 1,782,576 B read once from VRAM (L2/MALL may hold it from previous runs); grid 60x128 (tuned by median of 7) |
| single read of 1.7 MB from VRAM, in-kernel span | 100 | 2.640 | 2.600 | 2.640 | 2.600 | us | device wall_clock64 (min start to max end over WGs) | 1,782,576 B read once from VRAM (L2/MALL may hold it from previous runs); grid 60x128 (tuned by median of 7) |
| single read of 1.7 MB from VRAM, launch to sync | 100 | 25.37 | 24.74 | 26.27 | 24.39 | us | chrono | 1,782,576 B read once from VRAM (L2/MALL may hold it from previous runs); grid 60x128 (tuned by median of 7) |
| single read of hipHostMalloc(default) 1.7 MB, kernel span | 100 | 72.20 | 72.08 | 72.76 | 71.92 | us | hipEvent (launch+kernel) | single pass, sum verified; grid 120x128 (tuned by median of 7) |
| single read of hipHostMalloc(default) 1.7 MB, in-kernel span | 100 | 63.20 | 63.14 | 63.50 | 63.00 | us | device wall_clock64 (min start to max end over WGs) | single pass, sum verified; grid 120x128 (tuned by median of 7) |
| single read of hipHostMalloc(default) 1.7 MB, launch to sync | 100 | 87.52 | 86.07 | 95.88 | 85.27 | us | chrono | single pass, sum verified; grid 120x128 (tuned by median of 7) |
| single read of hipHostMalloc(default) 1.7 MB, bandwidth | 100 | 24.69 | 24.50 | 24.73 | 18.52 | GB/s (1e9 B/s) | hipEvent | single pass, sum verified; grid 120x128 (tuned by median of 7) |
| single read of hipHostMalloc(default) 1.7 MB, bandwidth | 100 | 28.21 | 28.07 | 28.23 | 23.81 | GB/s (1e9 B/s) | device wall_clock64 in-kernel span | single pass, sum verified; grid 120x128 (tuned by median of 7) |
| sustained re-read of hipHostMalloc(default) 1.7 MB (200 passes in one kernel) | 20 | 25.48 | 25.32 | 25.55 | 25.21 | GB/s (1e9 B/s) | hipEvent | best config blocks=480 threads=512 U=4 nontemporal=0; whether the GPU caches host memory between passes depends on the memory type |
| single read of hipHostMalloc(default) 256 MiB, kernel span | 20 | 9,324 | 9,322 | 9,328 | 9,322 | us | hipEvent (launch+kernel) | single pass, sum verified; grid 15x128 (tuned by median of 7) |
| single read of hipHostMalloc(default) 256 MiB, in-kernel span | 20 | 9,315 | 9,314 | 9,319 | 9,313 | us | device wall_clock64 (min start to max end over WGs) | single pass, sum verified; grid 15x128 (tuned by median of 7) |
| single read of hipHostMalloc(default) 256 MiB, launch to sync | 20 | 9,345 | 9,341 | 9,356 | 9,339 | us | chrono | single pass, sum verified; grid 15x128 (tuned by median of 7) |
| single read of hipHostMalloc(default) 256 MiB, bandwidth | 20 | 28.79 | 28.78 | 28.79 | 28.71 | GB/s (1e9 B/s) | hipEvent | single pass, sum verified; grid 15x128 (tuned by median of 7) |
| single read of hipHostMalloc(default) 256 MiB, bandwidth | 20 | 28.82 | 28.81 | 28.82 | 28.74 | GB/s (1e9 B/s) | device wall_clock64 in-kernel span | single pass, sum verified; grid 15x128 (tuned by median of 7) |
| kernel read bandwidth from hipHostMalloc(default) 256 MiB, generic read kernel (tuned) | 20 | 28.76 | 28.51 | 28.76 | 28.31 | GB/s (1e9 B/s) | hipEvent | best config blocks=60 threads=256 U=1 nontemporal=0 (grid sweep: 63 configs) |
| single read of hipHostMalloc(NonCoherent) 1.7 MB, kernel span | 100 | 71.76 | 71.64 | 71.96 | 71.52 | us | hipEvent (launch+kernel) | single pass, sum verified; grid 15x128 (tuned by median of 7) |
| single read of hipHostMalloc(NonCoherent) 1.7 MB, in-kernel span | 100 | 63.09 | 63.04 | 63.14 | 62.93 | us | device wall_clock64 (min start to max end over WGs) | single pass, sum verified; grid 15x128 (tuned by median of 7) |
| single read of hipHostMalloc(NonCoherent) 1.7 MB, launch to sync | 100 | 85.78 | 85.09 | 86.52 | 84.72 | us | chrono | single pass, sum verified; grid 15x128 (tuned by median of 7) |
| single read of hipHostMalloc(NonCoherent) 1.7 MB, bandwidth | 100 | 24.84 | 24.77 | 24.88 | 24.66 | GB/s (1e9 B/s) | hipEvent | single pass, sum verified; grid 15x128 (tuned by median of 7) |
| single read of hipHostMalloc(NonCoherent) 1.7 MB, bandwidth | 100 | 28.25 | 28.23 | 28.28 | 28.13 | GB/s (1e9 B/s) | device wall_clock64 in-kernel span | single pass, sum verified; grid 15x128 (tuned by median of 7) |
| sustained re-read of hipHostMalloc(NonCoherent) 1.7 MB (200 passes in one kernel) | 20 | 1,557 | 1,549 | 1,591 | 1,535 | GB/s (1e9 B/s) | hipEvent | best config blocks=60 threads=1024 U=2 nontemporal=0; whether the GPU caches host memory between passes depends on the memory type |
| single read of hipHostMalloc(NonCoherent) 256 MiB, kernel span | 20 | 9,327 | 9,326 | 9,348 | 9,325 | us | hipEvent (launch+kernel) | single pass, sum verified; grid 15x128 (tuned by median of 7) |
| single read of hipHostMalloc(NonCoherent) 256 MiB, in-kernel span | 20 | 9,318 | 9,317 | 9,331 | 9,316 | us | device wall_clock64 (min start to max end over WGs) | single pass, sum verified; grid 15x128 (tuned by median of 7) |
| single read of hipHostMalloc(NonCoherent) 256 MiB, launch to sync | 20 | 9,351 | 9,347 | 9,395 | 9,343 | us | chrono | single pass, sum verified; grid 15x128 (tuned by median of 7) |
| single read of hipHostMalloc(NonCoherent) 256 MiB, bandwidth | 20 | 28.78 | 28.72 | 28.78 | 28.50 | GB/s (1e9 B/s) | hipEvent | single pass, sum verified; grid 15x128 (tuned by median of 7) |
| single read of hipHostMalloc(NonCoherent) 256 MiB, bandwidth | 20 | 28.81 | 28.77 | 28.81 | 28.52 | GB/s (1e9 B/s) | device wall_clock64 in-kernel span | single pass, sum verified; grid 15x128 (tuned by median of 7) |
| kernel read bandwidth from hipHostMalloc(NonCoherent) 256 MiB, generic read kernel (tuned) | 20 | 28.75 | 28.44 | 28.75 | 28.31 | GB/s (1e9 B/s) | hipEvent | best config blocks=120 threads=256 U=1 nontemporal=0 (grid sweep: 63 configs) |
| single read of malloc+hipHostRegister(Mapped) 1.7 MB, kernel span | 100 | 72.16 | 72.00 | 72.44 | 71.88 | us | hipEvent (launch+kernel) | single pass, sum verified; grid 30x128 (tuned by median of 7) |
| single read of malloc+hipHostRegister(Mapped) 1.7 MB, in-kernel span | 100 | 63.20 | 63.15 | 63.32 | 63.04 | us | device wall_clock64 (min start to max end over WGs) | single pass, sum verified; grid 30x128 (tuned by median of 7) |
| single read of malloc+hipHostRegister(Mapped) 1.7 MB, launch to sync | 100 | 86.10 | 85.40 | 94.57 | 84.95 | us | chrono | single pass, sum verified; grid 30x128 (tuned by median of 7) |
| single read of malloc+hipHostRegister(Mapped) 1.7 MB, bandwidth | 100 | 24.70 | 24.61 | 24.76 | 18.76 | GB/s (1e9 B/s) | hipEvent | single pass, sum verified; grid 30x128 (tuned by median of 7) |
| single read of malloc+hipHostRegister(Mapped) 1.7 MB, bandwidth | 100 | 28.21 | 28.15 | 28.23 | 28.08 | GB/s (1e9 B/s) | device wall_clock64 in-kernel span | single pass, sum verified; grid 30x128 (tuned by median of 7) |
| sustained re-read of malloc+hipHostRegister(Mapped) 1.7 MB (200 passes in one kernel) | 20 | 25.49 | 25.23 | 25.54 | 25.20 | GB/s (1e9 B/s) | hipEvent | best config blocks=240 threads=512 U=4 nontemporal=0; whether the GPU caches host memory between passes depends on the memory type |
| single read of malloc+hipHostRegister(Mapped) 256 MiB, kernel span | 20 | 9,327 | 9,326 | 9,400 | 9,326 | us | hipEvent (launch+kernel) | single pass, sum verified; grid 15x128 (tuned by median of 7) |
| single read of malloc+hipHostRegister(Mapped) 256 MiB, in-kernel span | 20 | 9,318 | 9,317 | 9,391 | 9,317 | us | device wall_clock64 (min start to max end over WGs) | single pass, sum verified; grid 15x128 (tuned by median of 7) |
| single read of malloc+hipHostRegister(Mapped) 256 MiB, launch to sync | 20 | 9,350 | 9,345 | 9,430 | 9,343 | us | chrono | single pass, sum verified; grid 15x128 (tuned by median of 7) |
| single read of malloc+hipHostRegister(Mapped) 256 MiB, bandwidth | 20 | 28.78 | 28.56 | 28.78 | 28.33 | GB/s (1e9 B/s) | hipEvent | single pass, sum verified; grid 15x128 (tuned by median of 7) |
| single read of malloc+hipHostRegister(Mapped) 256 MiB, bandwidth | 20 | 28.81 | 28.58 | 28.81 | 28.35 | GB/s (1e9 B/s) | device wall_clock64 in-kernel span | single pass, sum verified; grid 15x128 (tuned by median of 7) |
| kernel read bandwidth from malloc+hipHostRegister(Mapped) 256 MiB, generic read kernel (tuned) | 20 | 28.75 | 28.43 | 28.75 | 28.32 | GB/s (1e9 B/s) | hipEvent | best config blocks=60 threads=512 U=1 nontemporal=0 (grid sweep: 63 configs) |
| hipMemcpyAsync H2D 1,782,579 B from pinned, single | 200 | 86.90 | 83.51 | 88.49 | 81.36 | us | hipEvent (around the copy) | doctor measured 73.1 us for this size |
| hipMemcpyAsync H2D 1,782,579 B from pinned, single | 200 | 103.7 | 99.82 | 111.6 | 96.90 | us | chrono (call to sync return) | doctor measured 73.1 us for this size |
| hipMemcpyAsync H2D 1,782,579 B, sustained back to back | 20 | 81.75 | 81.60 | 82.89 | 81.51 | us/copy | hipEvent | 100 copies queued, total/100 |
| hipMemcpyAsync H2D 1,782,579 B, sustained back to back | 20 | 82.02 | 81.88 | 83.19 | 81.83 | us/copy | chrono | 100 copies queued, total/100 |
| hipMemcpyAsync H2D 256 MiB from pinned | 20 | 28.71 | 28.45 | 28.72 | 28.27 | GB/s (1e9 B/s) | hipEvent | doctor measured 28.4 GB/s |
| H2D copy of 1.7 MB + kernel read from VRAM (one stream) | 100 | 90.38 | 89.40 | 95.28 | 88.64 | us | hipEvent (before copy to after kernel) | the copy-then-compute path for one expert; kernel grid 60x128 |
| kernel reads the 1.7 MB directly from pinned host memory | 100 | 72.48 | 72.32 | 72.76 | 72.28 | us | hipEvent (launch+kernel) | zero-copy path for one expert; same grid |
| dependent-load latency, VRAM | 20 | 184.7 | 178.5 | 188.8 | 178.0 | ns/hop | device wall_clock64 / hops | 4096 nodes one cycle, 64 KiB apart over 256 MiB, 1 thread; includes TLB misses |
| dependent-load latency, hipHostMalloc(default) | 20 | 862.9 | 859.1 | 873.5 | 855.8 | ns/hop | device wall_clock64 / hops | 4096 nodes one cycle, 64 KiB apart over 256 MiB, 1 thread; includes TLB misses |
| dependent-load latency, hipHostMalloc(NonCoherent) | 20 | 864.1 | 859.4 | 870.7 | 859.0 | ns/hop | device wall_clock64 / hops | 4096 nodes one cycle, 64 KiB apart over 256 MiB, 1 thread; includes TLB misses |
| dependent-load latency, malloc+hipHostRegister(Mapped) | 20 | 862.5 | 859.1 | 873.7 | 856.5 | ns/hop | device wall_clock64 / hops | 4096 nodes one cycle, 64 KiB apart over 256 MiB, 1 thread; includes TLB misses |

**Section 6**

| metric | n | median | p10 | p90 | min | unit | timer | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| read kernel alone | 20 | 152.9 | 151.4 | 154.1 | 150.4 | ms | hipEvent | kernel: streaming read of 4 GiB VRAM, 21 back-to-back single-pass launches, blocks=1920 threads=512 U=4 nontemporal=0 on stream A; copies: hipMemcpyAsync H2D 1,782,579 B pinned->VRAM on stream B in batches of 20 (issue+sync); HSA_ENABLE_SDMA=0; concurrent copy figures only use batches fully inside the kernel's run |
| read kernel while copies run on stream B | 20 | 155.4 | 155.3 | 155.8 | 155.2 | ms | hipEvent | kernel: streaming read of 4 GiB VRAM, 21 back-to-back single-pass launches, blocks=1920 threads=512 U=4 nontemporal=0 on stream A; copies: hipMemcpyAsync H2D 1,782,579 B pinned->VRAM on stream B in batches of 20 (issue+sync); HSA_ENABLE_SDMA=0; concurrent copy figures only use batches fully inside the kernel's run |
| read kernel slowdown (concurrent / alone) | 20 | 1.017 | 1.010 | 1.026 | 1.006 | ratio | hipEvent | kernel: streaming read of 4 GiB VRAM, 21 back-to-back single-pass launches, blocks=1920 threads=512 U=4 nontemporal=0 on stream A; copies: hipMemcpyAsync H2D 1,782,579 B pinned->VRAM on stream B in batches of 20 (issue+sync); HSA_ENABLE_SDMA=0; concurrent copy figures only use batches fully inside the kernel's run |
| H2D copy alone (median of 30 batches/run) | 20 | 86.61 | 85.16 | 87.65 | 84.46 | us/copy | chrono (issue+sync per batch)/20 | kernel: streaming read of 4 GiB VRAM, 21 back-to-back single-pass launches, blocks=1920 threads=512 U=4 nontemporal=0 on stream A; copies: hipMemcpyAsync H2D 1,782,579 B pinned->VRAM on stream B in batches of 20 (issue+sync); HSA_ENABLE_SDMA=0; concurrent copy figures only use batches fully inside the kernel's run |
| H2D copy during the kernel (median of batches fully inside) | 20 | 266.0 | 255.5 | 271.3 | 244.7 | us/copy | chrono (issue+sync per batch)/20 | kernel: streaming read of 4 GiB VRAM, 21 back-to-back single-pass launches, blocks=1920 threads=512 U=4 nontemporal=0 on stream A; copies: hipMemcpyAsync H2D 1,782,579 B pinned->VRAM on stream B in batches of 20 (issue+sync); HSA_ENABLE_SDMA=0; concurrent copy figures only use batches fully inside the kernel's run |
| H2D copy slowdown (concurrent / alone) | 20 | 3.053 | 2.929 | 3.174 | 2.823 | ratio | chrono | kernel: streaming read of 4 GiB VRAM, 21 back-to-back single-pass launches, blocks=1920 threads=512 U=4 nontemporal=0 on stream A; copies: hipMemcpyAsync H2D 1,782,579 B pinned->VRAM on stream B in batches of 20 (issue+sync); HSA_ENABLE_SDMA=0; concurrent copy figures only use batches fully inside the kernel's run |
| H2D copy rate alone | 20 | 20.58 | 20.34 | 20.93 | 20.29 | GB/s (1e9 B/s) | chrono | kernel: streaming read of 4 GiB VRAM, 21 back-to-back single-pass launches, blocks=1920 threads=512 U=4 nontemporal=0 on stream A; copies: hipMemcpyAsync H2D 1,782,579 B pinned->VRAM on stream B in batches of 20 (issue+sync); HSA_ENABLE_SDMA=0; concurrent copy figures only use batches fully inside the kernel's run |
| H2D copy rate during the kernel | 20 | 6.702 | 6.571 | 6.976 | 6.445 | GB/s (1e9 B/s) | chrono | kernel: streaming read of 4 GiB VRAM, 21 back-to-back single-pass launches, blocks=1920 threads=512 U=4 nontemporal=0 on stream A; copies: hipMemcpyAsync H2D 1,782,579 B pinned->VRAM on stream B in batches of 20 (issue+sync); HSA_ENABLE_SDMA=0; concurrent copy figures only use batches fully inside the kernel's run |
| copies completed inside the kernel window per run | 20 | 580.0 | 560.0 | 600.0 | 560.0 | copies | count | kernel: streaming read of 4 GiB VRAM, 21 back-to-back single-pass launches, blocks=1920 threads=512 U=4 nontemporal=0 on stream A; copies: hipMemcpyAsync H2D 1,782,579 B pinned->VRAM on stream B in batches of 20 (issue+sync); HSA_ENABLE_SDMA=0; concurrent copy figures only use batches fully inside the kernel's run |

**Section 6b**

| metric | n | median | p10 | p90 | min | unit | timer | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| zero-copy kernel read of pinned host memory, alone | 20 | 28.70 | 28.65 | 28.74 | 28.64 | GB/s (1e9 B/s) | hipEvent | stream A: 10 back-to-back reads of 256 MiB pinned host memory by a kernel (blocks=3840 threads=256 U=4 nontemporal=0); stream B: H2D copies of 1,782,579 B pinned->VRAM in batches of 20; HSA_ENABLE_SDMA=0 |
| zero-copy kernel read of pinned host memory, while H2D copies run | 20 | 27.65 | 27.60 | 27.73 | 27.58 | GB/s (1e9 B/s) | hipEvent | stream A: 10 back-to-back reads of 256 MiB pinned host memory by a kernel (blocks=3840 threads=256 U=4 nontemporal=0); stream B: H2D copies of 1,782,579 B pinned->VRAM in batches of 20; HSA_ENABLE_SDMA=0 |
| H2D copy rate alone | 20 | 20.77 | 20.43 | 20.96 | 20.33 | GB/s (1e9 B/s) | chrono (issue+sync per batch) | stream A: 10 back-to-back reads of 256 MiB pinned host memory by a kernel (blocks=3840 threads=256 U=4 nontemporal=0); stream B: H2D copies of 1,782,579 B pinned->VRAM in batches of 20; HSA_ENABLE_SDMA=0 |
| H2D copy rate while the zero-copy kernel runs | 20 | 0.8875 | 0.8654 | 0.9105 | 0.8640 | GB/s (1e9 B/s) | chrono (issue+sync per batch) | stream A: 10 back-to-back reads of 256 MiB pinned host memory by a kernel (blocks=3840 threads=256 U=4 nontemporal=0); stream B: H2D copies of 1,782,579 B pinned->VRAM in batches of 20; HSA_ENABLE_SDMA=0 |
| sum of both rates when run together (PCIe total) | 20 | 28.53 | 28.49 | 28.64 | 28.47 | GB/s (1e9 B/s) | hipEvent + chrono | stream A: 10 back-to-back reads of 256 MiB pinned host memory by a kernel (blocks=3840 threads=256 U=4 nontemporal=0); stream B: H2D copies of 1,782,579 B pinned->VRAM in batches of 20; HSA_ENABLE_SDMA=0 |

