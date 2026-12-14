# Task 0.2c + 0.2d report: doctor fixes and new probes (Linux)

Status: built clean (0 warnings), 101 unit tests pass (ctest: unit_tests, schema_validation both pass).
Nothing was measured. No real-mode run, no GPU allocation or copy, no disk test was executed.

## Files changed
New core: src/core/{cpu_features,sysfs,gpu_info,io_policy,probe_logic}.{h,cpp}
New platform: src/platform/platform_ext.h, src/platform/linux/linux_platform_ext.cpp,
  src/platform/windows/windows_platform_ext.cpp (forced by the shared platform_ext.h interface; never compiled, Windows only)
Modified: src/core/{stats,parsers,hip_runtime,contention,fields}.{h,cpp}, src/tools/doctor/{main,measure,report}.*,
  config/doctor.json, CMakeLists.txt, scripts/run_doctor.sh, docs/RUNBOOK_doctor.md (Part A), docs/machine_profile.schema.json
Tests: new tests/fake_sysfs.h, test_gpu_info.cpp, test_io_policy.cpp, test_probe_logic.cpp, fixtures in tests/fixtures/linux_real/;
  edited test_parsers.cpp, test_contention.cpp, test_hip_missing.cpp

## Bugs fixed (0.2c)
1. GPU: all amdgpu cards enumerated, primary = most VRAM, `--gpu`, identity from KFD (gfx_target_version, simd_count/simd_per_cu, max engine clock), HIP cross-check, PCI-id-only identity tagged estimated, contention covers every GPU.
2. CPUID: correct bit positions, AVX-512 subsets, AVX2/FMA/F16C, XCR0 check; unit-tested against cpuid_leaves.txt / proc_cpuinfo.txt.
3. NVMe: scratch dir required, tmpfs/ramfs/network/unknown refused via statfs f_type, mountinfo fs type/options/backing device reported, random data, O_DIRECT with no buffered fallback.
4. HIP: `--hip-lib`, MAAVO_HIP_LIB, default names, config candidates; reports the loaded path/source/version or every path tried with the reason.
5. sysfs: NVMe link from the PCI device, GPU hwmon power, pp_dpm clocks, performance level, power profile, PCIe parent chain with upstream slot link.

## Improvements (0.2d)
6 shared stats helper (n/min/median/p90/p99/max/mean); 7 pinned-memory probe stepping and stop logic; 8 transfer sweep; 9 RAM bandwidth; 10 NVMe plausibility ("suspect: <reason>").

## Tests
101 run, 0 failed (maavo_tests); ctest 2/2 pass. New coverage for items 1, 2, 3, 6, 7 (stepping) and 10.

## Dry-run excerpts (doctor --dry-run, 2026-12-11; doctor_out/dryrun_task02c.json)
- target_tag_reason: match: primary GPU card1 (0000:03:00.0) gfx target 'gfx1101' from KFD topology (ok), 60 CUs, HIP name 'AMD Radeon RX 7800 XT' matches the RX 7800 XT / gfx1101 target
- target_tags: TARGET
- iGPU (not primary): gfx1036, 2 CUs, identity source KFD topology
- CPU: avx512_vnni yes, avx512_bf16 yes, avx_vnni no, avx512_usable yes (API:cpuid)

## Observations
- HIP multiProcessorCount reports 30, half the KFD CU count of 60; treated as WGP counting and worded as such in the report.
- The KFD `name` file is "ip discovery", so it is not used as a GPU name.
- The display read disconnected at dry-run time.
- Windows: src/platform/windows/windows_platform_ext.cpp was added only because the shared interface required it. It has not been compiled.

## Implemented but NEVER executed (UNVERIFIED)
- Pinned-memory probes (mlock, hipHostMalloc, hipHostRegister stepping) - only the stepping/stop logic is unit-tested
- Host<->GPU transfer sweep (hipMemcpyAsync with events)
- RAM bandwidth kernels (read/write/copy at 1, 2, 4, 6, 12 threads)
- NVMe I/O test (O_DIRECT, random data) and the live statfs/mountinfo refusal path against a real scratch dir
- The plausibility check on real numbers
- The direct-g++ build route in the RUNBOOK (the cmake build is the verified one)
No timings, bandwidths or latencies are claimed anywhere.
