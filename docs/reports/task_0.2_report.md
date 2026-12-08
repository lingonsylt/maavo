# Task 0.2 report — Linux bring-up of doctor (no measurements)

The native Linux build ran 69 tests directly. No GPU measurements were taken.

## Native Linux build, fixes and test results

### Presets and scripts
- `CMakePresets.json`: added native `linux-release` and `linux-debug`
  presets (generator "Unix Makefiles" because system ninja is missing;
  binaryDir `build/linux-release` / `build/linux-debug`). The old cross
  preset was renamed `linux-cross-release` and kept (toolchain file
  untouched). Windows presets untouched.
- `scripts/test.sh` rewritten as a real equivalent of `scripts/test.ps1`
  (preset argument, default `linux-release`; configure, build with 4
  parallel jobs, ctest; clear error if cmake is missing).
- **cmake is not installed, so the presets and test.sh are written but
  never executed; `ctest` could not be run.** This is reported, not
  worked around silently.

### Compile verification (executed)
All 19 non-Windows sources plus the test binary were compiled directly:
- gcc 16.2.1 and clang 23.1.5, `-std=c++20 -O2 -Wall -Wextra -Wpedantic`:
  **zero errors, zero warnings**.
- Test binary: **69 tests ran, 0 failed** (includes the 4 new
  real-capture parser tests from Step 4). Re-run after the final edits of
  this task: 69 ran, 0 failed (gcc).
- Schema validation: `maavo_tests --validate-schema-doctor doctor
  docs/machine_profile.schema.json` → exit 0, "validates against the
  schema".

### Linux code fixed (compile/logic, not architecture)
- `src/core/parsers.cpp` — `parse_rocm_smi_vram`: real rocm-smi has no
  "VRAM Total Available" line; the total now falls back to "VRAM Total
  Memory (B)" (the available-line keeps priority when present, so the
  synthetic fixture semantics are unchanged). Also fixed a last-wins bug:
  with two GPUs the iGPU lines would overwrite the dGPU lines; now the
  first GPU's lines win.
- `src/platform/linux/linux_platform.cpp` — `gpu_sys_info`: was reading
  `/sys/class/drm/cardN/status`, which does not exist (status is per
  connector, `cardN-<conn>/status`). Now scans connector entries; any
  connected connector ⇒ display attached.
- One compile error introduced and fixed during this work (typo in the
  connector scan); final state compiles clean under both compilers.

### GPU selection
`gpu_sys_info()` picks `card0` first, which on this machine is the **iGPU**.
Consequences visible in the dry-run JSON: `measurement_quality.gpu` shows
the iGPU's numbers (22.0 MiB used, 0 % busy) instead of the dGPU's, and
`gpu/display_driven` says "no" because card0's connectors are all
disconnected while card1 has connected outputs. Candidate selection criteria include
VRAM capacity and display status.

## Linux parser fixtures

The examples under `tests/fixtures/linux_real/` retain parser-relevant fields. The mount paths and shell process are examples, GPU identifiers are cleared and workload values must not be used for benchmarking.

Differences between reality and the synthetic fixtures:
1. **rocm-smi VRAM output**: real output has no "VRAM Total Available" line
   (only "VRAM Total Memory (B)" and "VRAM Used"). → parser bug found and
   fixed (see above); new real-capture test asserts total = 17163091968.
2. **Multi-GPU rocm-smi**: real output lists two GPUs; the old parser's
   last-wins behavior would pick the iGPU. Fixed (first GPU wins).
3. **drm status path**: `/sys/class/drm/cardN/status` does not exist; only
   per-connector `cardN-<conn>/status`. → platform bug found and fixed.
4. **rocminfo**: fails without /dev/kfd ("Unable to open /dev/kfd
   read-write: No such file or directory"); captured as
   `rocminfo_unavailable`. Parser reports the failure honestly.
5. **dmidecode**: fails without root (exit 1); captured as
   `dmidecode_memory_unavailable`; parser reports "unavailable".
6. **lspci -vv**: unprivileged gives "Capabilities: <access denied>" — no
   LnkCap/LnkSta. The plain `lspci` capture works and was parsed.
7. **NVMe link files**: no current_link_speed/current_link_width sysfs
   files for nvme0n1; captured as `nvme_link_unavailable`; doctor reports
   "unavailable: PCIe link speed not exposed to user-mode probes".
8. **amdgpu version file**: `/sys/module/amdgpu/version` absent; doctor
   reports "unavailable" with reason.
9. **card1 power1_cap**: absent; power limit reported "not exposed".
10. **os-release**: CachyOS-specific fields (ID=cachyos, VERSION_ID etc.)
    differ from the synthetic fixture; parser handles it (test added).
11. **cpuinfo/lscpu**: real Zen 4 output has flag ordering and
    microcode/flags lines the synthetic fixture lacks; parsers handle it
    (tests added). Note `avx512_vnni` present but `avx_vnni` (VEX) absent.

Parser tests added against real captures (in `tests/test_parsers.cpp`):
`parse_real_capture_cpuinfo_and_meminfo`,
`parse_real_capture_lscpu_and_uname`, `parse_real_capture_lspci`,
`parse_real_capture_rocm_smi_and_failures`. All pass.

## 5. HIP runtime loading and kernel toolchain

### dlopen/dlsym probe (permitted calls only)
Probe binary compiled from /tmp (not part of the repo) against both
`libamdhip64.so` copies:

| Library | hipRuntimeGetVersion | hipGetDeviceCount |
| --- | --- | --- |
| SDK `.../_rocm_sdk_core/lib/libamdhip64.so.7` | rc=0, version **71399004** (HIP 7.13.99004) | **rc=100, count=0** |
| `~/.unsloth/llama.cpp/build/bin/libamdhip64.so` | rc=0, version **71826473** (HIP 7.18.26473) | **rc=100, count=0** |

- Symbol resolution: **20/20** — the 1 required symbol (hipGetDeviceCount)
  plus all **19** optional symbols the task expected — resolved via dlsym
  in both libraries. (Task said "19 expected symbols"; the repo's loader
  checks 1 required + 19 optional = 20 total; both numbers reported.)
- `hipGetDeviceCount` returned **rc=100** (hipErrorApiFailureBase per the
  repo's own error-name table) with count 0: there is no `/dev/kfd` in the
  agent's sandbox, so no HIP device can be enumerated. Expected here; no
  warnings or hangs; stderr was empty.
- `hipDeviceGetName`/`hipDeviceGetAttribute` were not called (no device).
- VRAM was read from sysfs only (see §4), never via HIP.
- The platform loader tries `libamdhip64.so` then `libamdhip64.so.6`; a
  system ROCm install provides the plain `.so` name. With
  LD_LIBRARY_PATH pointed at the unsloth build dir the plain name resolves.
  Without it, doctor dry-run reports rocm_hip_version "unavailable: HIP
  runtime not found (libamdhip64 could not be loaded)" — honest, code
  unchanged.

### gfx1101 kernel compile check (Step 7) — COMPILE ONLY, never executed
- New files: `tests/hip_compile_check/vector_add.cpp` (trivial vector-add
  kernel + host launcher) and `tests/hip_compile_check/verify_gfx1101.cmake`.
- Exact command that worked:

```
~/.cache/uv/archive-v0/d3kqz0KkU9fEsicW/_rocm_sdk_core/bin/hipcc \
    --offload-arch=gfx1101 -c tests/hip_compile_check/vector_add.cpp \
    -o /tmp/vector_add.o
```

  Exit 0, no warnings, object 16864 bytes.
- hipcc version: HIP 7.13.99004-3309c6114a, AMD clang 23.0.0git.
- Verification (llvm-readelf 23.x from the same SDK): the object's
  `.hip_fatbin` section is a clang offload bundle; its embedded ELF reports
  **Machine: EM_AMDGPU, Flags: 0x46, gfx1101**, and the bundle entry names
  the triple `hipv4-amdgcn-amd-amdhsa--gfx1101`. A gfx1101 code object was
  produced. The object exists only as `/tmp/vector_add.o` (not in the
  repo); **it was never executed and never linked into a runnable
  program.**
- CMake wiring: optional target `hip_compile_check` in `CMakeLists.txt`,
  gated by `option(MAAVO_HIP_COMPILE_CHECK ... OFF)` — **not part of the
  default build**. It compiles the kernel with hipcc and runs
  `verify_gfx1101.cmake` (searches the object bytes for the gfx1101 entry).
  **[UNVERIFIED]** as a CMake target because cmake is not installed; the
  underlying hipcc compile and gfx1101 verification were executed by hand
  and verified (see above). If hipcc is ever missing system-wide, the
  pacman package is `rocm-hip-sdk` (user-level SDK already present here).

## 6. Plan section 3 facts: confirmed or contradicted

| Plan fact | Verdict from captures |
| --- | --- |
| GPU RX 7800 XT, Navi 32, RDNA3, **gfx1101** | **partly unconfirmed**: lspci shows Navi 32 [Radeon RX 7700 XT / 7800 XT] (1002:747e), consistent with the plan; but the gfx target itself is NOT confirmed — rocminfo fails (no /dev/kfd) and HIP enumerates 0 devices in the sandbox. Needs a real-mode doctor run or rocminfo on the host. |
| 60 CUs | **unconfirmed** (needs rocminfo/HIP). |
| 16 GB GDDR6 VRAM | **confirmed**: sysfs mem_info_vram_total = 17163091968 B (~16.0 GiB). |
| CPU Ryzen 5 7600X, 6C/12T, Zen 4 | **confirmed**: lscpu/cpuinfo. |
| AVX-512 including VNNI and BF16 | **confirmed**: avx512_bf16 and avx512_vnni flags present. (Note: `avx_vnni` VEX flag absent — irrelevant for Zen 4, which uses the AVX-512 VNNI encoding.) |
| 32 GB RAM | **confirmed**: MemTotal 31906736 kB (~30.4 GiB usable, standard for "32 GB"). |
| CachyOS Linux | **confirmed**: os-release. Kernel 7.3.7-2-cachyos (plan says pin kernel version — now known). |
| NVMe Samsung 990 Pro 2 TB | **confirmed**: sysfs model "Samsung SSD 990 PRO 2TB". Sequential/random speeds not measured (forbidden). |
| PCIe 4.0 x16 host link | **confirmed for the GPUs**: current and max link 16.0 GT/s (= PCIe 4.0), width 16/16 on both cards. NVMe link speed/width not readable here (no sysfs files; lspci -vv access denied). |
| Display on the GPU [OPEN] | **resolved for test system**: dGPU (card1) DP-1 + DP-2 connected; iGPU connectors all disconnected. |
| GPU ISA features (wave32, LDS, dot4, WMMA) | unconfirmed — needs a gfx1101 device probe (forbidden here). The compile check proves the toolchain emits gfx1101 code, nothing more. |

## 7. Everything still unverified

- `CMakePresets.json` (linux-release/linux-debug), `scripts/test.sh` and
  `ctest`: cmake not installed → written, never executed. (The equivalent
  direct build + 69-test run WAS executed and passes.)
- `doctor` in real mode: never run (forbidden while the model server runs).
  All real-mode runbook expectations (run time, peak RAM/disk use, verdict
  on an idle machine) remain unverified.
- Wrapper zip path: `zip` not installed, and the refusal path exits before
  zipping, so the zip naming/code path never executed. The wrapper's
  missing-binary path (exit 1) and refusal path (exit 2) WERE verified.
- `hip_compile_check` as a CMake target (cmake missing); the manual
  hipcc compile + gfx1101 verification were executed and pass.
- HIP device calls (hipDeviceGetName/GetAttribute): no device visible in
  the sandbox; unverified by necessity.
- gfx target, CU count, GPU ISA features: unconfirmed (§6).
- NVMe PCIe link speed/width: not readable without root/lspci privileges.
- Model server backend identification: inference only (§1).
- Windows path (Part B of the runbook): untouched, unverified.
- Runbook steps: A0 dry-run VERIFIED; A1 native build VERIFIED via direct
  g++ (preset path UNVERIFIED); A2 idle-check reads VERIFIED (idle-state
  appearance UNVERIFIED); A3 real run UNVERIFIED; A4 zip UNVERIFIED;
  A5 contaminated path VERIFIED, unknown path UNVERIFIED; all of Part B
  UNVERIFIED. Each is marked in `docs/RUNBOOK_doctor.md`.
