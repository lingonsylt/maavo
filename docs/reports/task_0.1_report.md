# Task 0.1 Report — maavo repo skeleton + doctor

Status: complete. Build clean (MSVC /W4, zero warnings), ctest 2/2, 65/65 unit tests pass. Windows code built and unit-tested on a non-target Windows machine, never run on a target. Linux code written, not compiled.

## Toolchain
- Compiler: existing VS 2019 Build Tools (MSVC 14.29.30133, Windows SDK 10.0.19041.0) at C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools.
- Bundled tools used instead: CMake 3.20.21032501 and Ninja 1.10.2 that ship inside the Build Tools. scripts/env.ps1 sets up the environment from a fresh shell (verified).
- Deviation: the task asked for CMake 3.25+; only 3.20 is available offline. Presets use schema version 2 (the max 3.20 understands). All three presets exist (windows-release, windows-debug, linux-release cross).
- Linux cross build: unavailable (no Zig, no network). cmake/toolchain-linux.cmake and scripts/test.sh are written but the Linux code has never been compiled anywhere and no Linux binary was produced.

## Probe limitations

| Field(s) | Reason |
|---|---|
| GPU contention: vram_used, utilization; whole gpu section; display-driven sysfs probes (×5) | "GPU sysfs/driver queries not implemented on Windows; use rocm-smi or nvidia-smi output instead" — by design; the Windows platform layer has no GPU driver queries, and no AMD GPU exists here |
| ROCm/HIP version, all HIP paths | "HIP runtime not found (libamdhip64 could not be loaded)" — runtime LoadLibrary/dlopen failure handled gracefully, no build-time HIP dependency |
| AVX-VNNI flag | "AVX-VNNI (VEX) CPUID bit position could not be verified offline" — deliberately not guessed |
| RAM modules (3 fields) | "CIM fallback failed: exit code 1; first output line: Get-CimInstance : Access denied" — the sandbox WMI block you warned about; GlobalMemoryStatusEx total/available still work |
| RAM channel count | "channel count not exposed; module details unavailable" (follows from CIM block) |
| memlock limit | "not applicable on Windows: no memlock rlimit; VirtualLock is governed by the working-set quota" |
| NVMe model, PCIe link speed ×2 | "Get-PhysicalDisk failed: exit code 1; first output line: Get-PhysicalDisk : Exception calling "MoveNext"…: "Access denied"" — sandbox-blocked here; may work for a non-admin user on a real target (unverified) |

Plus 23 fields reading "not measured: dry run" in the dry-run JSON, as designed. No field is fabricated or rounded; CIM errors now surface honestly (exit code + first output line) instead of exiting 0.

## Verification gaps

- All Linux code paths (src/platform/linux/linux_platform.cpp, ~25.5 KB): written, never compiled, never run. scripts/test.sh is a placeholder.
- All HIP calls: no AMD GPU or ROCm here; only the missing-library failure path is tested (test_hip_missing expects exactly 19 missing symbols, clean "unavailable", no crash).
- All runbook steps: docs/RUNBOOK_doctor.md, scripts/run_doctor.ps1, scripts/run_doctor.sh — unverified; every step that could not be checked is marked [UNVERIFIED] in the runbook.
- AVX-VNNI CPUID bit mapping (offline, unverifiable).
- Memory TypeDetail mapping beyond DDR4/Other/Unknown; HIP attribute enum values; Windows hybrid P/E labelling via leaf 0x1A (in the Windows test the code path runs but reports "no hybrid asymmetry detected / core type code 0 x12" — the leaf-0x1A branch itself is unexercised).
- lspci parser: fixture-tested only (synthetic fixtures).
- NVMe direct-I/O and Get-PhysicalDisk/Win32_PhysicalMemory on real target hardware — blocked by sandbox here.
- The profile ID changed after the CPU model string changed. Compare hardware fields when comparing builds.
- Any real measurement on target hardware, by definition.
