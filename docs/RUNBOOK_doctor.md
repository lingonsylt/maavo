# Hardware diagnostics with `doctor`

`doctor` is a small read-only measurement tool. It profiles the machine
(CPU, GPU, RAM, NVMe, power/clocks), checks that nothing else is using the
machine (the "contention check"), and writes a JSON file plus a readable
summary. The reviewer uses the result to plan the next build steps.

Verification labels describe the Linux tests from 2026-12-08 unless otherwise stated.

What you need:
- The maavo repository (this folder, `maavo/`).
- A Linux host with RX 7800 XT for the tested configuration. The Windows 11 procedure is experimental.
- The AI server (llama.cpp / ollama / anything GPU-hungry) STOPPED on
  whichever machine you are about to measure — real measurement runs only.

The Linux tests used CMake 4.5.1, Ninja, zip 3.0, GCC 16.2.1, Clang 23.1.5 and Make 4.4.1. On CachyOS, install any missing build tools before proceeding.

```bash
sudo pacman -S cmake ninja zip
```

---

## Part A. Linux

### A0. Dry run (safe while the AI server is running) — [VERIFIED] 2026-12-08, re-run 2026-12-11

Since task 0.2c a dry run also reads the sysfs/KFD identity of every GPU,
so it reports the primary GPU (`gpu.primary_gpu`), gfx target, CU count and
the TARGET/NONTARGET tag. It calls only the permitted HIP functions
(`hipGetDeviceCount`, `hipDeviceGetName`, `hipDeviceGetAttribute`,
`hipRuntimeGetVersion`) when the library loads. Add `--scratch-dir <dir>` to
see the filesystem policy applied to that directory without writing to it.


A dry run takes no measurements (no disk test, no memory probe, no GPU
allocation). Every field is a real value, `unavailable: <reason>`, or
`not measured: dry run`. It is the way to check the build and the plumbing
on a busy machine.

```bash
./scripts/run_doctor.sh --dry-run
```

Expected on a busy machine: doctor prints the contention verdict
(`contaminated`), refuses because of `--require-clean`, and exits 2.
That refusal is correct behaviour, not an error.
**[VERIFIED]** 2026-12-08 with the rewritten wrapper (exit 2, refusal
message printed).

To exercise the full result plumbing (JSON + summary + raw dir + zip) on a
busy machine without measurements, use test mode:

```bash
./scripts/run_doctor.sh --test
```

This is a dry run WITHOUT `--require-clean`. It must end with a
`ZIP contents:` listing and `RESULT ZIP: .../doctor_out/maavo_profile_<id>.zip`.
**[VERIFIED]** 2026-12-08 (exit 0; JSON, summary, raw dir with
`dry_run_note.txt` and the zip all present and listed). An existing zip is
never overwritten: the wrapper refuses (exit 1) until you remove it.

Direct invocation (no wrapper):

```bash
./build/linux-release/doctor --dry-run --json doctor_out/dryrun.json --save-raw doctor_out/dryrun_raw
```

Expected: exit 0, a JSON profile with verdict `contaminated` on a busy
machine, plus machine-readable lines `RESULT_JSON=`, `RESULT_SUMMARY=`,
`RESULT_RAW=` with absolute paths.
**[VERIFIED]** 2026-12-08 (also with an absolute `--save-raw` path).

### A1. Build doctor natively

Use CMake, Ninja or Make, and GCC.

```bash
cd maavo
cmake --preset linux-release
cmake --build build/linux-release
```

You should end up with `build/linux-release/doctor`.
**[VERIFIED]** 2026-12-08 (cmake 4.5.1 + ninja, warning-free build with
gcc 16.2.1 and clang 23.1.5).

If cmake is unavailable, a direct build with g++ works and was verified:

```bash
mkdir -p build-native
g++ -std=c++20 -O2 -Wall -Wextra -Wpedantic -Isrc \
    src/core/*.cpp src/platform/linux/linux_platform.cpp \
    src/platform/linux/linux_platform_ext.cpp \
    src/tools/doctor/*.cpp -o build-native/doctor -ldl -lpthread
```

**[VERIFIED]** 2026-12-08 for the older source list; the `-Isrc` flag and the
`linux_platform_ext.cpp` file were added in task 0.2c and are **[UNVERIFIED]**
for this direct-g++ route (the cmake build is the verified one).

Unit tests:

```bash
./scripts/test.sh            # = cmake --preset linux-release + build + ctest
```

ctest reports 2/2 passed (`unit_tests`, `schema_validation`; the unit test
binary runs all individual parser/profile cases).
**[VERIFIED]** 2026-12-08. The same tests also pass under a direct g++
build and with clang 23.1.5 (task 0.2).

Optional kernel toolchain check (compile-only, never runs anything on the
GPU):

```bash
cmake --preset linux-release -DMAAVO_HIP_COMPILE_CHECK=ON
cmake --build build/linux-release --target hip_compile_check
```

**[UNVERIFIED]** as a CMake target (the optional target has not been
configured/built yet); the underlying `hipcc --offload-arch=gfx1101`
compile and gfx1101 verification were run by hand in task 0.2 and verified.

### A2. Stop the AI server and confirm the GPU is idle — [VERIFIED] (reads only)

Stop your AI server / any agent that uses the GPU. Then confirm the GPU is
idle:

```bash
rocm-smi
```

Expect: GPU use around 0 %, VRAM used close to 0 MiB, no processes listed.
If `rocm-smi` is missing, use sysfs instead:

```bash
cat /sys/class/drm/card*/device/mem_info_vram_used
cat /sys/class/drm/card*/device/gpu_busy_percent
```

Check card numbering on your system. These reads worked on 2026-12-08.

`doctor` repeats this check itself and REFUSES to measure (`--require-clean`)
if the machine is not idle. The refusal path was verified on 2026-12-08
(exit 2, "measurement quality is 'contaminated'"). **[VERIFIED]**

### A3. Run doctor (real mode) — [UNVERIFIED]

Only with the AI server STOPPED (task 0.2c/0.2d changed what real mode
does; none of it has been run). The scratch directory is now REQUIRED: it
must be on the NVMe drive, and doctor refuses tmpfs/ramfs and network
filesystems. If your home directory is on the NVMe drive, you can use the following command.

```bash
./scripts/run_doctor.sh --hip-lib ~/.unsloth/llama.cpp/build/bin/libamdhip64.so \
                        "$HOME/maavo_scratch"
```

The HIP runtime search order is
`--hip-lib`, then env `MAAVO_HIP_LIB`, then `libamdhip64.so` /
`libamdhip64.so.7` on the loader path, then the paths in
`config/doctor.json` (`hip.candidate_paths.linux`, tilde allowed; it lists
the unsloth build and the uv ROCm SDK). The first two are strict: if the
path you pass does not load, doctor reports why and does not substitute
another library. The profile (`os.hip_library`) states which library was
loaded, from which source, and every path tried with the loader's reason.

`--gpu <cardN|PCI BDF>` overrides the automatic choice of the primary GPU
(the amdgpu card with the most VRAM). Both
options are passed through by the wrapper.

Direct invocation:

```bash
./build/linux-release/doctor --require-clean \
    --hip-lib ~/.unsloth/llama.cpp/build/bin/libamdhip64.so \
    --scratch-dir "$HOME/maavo_scratch"
```

What real mode runs (all **implemented but never executed**):

- RAM bandwidth: read, write and copy kernels at 1, 2, 4, 6 and 12 threads,
  array size min(1 GiB, MemAvailable/4) (two arrays for copy), 1 warm-up
  and 7 timed runs per point.
- Pinned-memory probes: mlock, `hipHostMalloc` and `hipHostRegister` at
  1 MiB doubling to 1 GiB, then 2, 3 ... 20 GiB; each step allocated, timed,
  released; stops at the first failure or before MemAvailable would fall
  below 3 GiB.
- Host to GPU transfers: 4 KiB, 64 KiB, 1,782,579 bytes, 16 MiB, 256 MiB,
  H2D and D2H, pinned and pageable, `hipMemcpyAsync` timed with events,
  3 warm-ups and 20 timed runs each.
- NVMe: up to 4 GiB of random (incompressible) data written and read with
  O_DIRECT (no buffered fallback), sequential 3 passes, 512 random 4 KiB
  reads, 64 expert-size reads; a plausibility line flags results above the
  PCIe link limit or a 4 KiB p50 below 20 us as "suspect".

Expected run time: unknown, never measured. Peak RAM: up to roughly 20 GB
during the pinned probes (released after every step, the 3 GB floor
applies); about 2 GiB for the RAM bandwidth arrays. Disk: up to 4 GiB in
the scratch directory, deleted afterwards. GPU: one 256 MiB allocation.
**[UNVERIFIED]** for the original dry-run validation.

### A4. Collect the result — [UNVERIFIED]

The wrapper reads doctor's machine-readable lines (`RESULT_JSON=`,
`RESULT_SUMMARY=`, `RESULT_RAW=`), checks every path exists, zips JSON +
summary + raw captures from inside the output directory, lists the zip
contents, and only then prints `RESULT ZIP: .../doctor_out/maavo_profile_<id>.zip`.
Any failure exits non-zero with a clear message; an existing zip is never
overwritten. Copy that zip and give it to the reviewer.

The zip plumbing (naming by profile id, contents listing, non-empty
check) was verified in dry-run `--test` mode on 2026-12-08.
The real-mode archive was outside that test.

### A5. If the run says CONTAMINATED or UNKNOWN — [VERIFIED] (contaminated path)

- The first lines of doctor's output state the verdict.
- `contaminated`: something else was using the machine (e.g. an LLM server
  process). The reasons are printed. Close those programs, re-check A2,
  run A3 again. The contaminated verdict and the refusal were verified on
  a busy machine on 2026-12-08. **[VERIFIED]**
- `unknown`: a probe failed (for example a tool was missing). The reasons
  are printed. You can still send the results to the reviewer; do not retry
  blindly — ask the reviewer first. **[UNVERIFIED]**

---

## Part B. Windows 11

Nothing in Part B was run or verified on 2026-12-08. `scripts/run_doctor.ps1`
was rewritten on 2026-12-08 to match the new `run_doctor.sh` logic
(`-DryRun`/`-Test` switches, RESULT_ line parsing, existence checks, zip
contents listing before `RESULT ZIP`), but it has NOT been executed on any
machine: everything in Part B stays **[UNVERIFIED]**.

### B1. Build doctor — [UNVERIFIED]

Install Visual Studio Build Tools. In a PowerShell window in the `maavo` folder, run

```powershell
. .\scripts\env.ps1
cmake --preset windows-release
cmake --build build\windows-release
```

You should end up with `build\windows-release\doctor.exe`.
Check the build with the unit tests:

```powershell
ctest --test-dir build\windows-release --output-on-failure
```

All tests should pass. **[UNVERIFIED]**

### B2. Stop the AI server — [UNVERIFIED]

Stop the AI server and anything else that might use the GPU (games,
browsers with hardware acceleration, etc.). Windows has no simple command
line that shows per-process GPU memory, so doctor does this check itself
and refuses to measure when the machine is not idle.

### B3. Run doctor — [UNVERIFIED]

```powershell
.\scripts\run_doctor.ps1            # real run
.\scripts\run_doctor.ps1 -DryRun    # dry run, keeps the idle refusal
.\scripts\run_doctor.ps1 -Test      # dry run, full plumbing + zip, no refusal
```

Same expectations as Part A3 (run time, RAM, disk). **[UNVERIFIED]** —
the wrapper has never been executed.

### B4. Collect the result — [UNVERIFIED]

The wrapper prints `RESULT ZIP: ...\doctor_out\maavo_profile_<id>.zip`.
Copy it back to the development system and give it to the reviewer. **[UNVERIFIED]**

### B5. CONTAMINATED or UNKNOWN

Same as A5. **[UNVERIFIED]**
