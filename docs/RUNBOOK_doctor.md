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

### A0. Dry run (safe while the AI server is running) — [VERIFIED] 2026-12-08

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
g++ -std=c++20 -O2 -Wall -Wextra -Wpedantic \
    src/core/*.cpp src/platform/linux/linux_platform.cpp \
    src/tools/doctor/*.cpp -o build-native/doctor -ldl -lpthread
```

**[VERIFIED]** — this produces a working `doctor` (dry-run tested).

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

Only with the AI server STOPPED. One command does everything (contention
check, measurement, zipping):

```bash
./scripts/run_doctor.sh
```

Or run doctor directly:

```bash
./build/linux-release/doctor --require-clean
```

Expected run time: a few minutes (the disk test writes/reads up to 4 GiB;
the pinned-memory probe may touch up to 20 GB of RAM but stops early if
free RAM drops below 3 GB). **[UNVERIFIED]** — real mode has never been
run on this machine (forbidden while the model server was running).

Peak RAM used: up to roughly 20 GB during the pinned-memory probe only
(it releases everything afterwards; the probe stops at 3 GB free RAM).
Disk space used: up to 4 GiB temporarily for the NVMe test file, deleted
automatically afterwards. **[UNVERIFIED]**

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
