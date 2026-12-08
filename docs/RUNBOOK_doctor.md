# Hardware diagnostics with `doctor`

`doctor` is a small read-only measurement tool. It profiles the machine
(CPU, GPU, RAM, NVMe, power/clocks), checks that nothing else is using the
machine (the "contention check"), and writes a JSON file plus a readable
summary. The reviewer uses the result to plan the next build steps.

Everything here is written for a non-developer. Steps I could not verify
myself are marked **[UNVERIFIED]**.

What you need:
- The maavo repository (this folder, `maavo/`).
- A Linux host with RX 7800 XT for the tested configuration. The Windows 11 procedure is experimental.
- The AI server (llama.cpp / ollama / anything GPU-hungry) STOPPED on
  whichever machine you are about to measure.

---

## Part A. Linux

### A1. Get the code and build doctor

No prebuilt Linux binary was produced on the development system (no cross
toolchain was available), so you build it natively. This needs `cmake`,
`gcc` and `ninja` (or `make`). **[UNVERIFIED]**

```bash
# copy the maavo folder to the Linux reference system (USB stick, scp, git clone...), then:
cd maavo
cmake -S . -B build-native -DCMAKE_BUILD_TYPE=Release
cmake --build build-native
```

You should end up with an executable `build-native/doctor`.
To check the build worked, run the unit tests:

```bash
ctest --test-dir build-native --output-on-failure
```

All tests should pass. **[UNVERIFIED]**

### A2. Stop the AI server and confirm the GPU is idle

Stop your AI server / any agent that uses the GPU. Then confirm the GPU is
idle:

```bash
rocm-smi
```

Expect: GPU use around 0 %, VRAM used close to 0 MiB, no processes listed.
If `rocm-smi` is not installed, use sysfs instead:

```bash
cat /sys/class/drm/card*/device/mem_info_vram_used
cat /sys/class/drm/card*/device/gpu_busy_percent
```

Expect small numbers (a few MiB used, 0 % busy). **[UNVERIFIED]**

`doctor` repeats this check itself and REFUSES to measure (`--require-clean`)
if the machine is not idle, so you cannot accidentally measure a busy
machine.

### A3. Run doctor

One command does everything (contention check, measurement, zipping):

```bash
./scripts/run_doctor.sh
```

Or run doctor directly:

```bash
./build-native/doctor --require-clean
```

Expected run time: a few minutes (the disk test writes/reads up to 4 GiB;
the pinned-memory probe may touch up to 20 GB of RAM but stops early if
free RAM drops below 3 GB). **[UNVERIFIED]**

Peak RAM used: up to roughly 20 GB during the pinned-memory probe only
(it releases everything afterwards; the probe stops at 3 GB free RAM).
Disk space used: up to 4 GiB temporarily for the NVMe test file, deleted
automatically afterwards. **[UNVERIFIED]**

### A4. Collect the result

The wrapper prints a line `RESULT ZIP: .../doctor_out/maavo_profile_<id>.zip`.
The zip contains:
- the JSON profile,
- the readable `.txt` summary,
- the `raw/` folder with every command/file doctor parsed.

Copy that zip back to the development system (USB, scp, anything) and give it to
the reviewer. **[UNVERIFIED]**

### A5. If the run says CONTAMINATED or UNKNOWN

- The first three lines of the readable summary state the verdict.
- `contaminated`: something else was using the machine. The reasons are
  printed. Close those programs, re-check A2, run A3 again.
- `unknown`: a probe failed (for example a tool was missing). The reasons
  are printed. You can still send the zip to the reviewer; do not retry
  blindly — ask the reviewer first. **[UNVERIFIED]**

---

## Part B. Windows 11

### B1. Build doctor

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

(Alternative: copy `doctor.exe` built on another Windows 11 x64 machine.
It may need the Microsoft VC++ runtime installed. Building locally is the
safer option. **[UNVERIFIED]**)

### B2. Stop the AI server

Stop the AI server and anything else that might use the GPU (games,
browsers with hardware acceleration, etc.). Windows has no simple command
line that shows per-process GPU memory, so doctor does this check itself
and refuses to measure when the machine is not idle.

### B3. Run doctor

```powershell
.\scripts\run_doctor.ps1
```

Same expectations as Part A3 (run time, RAM, disk). **[UNVERIFIED]**

### B4. Collect the result

The wrapper prints `RESULT ZIP: ...\doctor_out\maavo_profile_<id>.zip`.
Copy it back to the development system and give it to the reviewer. **[UNVERIFIED]**

### B5. CONTAMINATED or UNKNOWN

Same as A5.