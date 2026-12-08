# Task 0.2b report — run_doctor.sh fix and NONTARGET tagging

Date: 2026-12-08. Machine: main target PC (CachyOS, Ryzen 5 7600X, RX 7800 XT),
with the LLM model server running on it.

**Explicit statement: `doctor` was NOT run in real mode and nothing was
measured.** All runs in this task were `--dry-run` (no disk test, no memory
probe, no GPU allocation). No HIP device calls beyond the permitted set.
The failure was reported separately from a clean real-mode run.

---

## 1. Diagnosing a false NONTARGET result

### Cause (proven)

The tag is computed in `build_profile` (`src/tools/doctor/measure.cpp`):

```
is_target = gpu_name contains "7800 XT"/"7800XT"  ||  gfx_target contains "gfx1101"
```

`gpu_name` comes from HIP (`hipDeviceGetName`), `gfx_target` from rocminfo.
The machine profile id is `fnv1a_64(cpu|gpu|os)` (`src/core/profile_id.cpp`).
Recomputing the profile ID with an unknown GPU reproduced the failed detection.
The GPU name was empty.
ROCm was installed outside the system search path
(`~/.cache/uv/...`, `~/.unsloth/llama.cpp/build/bin`); `libamdhip64.so` is
not on the system loader path and `rocminfo` is not system-installed, so
both detection routes failed. **The machine IS the target; the NONTARGET tag
came from a detection failure, not from a real mismatch.** The bug was that
neither the JSON, the summary nor stdout said why the tag was set, so a
detection failure was indistinguishable from "really not an RX 7800 XT".

### Fix

- `measure.cpp`: `build_profile` now writes `target_tag_reason` (string)
  into the JSON for every run, with four cases:
  - `match: GPU name '...', gfx target '...' matches the RX 7800 XT / gfx1101 target`
  - `not evaluated in dry run: GPU name and gfx target are not measured, ...`
  - `no gfx1101 device found via HIP or sysfs: GPU name unavailable (<detail>); gfx target unavailable (<detail>)`
  - `no match: GPU name '...', gfx target '...' is not an RX 7800 XT / gfx1101`
- `report.cpp`: the summary renders `Target tag reason: ...` right under
  `Target tags:`.
- `main.cpp`: stdout gets `doctor: target tag reason: ...`.
- `docs/machine_profile.schema.json`: optional `target_tag_reason` string
  added (schema stays non-strict).

Verified in dry run: stdout, JSON and summary all carry the reason; the
dry-run case reads "not evaluated in dry run: ...". The real-run
case would now read "no gfx1101 device found via HIP or sysfs: ..." with
the probe details — the detection failure is visible in plain words.

## 2. Machine-readable result lines and the raw-dir bug

`main.cpp` now prints, after the files exist:

```
RESULT_JSON=<abs path>
RESULT_SUMMARY=<abs path>   (only if the summary was written)
RESULT_RAW=<abs path>       (only if the raw directory exists)
```

Paths are made absolute with `std::filesystem::absolute(...).lexically_normal()`
(no platform-layer change needed, no Windows edit).

**Raw-dir bug found and fixed.** `platform::make_directories` in
`src/platform/linux/linux_platform.cpp` walked the path component by
component and called `mkdir("")` for the leading `/` of any absolute path
that did not already exist: `mkdir("")` fails with ENOENT (not EEXIST), so
the function returned false and NO directory was created. Every absolute
`--save-raw` path that was not pre-existing failed — in dry run (the new
`RESULT_RAW` block) and in real mode (`RawSink::save`, measure.cpp:932).
The wrapper passes absolute paths, triggering the error "raw dir not
found". Fix: skip empty components (`if (cur.empty()) continue;`). The
Windows implementation already guards this (`prefix != L"\\"`), so no
Windows code was touched.

Verified: `doctor --dry-run --json /tmp/t02b_dry2.json --save-raw /tmp/t02b_raw2`
now exits 0, creates `/tmp/t02b_raw2/` containing `dry_run_note.txt`
("dry run: raw captures are disabled; nothing was measured or captured in
this run."), and prints all three RESULT_ lines. In real mode `--save-raw`
creates and fills the directory via RawSink (that path is code-identical
now; real-mode execution remains unverified, see section 6).

## 3. Changed files (task 0.2b)

- `src/platform/linux/linux_platform.cpp` — make_directories ENOENT fix.
- `src/tools/doctor/measure.cpp` — target_tag_reason in JSON.
- `src/tools/doctor/report.cpp` — reason line in summary.
- `src/tools/doctor/main.cpp` — RESULT_ lines, dry-run raw dir + note,
  tag reason on stdout.
- `docs/machine_profile.schema.json` — optional `target_tag_reason`.
- `scripts/run_doctor.sh` — rewritten (section 4).
- `scripts/run_doctor.ps1` — rewritten with the same logic; NOT built or
  run (no PowerShell on this machine, and the task forbids it). [UNVERIFIED]
- `docs/RUNBOOK_doctor.md` — updated states, `--test` mode, RESULT_ lines.
- `docs/reports/task_0.2b_report.md` — this file.

No measurement code was touched. No Windows files were modified.

## 4. Wrapper (`scripts/run_doctor.sh`)

- `set -euo pipefail`.
- Modes: default = real run with `--require-clean`; `--dry-run` = pass-through
  keeping `--require-clean` (busy machine ⇒ exit 2 refusal); `--test` = dry
  run WITHOUT `--require-clean`, proves the full plumbing. One positional
  arg ⇒ `--scratch-dir`.
- doctor's exit captured safely (`EXIT=0; OUTPUT="$(...)" || EXIT=$?`);
  non-zero exits re-print doctor's output and exit with a clear message.
- All three paths taken from RESULT_ lines; missing line, non-file, or
  non-directory ⇒ error, exit 1.
- Profile id read from the JSON field `machine_profile_id`, validated as
  exactly 16 lowercase hex chars; absent/invalid ⇒ error, exit 1 (no more
  `unknown_id`).
- zip: `cd` into the JSON's directory, items made relative with
  `realpath --relative-to`, existence re-checked, `zip -q -r` with failure
  ⇒ exit 1; then `[ -s "$ZIP" ]` check; then `zipinfo -1` listing; only
  then `RESULT ZIP:`. An existing zip is never overwritten (exit 1, "remove
  it first").

### Dry-run checks
The wrapper created a ZIP in test mode and refused to overwrite it on a second invocation.
## 5. Symptoms and fixes

| Symptom | Cause | Fix |
| --- | --- | --- |
| summary written as `doctor_<id>_<stamp>_NONTARGET.txt`, wrapper looked for `<json-stem>.txt` | wrapper guessed the name | wrapper takes `RESULT_SUMMARY=` from doctor |
| "raw dir not found" although doctor printed RAWDIR | wrapper guessed `$OUT/run_<stamp>_raw`; doctor's dir differed; AND make_directories ENOENT bug broke absolute paths | `RESULT_RAW=` line + make_directories fix + existence checks |
| zip failed "Nothing to do" yet RESULT ZIP printed | old wrapper zipped guessed absolute paths from `$REPO` cwd; zip's failure was not checked | zip from inside the output dir with relative paths, failure ⇒ exit 1, `[ -s ]` + listing before RESULT ZIP |
| test system tagged NONTARGET | GPU detection failed (no system ROCm), tag printed no reason | `target_tag_reason` in JSON, summary and stdout |

## 6. Unverified

- **`doctor` real mode: never run on this machine** (forbidden while the
  model server runs). Raw-capture filling in real mode, the measurement
  verdicts and real-mode archive remain unverified. Follow sections A2 and A3 with the server stopped.
- HIP device calls: only dlopen/hipRuntimeGetVersion/hipGetDeviceCount were
  exercised in task 0.2; on this machine no HIP device is visible to the
  agent (user-level ROCm only), so hipDeviceGetName/hipDeviceGetAttribute
  remain unverified.
- `scripts/run_doctor.ps1`: rewritten, NOT executed on any machine.
- The optional CMake target `hip_compile_check` (task 0.2): still not
  configured/built as a target; the manual hipcc compile was verified there.
- The `--test`/`--dry-run` wrapper modes were verified only with
  `build/linux-release/doctor`; the stale `build-native/doctor` (task 0.2
  binary, older code) still exists and is only used as a fallback candidate.
