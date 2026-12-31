# Maavo

Maavo serves a single stream on a Radeon RX 7800 XT (gfx1101) using C++20 and HIP. Optimize for correct output and high throughput at 128K context. Qwen4-35B-A3B is the reference engine.

## Start here

- Read [project status](docs/STATUS.md) before proposing a speed change. Record changes to that status and put measurements in [reports](docs/reports/).
- [Contributing](CONTRIBUTING.md) covers the CPU build, validation and documentation. Use the [new model runbook](docs/RUNBOOK_new_model.md) for additional engines.
- [Specifications](docs/spec/) describe model math and formats. [Archived decisions](docs/archive/) and old reports describe past experiments. Follow the current runbooks for commands and acceptance criteria.

## Implementation

- Keep OS-specific code in `src/platform/`. Only change the Windows implementation when needed for a shared interface or Windows work.
- Each engine lives under `src/models/<name>/`. An engine change must leave other engines' compiled kernels unchanged. Check `kernels_unchanged_<name>`.
- An unused feature must cost no VRAM or throughput on text-only decode and prefill.
- Report failed probes as `unavailable: <reason>`. Record what was actually tested and preserve measured precision.
- Do not copy BUSL code from Seppia. Retain the applicable MIT notice when reusing Strata or llama.cpp code.

## Shared hardware

- Check `maavo status` or `engine_status` before using the GPU. Obtain permission before interrupting an active service and restore it afterwards. Never stop unrelated processes.
- Build in a separate directory. Run one GPU job at a time with all model servers stopped. Use one wrapper per command, without nesting.
  - `scripts/build_run.sh` for builds (up to `-j4`) and CPU-heavy work
  - `scripts/gpu_run.sh` for untimed GPU jobs and jobs using over 4 GB of RAM
  - `scripts/timing_run.sh` for measurements
- Use narrow test filters while iterating and run the full GPU suite once on the final GPU build. Split long runs into lock holds of at most 15 minutes. A speed claim needs a paired, interleaved comparison within one hold. Follow the [test runbook](docs/RUNBOOK_tests.md).
- Store large outputs in the build directory or `bench/results/<task>/`. Avoid global installs and system changes.
