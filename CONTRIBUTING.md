# Contributing to Maavo

Start with the [current engine status](docs/STATUS.md) and [development rules](AGENTS.md). Use a separate branch for each change and a separate worktree for concurrent work.

## Test without a GPU

From the repository root on Linux, use CMake, Ninja, a C++20 compiler and Python 3.

```sh
cmake -S . -B build/cpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DMAAVO_GPU=OFF -DMAAVO_REF_MARCH=
scripts/build_run.sh cmake --build build/cpu -j4
scripts/build_run.sh ctest --test-dir build/cpu --output-on-failure --no-tests=error
scripts/build_run.sh python3 -m unittest discover -s scripts/bench
```

These checks cover host logic, fixtures and benchmark scripts. For kernels and inference changes, use the [GPU tests and measurement protocol](docs/RUNBOOK_tests.md). Include the model, settings, test commands, results and any checks you could not run. Use the same input revision for both arms of a comparison.

## Find the relevant guide

- [Server and clients](docs/RUNBOOK_server.md)
- [Dashboard and control API](docs/RUNBOOK_dashboard.md)
- [Hardware diagnostics](docs/RUNBOOK_doctor.md)
- [Adding a model](docs/RUNBOOK_new_model.md)
- [Release packaging](docs/RELEASES.md)

Keep examples portable. Use repository-relative paths and environment variables for local directories. Review diagnostic output, screenshots and embedded datasets before committing. Use synthetic identifiers and request data in examples. Raw profiles, logs, local instructions and credentials belong outside version control.
