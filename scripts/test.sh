#!/bin/sh
# Runs the test suite on a Linux target machine.
# STATUS: written, not executed anywhere yet (no Linux cross toolchain on the
# development system). Marked in docs/RUNBOOK_doctor.md.
set -eu
repo=$(cd "$(dirname "$0")/.." && pwd)
build="$repo/build/linux-release"
cmake -S "$repo" -B "$build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$build"
ctest --test-dir "$build" --output-on-failure