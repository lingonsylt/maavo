#!/bin/sh
# maavo test runner for Linux (native target machine).
# Linux equivalent of scripts/test.ps1: configures (if needed), builds and
# runs ctest. Builds with at most 4 parallel jobs (polite-neighbour rule:
# an LLM server may be using this machine).
# Usage (from any directory):
#   ./scripts/test.sh              # linux-release preset
#   ./scripts/test.sh linux-debug  # linux-debug preset
set -eu
repo=$(cd "$(dirname "$0")/.." && pwd)
Preset="${1:-linux-release}"
case "$Preset" in
    linux-release|linux-debug) ;;
    *) echo "unknown preset '$Preset' (valid: linux-release, linux-debug)" >&2
       exit 1 ;;
esac

if ! command -v cmake >/dev/null 2>&1; then
    echo "cmake not found. Install it, e.g.: sudo pacman -S cmake" >&2
    echo "(ninja is not required: these presets use the 'Unix Makefiles' generator)" >&2
    exit 1
fi

cmake --preset "$Preset"
build="$repo/build/$Preset"
cmake --build "$build" --parallel 4
ctest --test-dir "$build" --output-on-failure
