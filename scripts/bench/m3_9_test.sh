#!/usr/bin/env bash
# M3.9: build and run the WMMA tile exactness test (bit-identical to the dot4 tile). Run through the GPU lock:
#   scripts/gpu_run.sh scripts/bench/m3_9_test.sh
set -eu
cd "$(dirname "$0")/../.."
R="${MAAVO_ROCM:-$HOME/.local/opt/rocm-sdk-7.13}"
OUT=${OUT:-bench/spikes/m3.9/build}; mkdir -p "$OUT"
"$R/bin/hipcc" -c --offload-arch=gfx1101 -O3 -std=c++20 --rocm-path="$R" --rocm-device-lib-path="$R/lib/llvm/amdgcn/bitcode" -Isrc \
   -Rpass-analysis=kernel-resource-usage ${EXTRA_FLAGS:-} bench/spikes/m3.9/wmma_tile_test.hip -o "$OUT/wmma_tile_test.o" 2> "$OUT/wmma_tile_test.res" || { grep -E "error" -A5 "$OUT/wmma_tile_test.res" | head -60; exit 1; }
g++ "$OUT/wmma_tile_test.o" -o "$OUT/wmma_tile_test" -L"$R/lib" -l:libamdhip64.so.7 -Wl,-rpath,"$R/lib"
"$OUT/wmma_tile_test"
