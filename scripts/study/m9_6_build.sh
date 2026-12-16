#!/usr/bin/env bash
# M9.6: build the CPU expert microbenchmark and the GPU zero-copy streamer (standalone; no CMake target, no production code touched).
#   scripts/study/m9_6_build.sh <outdir>
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
out="${1:?outdir}"; mkdir -p "$out"
nice -n 19 ionice -c 3 g++ -std=c++20 -O3 -march=znver4 -ffp-contract=off -DNDEBUG -I"$here/src" -o "$out/m9_6_cpu_expert" \
  "$here/scripts/study/m9_6_cpu_expert.cpp" "$here/src/core/gguf/gguf.cpp" "$here"/src/core/quant/*.cpp "$here/src/platform/linux/linux_platform.cpp" "$here/src/core/parsers.cpp" -lpthread
ROCM="${MAAVO_ROCM:-$HOME/.local/opt/rocm-sdk-7.13}"
if [ -x "$ROCM/bin/hipcc" ]; then
  nice -n 19 ionice -c 3 "$ROCM/bin/hipcc" --offload-arch=gfx1101 -O2 -c -o "$out/m9_6_gpu_stream.o" "$here/scripts/study/m9_6_gpu_stream.hip"
  g++ -o "$out/m9_6_gpu_stream" "$out/m9_6_gpu_stream.o" "$ROCM/lib/libamdhip64.so.7" -Wl,-rpath,"$ROCM/lib"
else echo "hipcc not found: GPU streamer not built" >&2; fi
