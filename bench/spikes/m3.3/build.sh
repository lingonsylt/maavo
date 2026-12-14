#!/usr/bin/env bash
# M3.3 spike build (hipcc compile, g++ link against libamdhip64.so.7, gfx1101). usage: build.sh [src.hip] -> build/<name>
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
R="${MAAVO_ROCM:-$HOME/.local/opt/rocm-sdk-7.13}"
SRC="${1:-$HERE/stream_bench.hip}"
NAME="$(basename "$SRC" .hip)"
mkdir -p "$HERE/build"
"$R/bin/hipcc" -c --offload-arch=gfx1101 -O3 -std=c++20 --rocm-path="$R" --rocm-device-lib-path="$R/lib/llvm/amdgcn/bitcode" \
  -I"$HERE/../../../src" ${EXTRA_FLAGS:-} -Rpass-analysis=kernel-resource-usage "$SRC" -o "$HERE/build/$NAME.o" 2> "$HERE/build/$NAME.res" || { cat "$HERE/build/$NAME.res"; exit 1; }
g++ "$HERE/build/$NAME.o" -o "$HERE/build/$NAME" -L"$R/lib" -l:libamdhip64.so.7 -Wl,-rpath,"$R/lib"
grep -E "Function Name|VGPRs:|SGPRs Spill|VGPRs Spill|ScratchSize|LDS Size|Occupancy" "$HERE/build/$NAME.res" | sed 's/.*remark: //; s/ \[-Rpass.*//' | paste -sd' ' | sed 's/Function Name/\nFunction Name/g' | sed 's/TotalSGPRs/SGPR/;s/ScratchSize \[bytes\/lane\]/scratch/;s/Occupancy \[waves\/SIMD\]/occ/;s/Dynamic Stack: False//' | head -60
