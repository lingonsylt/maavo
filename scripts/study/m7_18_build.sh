#!/usr/bin/env bash
# M7.18: build the study binaries into <outdir> (default bench/results/m7.18/b). CPU only, no GPU needed.
set -eu
cd "$(dirname "$0")/../.."
R=${MAAVO_ROCM:-$HOME/.local/opt/rocm-sdk-7.13}; O=${1:-bench/results/m7.18/b}; mkdir -p "$O"
N="nice -n 19 ionice -c 3"; CXX=$R/lib/llvm/bin/clang++
$N $R/bin/hipcc --offload-arch=gfx1101 --genco -O3 scripts/study/m7_18_k.hip -o $O/k.co
$N $R/bin/hipcc --offload-arch=gfx1101 --genco --no-gpu-bundle-output -O3 scripts/study/m7_18_k.hip -o $O/k_raw.co
$N $R/bin/hipcc --offload-arch=gfx1101 -O2 -std=c++17 -c scripts/study/m7_18_gap.hip -o $O/gap.o
$N $CXX $O/gap.o -o $O/gap -Wl,-rpath,$R/lib $R/lib/libamdhip64.so.7
if [ -f scripts/study/m7_18_aql.cpp ]; then
  $N $CXX -O2 -std=c++17 -I$R/include scripts/study/m7_18_aql.cpp -o $O/aql -Wl,-rpath,$R/lib $R/lib/libhsa-runtime64.so.1
fi
if [ -f scripts/study/m7_18_shim.cpp ]; then
  $N $CXX -O2 -std=c++17 -shared -fPIC -I$R/include scripts/study/m7_18_shim.cpp -o $O/libm718shim.so -ldl
fi
