#!/usr/bin/env bash
# M0.2 spike build. Toolchain per docs/spec/engine_architecture.md section 1:
#   device code: hipcc --genco -> code object, loaded at run time with hipModuleLoadData
#   host code:   g++ (C++20), linked against $MAAVO_ROCM/lib/libamdhip64.so.7 (+ libhsa-runtime64 for task 7)
# Output goes to bench/spikes/m0.2/build/. Single-threaded compile steps (well under -j4).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export MAAVO_ROCM="${MAAVO_ROCM:-$HOME/.local/opt/rocm-sdk-7.13}"
OUT="$HERE/build"
mkdir -p "$OUT"

HIPCC="$MAAVO_ROCM/bin/hipcc"
GENCO=(nice -n 19 "$HIPCC" --offload-arch=gfx1101 --genco -O3 --rocm-path="$MAAVO_ROCM"
       --rocm-device-lib-path="$MAAVO_ROCM/lib/llvm/amdgcn/bitcode")

echo "[build] device code -> kernels.co"
"${GENCO[@]}" -o "$OUT/kernels.co" "$HERE/kernels.hip"
# Raw (unbundled) ELF code object for the HSA test (task 7).
if [ -f "$HERE/hsa_kernels.hip" ]; then
  echo "[build] device code -> hsa_kernels.co (unbundled ELF)"
  "${GENCO[@]}" --no-gpu-bundle-output -o "$OUT/hsa_kernels.co" "$HERE/hsa_kernels.hip"
fi

echo "[build] host code"
CXXFLAGS=(-std=c++20 -O2 -march=znver4 -Wall -Wextra -Wno-unused-parameter -Wno-unused-result -D__HIP_PLATFORM_AMD__
          -I"$MAAVO_ROCM/include")
LDFLAGS=(-L"$MAAVO_ROCM/lib" -l:libamdhip64.so.7 -l:libhsa-runtime64.so.1 -Wl,-rpath,"$MAAVO_ROCM/lib" -pthread)
objs=()
for f in main sec_launch sec_persist sec_signal sec_bw sec_hsa; do
  nice -n 19 g++ "${CXXFLAGS[@]}" -c "$HERE/$f.cpp" -o "$OUT/$f.o"
  objs+=("$OUT/$f.o")
done
g++ "${objs[@]}" "${LDFLAGS[@]}" -o "$OUT/m02_spike"
echo "[build] done: $OUT/m02_spike"
