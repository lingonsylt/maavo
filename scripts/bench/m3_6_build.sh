#!/usr/bin/env bash
# M3.6 helper: build a decode_window code object variant.
#   m3_6_build.sh <name> [-DFOO=1 ...]            builds ./src/kernels/hip/decode_window.hip   -> $OUTDIR/<name>.co
#   SRCROOT=<dir> m3_6_build.sh <name> ...        builds <dir>/src/kernels/hip/decode_window.hip (a source snapshot)
# prints VGPR / scratch usage of the four instantiations. Run variants with MAAVO_CODE_decode_window=<co> (see m3_6_ab.py).
set -eu
OUT=${OUTDIR:?set OUTDIR}
ROOT=${SRCROOT:-.}
ROCM=${MAAVO_ROCM:-$HOME/.local/opt/rocm-sdk-7.13}
name=$1; shift; mkdir -p "$OUT"
"$ROCM/bin/hipcc" --offload-arch=gfx1101 --genco -O3 -std=c++20 --rocm-path="$ROCM" --rocm-device-lib-path="$ROCM/lib/llvm/amdgcn/bitcode" \
  -I"$ROOT/src" -Isrc -Rpass-analysis=kernel-resource-usage "$@" -o "$OUT/$name.co" "$ROOT/src/kernels/hip/decode_window.hip" 2>&1 \
  | grep -E "Function Name|VGPRs:|ScratchSize|LDS Size|error" | sed -e 's/.*remark: *//' -e 's/ \[-Rpass.*//' | paste -sd' ' | sed 's/Function Name/\nFunction Name/g'
echo "$OUT/$name.co"
