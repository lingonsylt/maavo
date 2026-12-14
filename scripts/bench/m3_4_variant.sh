#!/usr/bin/env bash
# M3.4: build an experimental decode_persistent code object with extra -D flags into $OUT/<name>.co (developer aid; run it with
# MAAVO_CODE_decode_persistent=<file> set, see src/gpu/module.cpp).  usage: m3_4_variant.sh <outdir> <name> [-DFOO=1 ...]
set -eu
OUT=$1; NAME=$2; shift 2
ROCM=${MAAVO_ROCM:-$HOME/.local/opt/rocm-sdk-7.13}
SRC=${MAAVO_SRC:-src/kernels/hip/decode_persistent.hip}
mkdir -p "$OUT"
"$ROCM/bin/hipcc" --offload-arch=gfx1101 --genco -O3 -std=c++20 --rocm-path="$ROCM" --rocm-device-lib-path="$ROCM/lib/llvm/amdgcn/bitcode" \
  -Isrc "$@" -o "$OUT/$NAME.co" "$SRC"
echo "$OUT/$NAME.co"
