#!/usr/bin/env bash
# M7.17: build one code object from a source tree with extra flags and print its kernel resources (CPU only).
#   scripts/bench/m717_co.sh <src root (contains src/)> <kernel name, e.g. decode_window> <out.co> [extra hipcc flags...]
set -u
S=$1; K=$2; O=$3; shift 3
R=${MAAVO_ROCM:-$HOME/.local/opt/rocm-sdk-7.13}
nice -n 19 ionice -c 3 "$R/bin/hipcc" --offload-arch=gfx1101 --genco -O3 -std=c++20 --rocm-path="$R" --rocm-device-lib-path="$R/lib/llvm/amdgcn/bitcode" \
  -I"$S/src" "$@" -Rpass-analysis=kernel-resource-usage -o "$O" "$S/src/kernels/hip/$K.hip" 2>&1 | sed 's/ \[-Rpass-analysis=kernel-resource-usage\]//' |
  awk '/Function Name:/{fn=$NF} /remark: +VGPRs:/{v=$NF} /VGPRs Spill:/{vs=$NF} /ScratchSize/{sc=$NF} /Occupancy/{oc=$NF}
       /LDS Size/{printf "%-28s vgpr %s vspill %s scratch %s lds %s occ %s\n",fn,v,vs,sc,$NF,oc} /error/{print}' > "${O%.co}.res"
cat "${O%.co}.res"
