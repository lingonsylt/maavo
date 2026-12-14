#!/usr/bin/env bash
# M7.6: static VGPR spill / scratch / LDS figures of the window and MTP kernels (no GPU needed).
#   scripts/bench/m76_spills.sh [file.hip=decode_window] [extra hipcc flags...]
set -e
R=$HOME/.local/opt/rocm-sdk-7.13
root=$(cd "$(dirname "$0")/../.." && pwd)
f=${1:-decode_window}; shift || true
$R/bin/hipcc --offload-arch=gfx1101 --genco -O3 -std=c++20 --rocm-path=$R --rocm-device-lib-path=$R/lib/llvm/amdgcn/bitcode -I$root/src "$@" \
  -Rpass-analysis=kernel-resource-usage -o /dev/null $root/src/kernels/hip/$f.hip 2>&1 |
  awk '/remark: Function Name:/{fn=$0; sub(/.*Function Name: /,"",fn); sub(/ \[.*/,"",fn)}
       /remark:     VGPRs:/{vg[fn]=$4} /VGPRs Spill:/{sp[fn]=$5} /ScratchSize/{sc[fn]=$5} /LDS Size/{ld[fn]=$6} /Occupancy/{oc[fn]=$5}
       END{for(k in sp) if (k ~ /decode_/) printf "%-22s vgpr %s spill %-5s scratch %-5s lds %-6s occ %s\n",k,vg[k],sp[k],sc[k],ld[k],oc[k]}' | sort
