#!/usr/bin/env bash
# M7.6: compile a variant of the window code object: scripts/bench/m76_co.sh <name> [hipcc flags...]  ->  tmp/m76/co/<name>.co (+ spill table)
# Run it with:  MAAVO_CODE_decode_window=tmp/m76/co/<name>.co build_m76/maavo-run ...   (scripts/bench/m76_win.sh "build_m76:MAAVO_CODE_decode_window=<path>")
set -e
R=$HOME/.local/opt/rocm-sdk-7.13
root=$(cd "$(dirname "$0")/../.." && pwd)
n=$1; shift
mkdir -p $root/tmp/m76/co
$R/bin/hipcc --offload-arch=gfx1101 --genco -O3 -std=c++20 --rocm-path=$R --rocm-device-lib-path=$R/lib/llvm/amdgcn/bitcode -I$root/src "$@" \
  -Rpass-analysis=kernel-resource-usage -o $root/tmp/m76/co/$n.co $root/src/kernels/hip/decode_window.hip 2>&1 |
  awk '/remark: Function Name:/{fn=$0; sub(/.*Function Name: /,"",fn); sub(/ \[.*/,"",fn)}
       /remark:     VGPRs:/{vg[fn]=$4} /VGPRs Spill:/{sp[fn]=$5} /ScratchSize/{sc[fn]=$5}
       END{for(k in sp) printf "%-20s vgpr %s spill %-5s scratch %s\n",k,vg[k],sp[k],sc[k]}' | sort | tee $root/tmp/m76/co/$n.spills
