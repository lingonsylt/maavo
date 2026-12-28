#!/usr/bin/env bash
# M7.14: one phase_bench code object per phase (-DPB_ONLY=<mode>, the phase compiled alone = its own register budget) plus static resources.
#   scripts/bench/m714_solo_build.sh <outdir> [extra hipcc flags...]     (CPU only)
set -u
cd "$(dirname "$0")/../.."
O=$1; shift; mkdir -p "$O"
R=${MAAVO_ROCM:-$HOME/.local/opt/rocm-sdk-7.13}
EXTRA="$*"
build1() {
  m=$1
  "$R/bin/hipcc" --offload-arch=gfx1101 --genco -O3 -std=c++20 --rocm-path="$R" --rocm-device-lib-path="$R/lib/llvm/amdgcn/bitcode" -Isrc -DPB_ONLY=$m $EXTRA \
    -Rpass-analysis=kernel-resource-usage -o "$O/solo_$m.co" src/models/qwen4/kernels/phase_bench.hip 2>&1 | sed 's/ \[-Rpass-analysis=kernel-resource-usage\]//' |
    awk -v m=$m '/Function Name:/{fn=$NF} /remark: +VGPRs:/{v=$NF} /VGPRs Spill:/{vs=$NF} /SGPRs Spill:/{ss=$NF} /ScratchSize/{sc=$NF} /Occupancy/{oc=$NF}
                 /LDS Size/{printf "mode %2d %-16s vgpr %s vspill %s sspill %s scratch %s lds %s occ %s\n",m,fn,v,vs,ss,sc,$NF,oc}' > "$O/solo_$m.res"
}
export -f build1; export O R EXTRA
printf '%s\n' ${MODES:-0 1 2 3 4 5 6 7 8 9 10 12 13} | xargs -P4 -I{} bash -c 'build1 {}'
cat "$O"/solo_*.res | sort -k2,2n -k3 > "$O/solo_summary.txt"
cat "$O/solo_summary.txt"
