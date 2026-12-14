#!/usr/bin/env bash
# M3.8 attribution, "split monolith" condition: one phase_bench code object per phase (-DPB_ONLY=<mode>: only that phase is compiled in), so the
# kernel has the register budget and code size of a kernel of its own. cold / hot / flush per phase and N. GPU must be free.
# usage: m3_8_solo.sh [outdir]
set -u
cd "$(dirname "$0")/../.."
OUT=${1:-bench/results/m3.8/attrib}
mkdir -p "$OUT/co"
ROCM=${MAAVO_ROCM:-$HOME/.local/opt/rocm-sdk-7.13}
M=${MAAVO_MODEL:-$HOME/ai/models/gguf/unsloth-qwen4/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf}
MODES="0 1 2 3 4 5 6 7 8 9 10 11 12"
build1() {
  m=$1
  "$ROCM/bin/hipcc" --offload-arch=gfx1101 --genco -O3 -std=c++20 --rocm-path="$ROCM" --rocm-device-lib-path="$ROCM/lib/llvm/amdgcn/bitcode" -Isrc -DPB_ONLY=$m \
     -Rpass-analysis=kernel-resource-usage -o "$OUT/co/solo_$m.co" src/kernels/hip/phase_bench.hip 2>&1 \
     | grep -E "Function Name|VGPRs:|ScratchSize|Occupancy" | sed -e 's/.*remark: *//' -e 's/ \[-Rpass.*//' | paste -sd' ' | sed 's/Function Name/\nFunction Name/g' > "$OUT/co/solo_$m.res"
}
export -f build1; export OUT ROCM
for m in $MODES; do [ -f "$OUT/co/solo_$m.co" ] || echo $m; done | xargs -P4 -I{} bash -c 'build1 {}'
echo "built"
for n in 1 2 3 4; do
  case $n in 1) U=8;; 2) U=13;; 3) U=17;; 4) U=20;; esac
  : > "$OUT/pb_solo_N$n.txt"
  for m in $MODES; do
    uu=8; [ $m -ge 8 ] && [ $m -le 11 ] && uu=$U
    export MAAVO_CODE_phase_bench=$PWD/$OUT/co/solo_$m.co
    timeout -k 5 120 ./build_gpu/maavo-run --model "$M" --prompt "$(cat bench/prompts/chat_1.txt)" --n 40 --quiet --exec window --coop --bench-window $n \
        --phase-bench "$m,400,0,$uu,0;$m,400,1,$uu,0;$m,400,0,$uu,256" 2>&1 | grep -E "phase_bench|rror" | grep -v "overridden" >> "$OUT/pb_solo_N$n.txt"
  done
  echo "done solo N=$n: $(wc -l < "$OUT/pb_solo_N$n.txt") lines"
done
echo finished
