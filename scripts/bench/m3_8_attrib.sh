#!/usr/bin/env bash
# M3.8 attribution run (GPU must be free). Builds the phase_bench code-object variants, runs every phase x N x condition, and collects the real kernel's
# per-phase times (--prof) for N=1..4. Output directory: bench/results/m3.8/attrib/
#   full      : the real tile code                          conditions: cold (rotating layers / expert windows), hot (same layer), flush (cold + 256 MiB cache flush)
#   loads     : -DM38_LOADS_ONLY=1 (weights loaded and xor-folded, no arithmetic)                      cold
#   cres      : -DM38_ALIAS=1 (weight rows alias 8 rows: cache resident loads, arithmetic unchanged)    cold
# usage: m3_8_attrib.sh [outdir]
set -u
cd "$(dirname "$0")/../.."
OUT=${1:-bench/results/m3.8/attrib}
mkdir -p "$OUT/co"
ROCM=${MAAVO_ROCM:-$HOME/.local/opt/rocm-sdk-7.13}
M=${MAAVO_MODEL:-$HOME/ai/models/gguf/unsloth-qwen4/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf}
build() { # name flags...
  local name=$1; shift
  "$ROCM/bin/hipcc" --offload-arch=gfx1101 --genco -O3 -std=c++20 --rocm-path="$ROCM" --rocm-device-lib-path="$ROCM/lib/llvm/amdgcn/bitcode" -Isrc \
     -Rpass-analysis=kernel-resource-usage "$@" -o "$OUT/co/$name.co" src/kernels/hip/phase_bench.hip 2>&1 \
     | grep -E "Function Name|VGPRs:|ScratchSize|Occupancy" | sed -e 's/.*remark: *//' -e 's/ \[-Rpass.*//' | paste -sd' ' | sed 's/Function Name/\nFunction Name/g' > "$OUT/co/$name.res"
}
[ -f "$OUT/co/full.co" ] || build full
[ -f "$OUT/co/loads.co" ] || build loads -DM38_LOADS_ONLY=1
[ -f "$OUT/co/cres.co" ] || build cres -DM38_ALIAS=1
# modes: 0 qkvz 1 ssm_out 2 qsa_qkv 3 qsa_o 4 hc down 5 hc up 6 router 7 shared gate/up 8 GU 9 GQ 10 DN 11 GU grouped 12 A0
specs() { # variant N : the list of specs
  local variant=$1 n=$2 U
  case $n in 1) U=8;; 2) U=13;; 3) U=17;; 4) U=20;; esac
  local s=""
  for m in 0 1 2 3 4 5 6 7 8 9 10 12; do
    uu=8; [ $m -ge 8 ] && [ $m -le 11 ] && uu=$U
    s+="$m,400,0,$uu,0;"
    if [ "$variant" = full ]; then s+="$m,400,1,$uu,0;$m,400,0,$uu,256;"; fi
  done
  [ "$variant" = full ] && s+="11,400,0,$U,0;11,400,1,$U,0;"
  [ "$variant" != full ] && true
  echo "${s%;}"
}
for variant in full loads cres; do
  for n in 1 2 3 4; do
    export MAAVO_CODE_phase_bench=$PWD/$OUT/co/$variant.co
    timeout -k 5 120 ./build_gpu/maavo-run --model "$M" --prompt "$(cat bench/prompts/chat_1.txt)" --n 40 --quiet --exec window --coop --bench-window $n --phase-bench "$(specs $variant $n)" 2>&1 \
        | grep -E "phase_bench|rror" > "$OUT/pb_${variant}_N$n.txt"
    echo "done $variant N=$n: $(wc -l < "$OUT/pb_${variant}_N$n.txt") lines"
  done
done
unset MAAVO_CODE_phase_bench
for n in 1 2 3 4; do
  timeout -k 5 120 ./build_gpu/maavo-run --model "$M" --prompt "$(cat bench/prompts/chat_1.txt)" --n 96 --quiet --exec window --coop --bench-window $n --prof 2>&1 \
      | awk '/phase profile/{f=1} f' > "$OUT/mono_N$n.txt"
  echo "done mono N=$n"
done
echo finished
