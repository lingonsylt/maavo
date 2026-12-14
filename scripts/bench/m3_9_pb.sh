#!/usr/bin/env bash
# M3.9 isolated-harness timing of tile classes, current (dot4) tile vs WMMA tile. Two steps:
#   build:  scripts/bench/m3_9_pb.sh build <outdir> <name>=<flags> ...     builds <outdir>/co/<name>.co from phase_bench.hip (no GPU, -j4)
#   run:    scripts/gpu_run.sh scripts/bench/m3_9_pb.sh run <outdir> <reps_per_variant> <variant>... ;  env MODES="8 0 ..."  NS="1 2 3 4"
# Writes <outdir>/pb_<variant>_N<n>_r<k>.txt (one line per spec; cold = rotating layers, flush = cold + 256 MiB flush before every repetition).
# modes: 0 qkvz 1 ssm_out 2 qsa q/k/v/idx 3 qsa o 4 hc down 5 hc up 6 router 7 shared gate/up 8 moe gate/up 9 gq 10 moe down 12 A0
set -u
cd "$(dirname "$0")/../.."
ROCM=${MAAVO_ROCM:-$HOME/.local/opt/rocm-sdk-7.13}
M=${MAAVO_MODEL:-$HOME/ai/models/gguf/unsloth-qwen4/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf}
cmd=$1; OUT=$2; shift 2
mkdir -p "$OUT/co"
if [ "$cmd" = build ]; then
  build1() { # name=flags
    name=${1%%=*}; flags=${1#*=}
    "$ROCM/bin/hipcc" --offload-arch=gfx1101 --genco -O3 -std=c++20 --rocm-path="$ROCM" --rocm-device-lib-path="$ROCM/lib/llvm/amdgcn/bitcode" -Isrc $flags \
       -Rpass-analysis=kernel-resource-usage -o "$OUT/co/$name.co" src/kernels/hip/phase_bench.hip 2>&1 \
       | grep -E "Function Name|VGPRs:|ScratchSize|Occupancy|error" | sed -e 's/.*remark: *//' -e 's/ \[-Rpass.*//' | paste -sd' ' | sed 's/Function Name/\nFunction Name/g' > "$OUT/co/$name.res"
  }
  export -f build1; export OUT ROCM
  printf '%s\n' "$@" | xargs -P4 -I{} bash -c 'build1 "{}"'
  echo built; exit 0
fi
REPS=$1; shift
MODES=${MODES:-"8"}; NS=${NS:-"1 2 3 4"}
for v in "$@"; do
  [ -f "$OUT/co/$v.co" ] || { echo "missing $OUT/co/$v.co"; exit 1; }
done
for n in $NS; do
  case $n in 1) U=8;; 2) U=13;; 3) U=17;; 4) U=20;; esac
  for r in $(seq 1 "$REPS"); do
    for v in "$@"; do   # variants alternate inside a repeat
      s=""
      for m in $MODES; do
        uu=8; [ "$m" -ge 8 ] && [ "$m" -le 11 ] && uu=$U
        s+="$m,400,0,$uu,0;"
        [ -n "${FLUSH:-}" ] && s+="$m,400,0,$uu,256;"
      done
      export MAAVO_CODE_phase_bench=$PWD/$OUT/co/$v.co
      timeout -k 5 180 ./build_gpu/maavo-run --model "$M" --prompt "$(cat bench/prompts/chat_1.txt)" --n 40 --quiet --exec window --coop --bench-window "$n" \
          --phase-bench "${s%;}" 2>&1 | grep -E "phase_bench mode|rror" > "$OUT/pb_${v}_N${n}_r${r}.txt"
    done
  done
  echo "done N=$n"
done
echo finished
