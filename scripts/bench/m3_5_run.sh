#!/usr/bin/env bash
# M3.5 helper: build a decode_window code object variant, and run the replay bench / logit hash against it.
#   m3_5_run.sh build <name> [-DFOO=1 ...]     -> $OUTDIR/<name>.co (also prints resource usage lines)
#   m3_5_run.sh hash  <name|default> [prompt]  -> logit hash for N=1..4 (variant code object via MAAVO_CODE_decode_window)
#   m3_5_run.sh time  <name|default> <N> [prompt] [gen=96] -> bench line(s)
#   m3_5_run.sh prof  <name|default> <N> [prompt] -> full profile
set -eu
OUT=${OUTDIR:-$PWD/bench/results/scratch/v}
ROCM=${MAAVO_ROCM:-$HOME/.local/opt/rocm-sdk-7.13}
MODEL=${MODEL:-$HOME/ai/models/gguf/unsloth-qwen4/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf}
cmd=$1; shift
case $cmd in
build)
  name=$1; shift; mkdir -p "$OUT"
  "$ROCM/bin/hipcc" --offload-arch=gfx1101 --genco -O3 -std=c++20 --rocm-path="$ROCM" --rocm-device-lib-path="$ROCM/lib/llvm/amdgcn/bitcode" \
    -Isrc -Rpass-analysis=kernel-resource-usage "$@" -o "$OUT/$name.co" src/kernels/hip/decode_window.hip 2>&1 \
    | grep -E "Function Name|VGPRs:|ScratchSize|error" | sed -e 's/.*remark: *//' -e 's/ \[-Rpass.*//' | paste -sd' ' | sed 's/Function Name/\nFunction Name/g'
  echo "$OUT/$name.co" ;;
hash|time|prof)
  name=$1; shift
  if [ "$cmd" = hash ]; then ns="1 2 3 4"; prompt=${1:-chat_1}; else ns=$1; prompt=${2:-chat_1}; fi
  gen=96; [ "$cmd" = time ] && gen=${3:-96}
  [ "$name" != default ] && export MAAVO_CODE_decode_window="$OUT/$name.co"
  for n in $ns; do
    case $cmd in
      hash) build_gpu/maavo-run --model "$MODEL" --prompt "$(cat bench/prompts/$prompt.txt)" --n 96 --quiet --exec window --coop --bench-window $n --hash-logits 2>&1 | grep -E "logit hash|mismatch|argmax ids" ;;
      time) build_gpu/maavo-run --model "$MODEL" --prompt "$(cat bench/prompts/$prompt.txt)" --n $gen --quiet --exec window --coop --bench-window $n 2>&1 | grep -E "ms per pass|mismatch" ;;
      prof) build_gpu/maavo-run --model "$MODEL" --prompt "$(cat bench/prompts/$prompt.txt)" --n 96 --quiet --exec window --coop --bench-window $n --prof 2>&1 | sed -n '/^window N=.*phase profile/,$p' ;;
    esac
  done ;;
esac
