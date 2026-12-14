#!/usr/bin/env bash
# M6.2 batched prefill speed table. Run through the GPU lock as one batch:
#   scripts/gpu_run.sh scripts/bench/m6_2_prefill.sh <build dir> <tag> [iq4xs|iq2xxs|both] [extra maavo-run args]
# LENS (env, default 4096,16384,32768) lists the prompt lengths; RUNS (env, default 3). Writes bench/results/m6.2/prefill_speed_<model>_<tag>.log
set -u
B=${1:-build_m61}
TAG=${2:-run}
WHICH=${3:-iq4xs}
shift 3 2>/dev/null
OUT=bench/results/m6.2
mkdir -p $OUT
IQ4=$(ls $HOME/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf)
IQ2=$HOME/ai/models/gguf/unsloth-qwen4/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf
LENS=${LENS:-4096,16384,32768}
RUNS=${RUNS:-3}
CTX=${CTX:-}
if [ "$WHICH" = iq4xs ] || [ "$WHICH" = both ]; then
  $B/maavo-run --model "$IQ4" --exec window --experts cache --cache-profile bench/results/m2.3/expert_profile_iq4xs.bin --prefill batched --prefill-prof --prefill-bench $LENS --runs $RUNS $CTX "$@" > $OUT/prefill_speed_iq4xs_cache_$TAG.log 2>&1
  echo "iq4xs exit $?"
fi
if [ "$WHICH" = iq2xxs ] || [ "$WHICH" = both ]; then
  $B/maavo-run --model "$IQ2" --exec window --experts vram --prefill batched --prefill-prof --prefill-bench $LENS --runs $RUNS $CTX "$@" > $OUT/prefill_speed_iq2xxs_vram_$TAG.log 2>&1
  echo "iq2xxs exit $?"
fi
