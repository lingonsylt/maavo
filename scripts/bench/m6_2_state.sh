#!/usr/bin/env bash
# M6.2: final-state comparison (batched vs teacher-forced prefill) and greedy divergence analysis per prompt file. Run through the GPU lock:
#   scripts/gpu_run.sh scripts/bench/m6_2_state.sh <build dir> <iq4xs|iq2xxs> <out dir> [n tokens] [prompt names...]
set -u
B=$1; WHICH=$2; OUT=$3; N=${4:-64}
shift 4 2>/dev/null
mkdir -p $OUT
if [ "$WHICH" = iq4xs ]; then
  MODEL=$(ls $HOME/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf)
  EXTRA=(--experts cache --cache-profile bench/results/m2.3/expert_profile_iq4xs.bin)
else
  MODEL=$HOME/ai/models/gguf/unsloth-qwen4/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf
  EXTRA=(--experts vram)
fi
names=("$@")
[ ${#names[@]} -eq 0 ] && names=($(ls bench/prompts/*.txt | xargs -n1 basename | sed 's/\.txt$//'))
for nm in "${names[@]}"; do
  $B/maavo-run --model "$MODEL" --exec window "${EXTRA[@]}" --prefill batched --cmp-state --prompt "$(cat bench/prompts/$nm.txt)" --n $N --quiet > $OUT/state_${WHICH}_$nm.log 2>&1
  echo "$nm exit $?"
done
