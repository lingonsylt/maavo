#!/usr/bin/env bash
# M5.2: teacher-forced acceptance of the GPU MTP draft over the M5.1 greedy sequences (prompt + 720 generated tokens, UD-IQ2_XXS), the counterpart of the CPU study.
#   scripts/bench/m52_study.sh <tag> [maavo-run options, e.g. --mtp-vocab 0]
set -u
cd "$(dirname "$0")/../.."
tag=${1:?tag}
shift
MODEL=${MAAVO_IQ2_MODEL:-$HOME/ai/models/gguf/unsloth-qwen4/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf}
out=bench/results/m5.2/study_$tag
mkdir -p "$out"
for n in chat_1 chat_2 chat_3 code_1 code_2 code_3 math_1 math_2 math_3 ml_de ml_zh ml_sv; do
    pl=$(wc -w < bench/results/m5.1/tokens/gen_$n.ids)
    echo "== $n (prompt $pl tokens)"
    build_gpu/maavo-run --model "$MODEL" --mtp-study bench/results/m5.1/ud-iq2_xxs/cache/gen_$n.ids --study-from $pl --quiet "$@" > "$out/$n.txt" 2> "$out/$n.err" || echo "FAILED $n"
done
echo done
