#!/usr/bin/env bash
# M5.2 measurement: plain vs speculative decoding (fixed k = 1, 2, 3 and adaptive) per prompt, chat template, thinking on, 256 generated tokens,
# 3 timed runs after one warm-up run (maavo-run --spec). The GPU must be free (Strata stopped).
#   scripts/bench/m52_spec.sh <tag> [maavo-run options, e.g. --mtp-vocab 0]
# Output: bench/results/m5.2/<tag>/<prompt>.txt
set -u
cd "$(dirname "$0")/../.."
tag=${1:?tag}
shift
MODEL=${MAAVO_IQ2_MODEL:-$HOME/ai/models/gguf/unsloth-qwen4/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf}
out=bench/results/m5.2/$tag
mkdir -p "$out"
for f in bench/prompts/{chat,code,math}_{1,2,3}.txt bench/mtp_study/prompts/ml_{de,zh,sv}.txt; do
    name=$(basename "$f" .txt)
    echo "== $name"
    build_gpu/maavo-run --model "$MODEL" --prompt "$(cat "$f")" --exec window --coop --spec 1,2,3,a --n 256 --runs 3 --quiet "$@" > "$out/$name.txt" 2> "$out/$name.err" || echo "FAILED $name"
done
echo done
