#!/usr/bin/env bash
# M5.5: DraftController tuning / final measurement, UD-IQ4_XS + updated MTP file, window mode, expert cache, V = 32768, 256 tokens, 3 runs (median).
# One batch through the GPU lock:  scripts/gpu_run.sh scripts/bench/m55_tune.sh <tag> <spec list> <temp (0 or 0.7)> [prompt names...]
#   spec list: maavo-run --spec syntax, e.g. 1,2,3,a,a:0.5:0.98:0 ("a:<ucb>:<decay>:<explore_every>:<kmax>")
# Output: bench/results/m5.5/<tag>/<prompt>.txt
set -u
cd "$(dirname "$0")/../.."
BIN=${MAAVO_RUN:-build_m55/maavo-run}
tag=${1:?tag}; specs=${2:?spec list}; temp=${3:?0 or 0.7}
shift 3
prompts=("$@")
[ ${#prompts[@]} -eq 0 ] && prompts=(chat_1 chat_2 chat_3 code_1 code_2 code_3 math_1 math_2 math_3 ml_de ml_sv ml_zh)
MTPF=${MTP_FILE:-$HOME/ai/models/gguf/unsloth-qwen4/MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf}
MODEL=$(ls ~/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-IQ4_XS/*00001-of-00002.gguf | head -1)
PROFILE=bench/results/m2.3/expert_profile_iq4xs.bin
out=bench/results/m5.5/$tag
mkdir -p "$out"
echo "model $MODEL mtp $MTPF specs $specs temp $temp" > "$out/info.txt"
samp=()
[ "$temp" != "0" ] && samp=(--temp "$temp" --top-p 0.95 --seed 1)
for name in "${prompts[@]}"; do
    f=bench/prompts/$name.txt; [ -f "$f" ] || f=bench/mtp_study/prompts/$name.txt
    echo "== $name"
    $BIN --model "$MODEL" --prompt "$(cat "$f")" --exec window --coop --experts cache --cache-profile "$PROFILE" --spec "$specs" --n 256 --runs 3 --quiet --mtp-file "$MTPF" "${samp[@]}" > "$out/$name.txt" 2> "$out/$name.err" || echo "FAILED $name"
done
echo done
