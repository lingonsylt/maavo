#!/usr/bin/env bash
# usage: m3_7_prof.sh <co|default> <N> [prompt] [grep-pattern]   -> --prof phase table of a replay (per-phase us per pass)
CO=$1; N=$2; P=${3:-chat_1}; PAT=${4:-.}
M=${MAAVO_MODEL:-$HOME/ai/models/gguf/unsloth-qwen4/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf}
if [ "$CO" = default ]; then unset MAAVO_CODE_decode_window; else export MAAVO_CODE_decode_window=$CO; fi
./build_gpu/maavo-run --model "$M" --prompt "$(cat bench/prompts/$P.txt)" --n 96 --quiet --exec window --coop --bench-window $N --prof 2>&1 | awk '/phase profile/{f=1} f' | sed -n '/us\/each/,/total/p' | grep -E "$PAT"
