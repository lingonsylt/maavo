#!/usr/bin/env bash
# M3.3: one persistent decode run with --prof; prints the decode line and the phase table. usage: m3_3_prof.sh [n=64] [prompt=chat_1]
M=${MAAVO_MODEL:-$HOME/ai/models/gguf/unsloth-qwen4/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf}
build_gpu/maavo-run --model "$M" --prompt "$(cat bench/prompts/${2:-chat_1}.txt)" --n ${1:-64} --ids --quiet --exec persistent --coop --prof 2>&1 | grep -E "decode:|^  |phase profile|per-workgroup" 
