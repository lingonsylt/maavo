#!/usr/bin/env bash
# M3.7 exactness check: logit hash (FNV-1a of the logits of replay positions 0..83) + argmax mismatches for N=1..4 on chat_1 / code_1 / math_1.
# usage: m3_7_hash.sh [code_object.co|default] [prompts] [Ns]
# M3.6 reference hashes (docs/reports/task_m3.6_report.md): chat_1 f61d92e2c0a6f839, code_1 ccdc8f9e4a2efeb5, math_1 a873629f6b1f9175
set -u
CO=${1:-default}; PROMPTS=${2:-chat_1,code_1,math_1}; NS=${3:-1,2,3,4}
M=${MAAVO_MODEL:-$HOME/ai/models/gguf/unsloth-qwen4/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf}
if [ "$CO" = default ]; then unset MAAVO_CODE_decode_window; else export MAAVO_CODE_decode_window=$CO; fi
for p in ${PROMPTS//,/ }; do for n in ${NS//,/ }; do
  out=$(./build_gpu/maavo-run --model "$M" --prompt "$(cat bench/prompts/$p.txt)" --n 96 --quiet --exec window --coop --bench-window $n --hash-logits 2>&1)
  h=$(echo "$out" | grep -o "logit hash.*" | awk '{print $NF}'); mm=$(echo "$out" | grep -o "([0-9]* mismatches)"); ms=$(echo "$out" | grep -o "median [0-9.]*" | tail -1)
  echo "$p N=$n hash=${h:-FAIL} $mm $ms $(echo "$out" | grep -o 'timed out' | head -1)"
done; done
