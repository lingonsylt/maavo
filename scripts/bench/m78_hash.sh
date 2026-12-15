#!/usr/bin/env bash
# M7.8 exactness check on UD-IQ4_XS (expert cache mode): FNV-1a hash of the logits of replay positions 0..83 plus argmax mismatches, window code object variants.
#   scripts/gpu_run.sh scripts/bench/m78_hash.sh <build dir> <co|default> [prompts] [Ns]       (one line per prompt x N)
# Compare the hashes of a variant against the base code object built from the same source tree (bit-exact means identical hashes).
set -u
B=$1; CO=${2:-default}; PROMPTS=${3:-chat_1,code_1,math_1}; NS=${4:-1,2,3,4}
IQ4=$(ls $HOME/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf | head -1)
if [ "$CO" = default ]; then unset MAAVO_CODE_decode_window; else export MAAVO_CODE_decode_window=$CO; fi
for p in ${PROMPTS//,/ }; do for n in ${NS//,/ }; do
  out=$(scripts/bench/m73_wait_vram.sh $B/maavo-run --model "$IQ4" --cache-profile bench/results/m2.3/expert_profile_iq4xs.bin --prompt "$(cat bench/prompts/$p.txt)" --n 96 --quiet --exec window --coop --bench-window $n --hash-logits 2>&1)
  h=$(echo "$out" | grep -o "logit hash.*" | awk '{print $NF}'); mm=$(echo "$out" | grep -o "([0-9]* mismatches)")
  echo "$CO $p N=$n hash=${h:-FAIL} $mm $(echo "$out" | grep -o 'timed out' | head -1)"
done; done
