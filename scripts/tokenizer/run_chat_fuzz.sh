#!/bin/sh
# Differential fuzz of the native chat renderer vs llama.cpp's own rendering (common_chat_templates_apply, vocab only).
# Usage: scripts/tokenizer/run_chat_fuzz.sh [SEED] [N] [WORKDIR]
set -eu
repo=$(cd "$(dirname "$0")/../.." && pwd)
seed="${1:-1}"; n="${2:-5000}"; work="${3:-${TMPDIR:-/tmp}/maavo_chat_fuzz}"
model="$(ls "$HOME"/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-IQ4_XS/*00001-of-00002.gguf | head -n 1)"
mkdir -p "$work"
python3 -I "$repo/scripts/tokenizer/gen_chat_fuzz.py" "$work/c.jsonl" "$seed" "$n"
"$repo/build/linux-release/maavo-tokenize" -m "$model" --chat-jsonl "$work/c.jsonl" > "$work/mine.txt" 2>/dev/null
"$repo/build/ref_harness/llama_ref_harness" "$model" chat-jsonl "$work/c.jsonl" > "$work/ref.txt" 2>/dev/null
total=$(wc -l < "$work/c.jsonl"); errs=$(grep -c '^ERROR$' "$work/ref.txt" || true)
if cmp -s "$work/mine.txt" "$work/ref.txt"; then
  echo "chat fuzz seed=$seed: $total conversations identical ($errs of them refused by llama.cpp, refused by us too)"
else
  echo "chat fuzz seed=$seed: DIFFERENCES"
  paste -d'\n' "$work/mine.txt" "$work/ref.txt" | awk 'NR%2==1{a=$0;next}{if(a!=$0)print NR/2": mine="substr(a,1,60)" ref="substr($0,1,60)}' | head
  exit 1
fi
