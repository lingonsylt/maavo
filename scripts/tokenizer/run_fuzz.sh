#!/bin/sh
# Differential fuzz: maavo-tokenize vs llama.cpp (libllama, vocab-only) over generated inputs.
# Usage: scripts/tokenizer/run_fuzz.sh [SEED] [N_RANDOM] [WORKDIR]
set -eu
repo=$(cd "$(dirname "$0")/../.." && pwd)
seed="${1:-1}"; n="${2:-300000}"; work="${3:-${TMPDIR:-/tmp}/maavo_fuzz}"
model="$(ls "$HOME"/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-IQ4_XS/*00001-of-00002.gguf | head -n 1)"
mine="$repo/build/linux-release/maavo-tokenize"; ref="$repo/build/ref_harness/llama_ref_harness"
mkdir -p "$work"
python3 -I "$repo/scripts/tokenizer/gen_fuzz.py" "$work/f" "$seed" "$n"
rc=0
for set in allcpt random; do
  for ps in 1 0; do
    flag=""; [ "$ps" = 0 ] && flag="--no-parse-special"
    "$mine" -m "$model" --batch-hex "$work/f.$set.hex" $flag > "$work/mine.$set.$ps" 2>/dev/null
    "$ref" "$model" batch-hex "$work/f.$set.hex" "$ps" > "$work/ref.$set.$ps" 2>/dev/null
    recs=$(wc -l < "$work/f.$set.hex")
    if cmp -s "$work/mine.$set.$ps" "$work/ref.$set.$ps"; then
      echo "$set parse_special=$ps: $recs records identical"
    else
      rc=1
      echo "$set parse_special=$ps: DIFFERENCES, first lines:"
      diff "$work/mine.$set.$ps" "$work/ref.$set.$ps" | head -n 6
    fi
  done
done
exit $rc
