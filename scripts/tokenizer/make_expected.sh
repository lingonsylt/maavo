#!/bin/sh
# Regenerates the expected outputs of the tokenizer and chat-template parity tests from llama.cpp itself
# (ref/llama.cpp build-vulkan: llama-tokenize and scripts/tokenizer/llama_ref_harness, both vocab-only, no weights).
# Usage: scripts/tokenizer/make_expected.sh [MODEL_SHARD1.gguf]
# Writes next to the inputs in tests/fixtures/tokenizer/:
#   cases/NAME.ids            llama-tokenize --ids (parse_special on)     cases/NAME.ids_nospecial (--no-parse-special)
#   cases/NAME.pieces         llama-tokenize without --ids (parse_special on), raw bytes
#   corpus/NAME.ids           ids of bench/corpus/NAME.txt
#   chat/NAME.expected.txt    llama.cpp's own chat rendering (or "ERROR: ..." when its template raises)
#   chat/NAME.expected.ids    ids of that rendering (parse_special on); absent for errors
#   eog_ids.txt, vocab_info.txt
set -eu
repo=$(cd "$(dirname "$0")/../.." && pwd)
model="${1:-$(ls "$HOME"/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-IQ4_XS/*00001-of-00002.gguf | head -n 1)}"
bin="$repo/ref/llama.cpp/build-vulkan/bin"
tokenize="$bin/llama-tokenize"
harness="$repo/build/ref_harness/llama_ref_harness"
[ -x "$harness" ] || "$repo/scripts/tokenizer/build_ref_harness.sh" >/dev/null
fx="$repo/tests/fixtures/tokenizer"
mkdir -p "$fx/corpus"
export LD_LIBRARY_PATH="$bin"

for f in "$fx"/cases/*.bin; do
  n=$(basename "$f" .bin)
  "$tokenize" -m "$model" -f "$f" --no-escape --ids 2>/dev/null > "$fx/cases/$n.ids"
  "$tokenize" -m "$model" -f "$f" --no-escape --ids --no-parse-special 2>/dev/null > "$fx/cases/$n.ids_nospecial"
  "$tokenize" -m "$model" -f "$f" --no-escape 2>/dev/null > "$fx/cases/$n.pieces"
done
for f in "$repo"/bench/corpus/*.txt; do
  n=$(basename "$f" .txt)
  "$tokenize" -m "$model" -f "$f" --no-escape --ids 2>/dev/null > "$fx/corpus/$n.ids"
done
tmp=$(mktemp)
for f in "$fx"/chat/*.json; do
  n=$(basename "$f" .json)
  "$harness" "$model" chat "$f" 2>/dev/null > "$fx/chat/$n.expected.txt" || true
  rm -f "$fx/chat/$n.expected.ids"
  if ! head -c 6 "$fx/chat/$n.expected.txt" | grep -q '^ERROR:'; then
    "$harness" "$model" tokenize-file "$fx/chat/$n.expected.txt" 1 2>/dev/null > "$fx/chat/$n.expected.ids"
  fi
done
rm -f "$tmp"
"$harness" "$model" eog 2>/dev/null > "$fx/eog_ids.txt"
"$harness" "$model" info 2>/dev/null > "$fx/vocab_info.txt"
echo "done: $(ls "$fx"/cases/*.bin | wc -l) cases, $(ls "$fx"/chat/*.json | wc -l) conversations"
