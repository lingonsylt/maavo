#!/bin/sh
# Builds scripts/tokenizer/llama_ref_harness.cpp against the llama.cpp Vulkan build in ref/llama.cpp
# (shared libraries, vocab-only use: no weights are ever loaded). Output: $1 (default: build/ref_harness/llama_ref_harness).
set -eu
repo=$(cd "$(dirname "$0")/../.." && pwd)
ref="$repo/ref/llama.cpp"
out="${1:-$repo/build/ref_harness/llama_ref_harness}"
mkdir -p "$(dirname "$out")"
nice -n 19 c++ -std=c++20 -O1 -DLLAMA_SHARED -DGGML_SHARED \
  -I"$ref/common" -I"$ref/vendor/nlohmann" -I"$ref/vendor" -I"$ref/include" -I"$ref/ggml/include" \
  "$repo/scripts/tokenizer/llama_ref_harness.cpp" -o "$out" \
  -L"$ref/build-vulkan/bin" -lllama-common -lllama -lggml -lggml-base \
  -Wl,-rpath,"$ref/build-vulkan/bin"
echo "$out"
