#!/usr/bin/env bash
# M11.1: builds llama.cpp's vision encoder for the CPU from a private copy of the reference source (the reference tree itself is only read).
#   scripts/study/m11_1_build_mtmd.sh [LLAMA_SOURCE]     default: ref/llama.cpp of the main checkout
# Results in build/m11_1_mtmd/out: mtmd_dump and image_logits (M11.3b)
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
src=${1:-$(dirname "$(git -C "$root" rev-parse --path-format=absolute --git-common-dir)")/ref/llama.cpp}
[ -f "$src/tools/mtmd/models/qwen3vl.cpp" ] || { echo "unavailable: $src is not the llama.cpp reference source" >&2; exit 1; }
work=$root/build/m11_1_mtmd
mkdir -p "$work/src"
rsync -a --delete --exclude '/build*' "$src/" "$work/src/"
cmake -S "$root/scripts/study/m11_1_mtmd" -B "$work/out" -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLAMA_SRC="$work/src"
nice -n 19 ionice -c 3 cmake --build "$work/out" --target mtmd_dump image_logits -j4
