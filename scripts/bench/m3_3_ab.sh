#!/usr/bin/env bash
# M3.3: repeated persistent-decode runs of one prompt; prints decode tok/s of each run, then the min / median / max.
# usage: m3_3_ab.sh <label> [runs=5] [n=64] [prompt=chat_1] [extra maavo-run args]
set -u
LABEL=$1; RUNS=${2:-5}; N=${3:-64}; P=${4:-chat_1}; shift 4 2>/dev/null || shift $#
M=${MAAVO_MODEL:-$HOME/ai/models/gguf/unsloth-qwen4/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf}
vals=()
for r in $(seq 1 "$RUNS"); do
  python3 scripts/bench/arm_hashes.py build_gpu/maavo-run || exit 1
  out=$(build_gpu/maavo-run --model "$M" --prompt "$(cat bench/prompts/$P.txt)" --n "$N" --ids --quiet --exec persistent --coop "$@" 2>&1)
  v=$(echo "$out" | grep -oE 'decode: [0-9]+ tokens in [0-9.]+ s = [0-9.]+' | grep -oE '[0-9.]+$')
  ids=$(echo "$out" | grep '^ids:' | md5sum | cut -c1-8)
  vals+=("$v")
  echo "$LABEL run $r: $v tok/s ids-md5 $ids"
done
printf '%s\n' "${vals[@]}" | sort -n | awk -v l="$LABEL" '{a[NR]=$1} END{printf "%s: n=%d min %.2f median %.2f max %.2f\n", l, NR, a[1], a[int((NR+1)/2)], a[NR]}'
