#!/usr/bin/env bash
# M3.2: ops vs persistent greedy ids + decode tok/s on bench/prompts/*.txt.
# usage: m3_2_compare.sh <model.gguf> <outdir> [runs=3] [n=64]
set -u
M=$1; OUT=$2; RUNS=${3:-3}; N=${4:-64}
mkdir -p "$OUT"
for p in bench/prompts/*.txt; do
  b=$(basename "$p" .txt)
  for mode in ops persistent; do
    extra=""; [ "$mode" = persistent ] && extra="--coop"
    for r in $(seq 1 "$RUNS"); do
      build_gpu/maavo-run --model "$M" --prompt "$(cat "$p")" --n "$N" --ids --quiet --exec $mode $extra \
        > "$OUT/${b}_${mode}_$r.txt" 2>&1
    done
  done
done
echo done > "$OUT/DONE"
