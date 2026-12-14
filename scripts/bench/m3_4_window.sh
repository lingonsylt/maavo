#!/usr/bin/env bash
# M3.4: per-pass time of the window kernel for N = 1..4 (each run replays the 64-token greedy generation of the prompt in windows
# of N tokens; the output also checks that every window argmax equals the sequential id). usage: m3_4_window.sh <model.gguf> <outdir> [runs=5] [prompts="chat_1"] [gen=96]
set -u
M=$1; OUT=$2; RUNS=${3:-5}; PROMPTS=${4:-chat_1}; GEN=${5:-96}
mkdir -p "$OUT"
{ echo "# date: $(date -Is)"; echo "# loadavg: $(cat /proc/loadavg)"; } > "$OUT/env.txt"
for b in $PROMPTS; do
  for n in 1 2 3 4; do
    for r in $(seq 1 "$RUNS"); do
      build_gpu/maavo-run --model "$M" --prompt "$(cat bench/prompts/$b.txt)" --n "$GEN" --quiet --exec window --coop --bench-window $n \
        2>&1 | grep -E "^window" > "$OUT/${b}_N${n}_$r.txt"
      echo "loadavg after ${b} N=$n run $r: $(cat /proc/loadavg)" >> "$OUT/env.txt"
    done
  done
done
echo done > "$OUT/DONE"
