#!/usr/bin/env bash
# M7.11: quick.sh A/B in one session, interleaved: <head build> and <final build>, <reps> rounds, each run under the RAM sampler (scripts/bench/m711_ram.py).
#   scripts/bench/m711_ab.sh <head build dir> <final build dir> <reps> <out dir>
# Output: <out dir>/{head,final}_<i>.{tsv,out}, the sampler summaries and bench/results/quick/m711ab_{head,final}_<i>/.
set -u
cd "$(dirname "$0")/../.."
HEAD_B=${1:?head build dir}; FIN_B=${2:?final build dir}; REPS=${3:-2}; OUT=${4:?out dir}
mkdir -p "$OUT"
for i in $(seq 1 "$REPS"); do
  for v in head final; do
    B=$HEAD_B; [ $v = final ] && B=$FIN_B
    echo "== $v $i $(date +%T)"
    python3 scripts/bench/m711_ram.py "$OUT/${v}_$i" -- scripts/bench/quick.sh "$B" "m711ab_${v}_$i" > "$OUT/${v}_$i.sampler.txt" 2>&1
    echo "exit $?"; grep -E "swap used|MemAvailable" "bench/results/quick/m711ab_${v}_$i/info.txt" | head -2
  done
done
