#!/usr/bin/env bash
# M7.6 same-session A/B: alternate quick.sh on two builds. scripts/bench/m76_ab.sh <tag> <buildA> <buildB> [rounds=2]
set -u
cd "$(dirname "$0")/../.."
tag=$1; A=$2; B=$3; R=${4:-2}
for i in $(seq 1 $R); do
  for b in $A $B; do scripts/bench/quick.sh $b ab_${tag}_${b}_r$i > /dev/null 2>&1; done
done
for i in $(seq 1 $R); do for b in $A $B; do echo "== $b r$i"; sed -n '/^short prompt/,/median over/p;/^decode at depth/,$p' bench/results/quick/ab_${tag}_${b}_r$i/summary.txt | grep -E "chat|code|math|median"; done; done
