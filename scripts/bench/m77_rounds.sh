#!/usr/bin/env bash
# M7.7: cost of a fixed-k speculative round at depth (draft ms + verify ms per round, committed per round, cache misses). Hold the GPU lock for the whole batch:
#   scripts/gpu_run.sh scripts/bench/m77_rounds.sh <build dir> <tag> "<k list>" "<lens>" <ctx> <kv-int8> [runs] [extra args...]
set -u
B=$1; TAG=$2; KS=$3; LENS=$4; CTX=$5; KV=$6; RUNS=${7:-3}; shift 7 2>/dev/null || shift $#
for k in $KS; do
  scripts/bench/m77_run.sh $B rounds_${TAG}_k$k --mode depth --lens $LENS --ctx $CTX --n 256 --runs $RUNS --kv-int8 $KV --no-plain --fixk $k "$@"
  grep -E "^  L=|rounds:|cache \[|DEPTH" bench/results/m7.7/rounds_${TAG}_k$k.log | cut -c1-420 | sed "s/^/k=$k /"
done
