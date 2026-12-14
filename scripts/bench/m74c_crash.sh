#!/usr/bin/env bash
# M7.4c: the M7.3 crash repro ("token id outside the vocabulary", 32K F16 depth mode, reset -> regrow -> batched prefill) on the static-aliasing engine.
# Paths: A split-K build, --cache-reserve 524 (the M7.3 repro, REPS runs); B split-K, default reserve (REPS); C SPLIT=0 build (M7.2 attention path), reserve 524 (REPS); D reserve sweep 516 520 528 536 544 (1 run each).
#   scripts/gpu_run.sh scripts/bench/m74c_crash.sh <split-K build> <SPLIT=0 build>      logs: bench/results/m7.3/crash_<build>_<tag>_<n>.log, summary bench/results/m7.4c/crash_summary.txt
set -u
cd "$(dirname "$0")/../.."
B=${1:-build_m74c}; B0=${2:-build_m74c_s0}; REPS=${REPS:-3}
S=bench/results/m7.4c/crash_summary.txt; : > $S
run() {   # build tag extra...
  local b=$1 tag=$2; shift 2
  scripts/bench/m73_run.sh $b crash_${b}_${tag} --mode depth --lens 32768 --ctx 131344 --n 256 --runs 2 --kv-int8 0 "$@"
  local f=bench/results/m7.3/crash_${b}_${tag}.log
  echo "$b $tag $*: $(grep -c 'token id outside\|0x7fffffff\|FAILED\|fault' $f) error lines, $(grep -E '^exit' $f | tail -1)" | tee -a $S
}
for r in $(seq 1 $REPS); do run $B A_res524_$r --cache-reserve 524; done
for r in $(seq 1 $REPS); do run $B B_default_$r; done
for r in $(seq 1 $REPS); do run $B0 C_split0_res524_$r --cache-reserve 524; done
for res in 516 520 528 536 544; do run $B D_res${res} --cache-reserve $res; done
