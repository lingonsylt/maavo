#!/usr/bin/env bash
# M10.1 items 4 and 6 (--ctx 131344 = the production KV format, int8), one lock hold (run: scripts/gpu_run.sh scripts/study/m10_1_chunk.sh <build> <stage>):
#   state  : creates the prefix states (16384, 32768, 58000 tokens of m10_corpus.txt), untimed.
#   fit    : item 6, chunk time vs chunk size at each depth: --prefill-bench 64,...,4096, 4 runs, one chunk per run (prefill chunk 4096), shader clock/power sampled by m65_run.sh.
#   churn  : item 4, MAAVO_M101_SEL dump of the selected blocks of 512 consecutive tokens at 32768 and 58000 (1 run, untimed numbers).
B=$1; STAGE=$2
cd "$(dirname "$0")/../.."
R=$PWD/bench/results/m10.1
export M65_OUT=$R/fit
CORPUS=$R/m10_corpus.txt
case $STAGE in
  state) for P in 16384 32768 58000; do
           scripts/bench/m65_run.sh $B state_$P --prefill-bench 64 --prefill-incr $P --incr-state $R/incr$P.state --bench-text $CORPUS --ctx 131344 --runs 1
         done ;;
  fit)   for P in 16384 32768 58000; do
           until awk '{exit !($1 < 3)}' /proc/loadavg; do sleep 5; n=$((n+1)); [ ${n:-0} -gt 12 ] && break; done
           scripts/bench/m65_run.sh $B fit_$P --prefill-bench 64,128,256,512,1024,2048,4096 --prefill-incr $P --incr-state $R/incr$P.state --bench-text $CORPUS --ctx 131344 --runs 4
         done ;;
  churn) for P in 32768 58000; do
           MAAVO_M101_SEL=$R/churn/sel_$P.bin scripts/bench/m65_run.sh $B churn_$P --prefill-bench 512 --prefill-incr $P --incr-state $R/incr$P.state --bench-text $CORPUS --ctx 131344 --runs 1
         done ;;
esac
