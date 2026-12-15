#!/usr/bin/env bash
# M7.10: per-WG work time of the GDN step phase (kind 7), N=1 and N=3, 4K. Hold the GPU lock: scripts/gpu_run.sh scripts/bench/m710_wg.sh <build dir> <tag>
set -u
B=$1; TAG=$2
for n in 1 3; do
  MAAVO_WG_KIND=7 scripts/bench/m78_run.sh $B/maavo-long m710_${TAG}_n$n --mode passes --prof --lens 4096 --ns $n --runs 2 --n 128 --warm 32 --ctx 8192
  mv bench/results/m7.8/m710_${TAG}_n$n.log bench/results/m7.10/
done
