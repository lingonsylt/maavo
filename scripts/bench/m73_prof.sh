#!/usr/bin/env bash
# M7.3 phase profile (plain N=1 window passes, 128 tokens after 64 warm-up) at 4K / 32K / 128K, ctx 131344, before (build $2) and after (build $1).
#   systemd-run --user --unit=maavo-m73-prof --collect --working-directory=$PWD scripts/gpu_run.sh scripts/bench/m73_prof.sh build_m73 build_m72 [f16|auto] [suffix]
set -u
NEW=${1:-build_m73}; OLD=${2:-build_m72}; KV=${3:-f16}; SUF=${4:-}
case $KV in f16) I8=0;; auto) I8=-1;; *) I8=1;; esac
for B in $OLD $NEW; do
    scripts/bench/m73_run.sh $B prof_${KV}_$(basename $B)$SUF --mode prof --prof --lens 4096,32768,131072 --ctx 131344 --n 128 --kv-int8 $I8
done
