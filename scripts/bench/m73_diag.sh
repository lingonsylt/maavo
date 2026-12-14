#!/usr/bin/env bash
# M7.3 timing diagnosis of the split-K attention phase: profile at 4K of the real kernel and of builds with parts removed (M73_DIAG bits, wrong results).
set -u
for B in ${BUILDS:-build_m73_v2b build_m73_d1 build_m73_d2 build_m73_d4 build_m73_d8 build_m73_v2b}; do
    scripts/bench/m73_run.sh $B diag_${TAG:-a}_$(basename $B) --mode prof --prof --lens 4096 --ctx 131344 --n 128 --kv-int8 0
done
