#!/usr/bin/env bash
# M7.3: attention phase vs context length below 2048 (cells grow with the position there; above, every token has 2051 cells), per-head (SPLIT=0) vs split-K
set -u
for B in ${BUILDS:-build_m73_refv6 build_m73_v9}; do
  scripts/bench/m73_run.sh $B xover_f16_$(basename $B) --mode prof --prof --lens ${LENS:-128,256,512,1024,1536,2040} --ctx 4352 --n 128 --kv-int8 0
done
