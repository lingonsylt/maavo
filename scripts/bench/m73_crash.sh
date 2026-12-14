#!/usr/bin/env bash
# M7.3: reproduce the 32K F16 depth abort ("token id outside the vocabulary" in plain run 2 after the reset / KV regrow), split-K vs SPLIT=0, same engine source
set -u
for B in ${BUILDS:-build_m73_v7 build_m73_refv6}; do
  for r in $(seq 1 ${REPS:-2}); do
    scripts/bench/m73_run.sh $B crash_$(basename $B)${TAGSUF:-}_$r --mode depth --lens 32768 --ctx 131344 --n 256 --runs 2 --kv-int8 0 ${EXTRA:-}
  done
done
