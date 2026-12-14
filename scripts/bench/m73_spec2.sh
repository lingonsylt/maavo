#!/usr/bin/env bash
# M7.3: gpu spec_ tests on refv16 (no split-K) and v16 (split-K), same tree incl. M7.4b's engine changes: is the v16 memory fault split-K or engine?
set -u
O=bench/results/m7.3/v16
for B in build_m73_refv16 build_m73_v16; do
  scripts/gpu_run.sh $B/maavo_gpu_tests spec_ > $O/test_spec_$(basename $B).log 2>&1; echo "exit $?" >> $O/test_spec_$(basename $B).log
done
