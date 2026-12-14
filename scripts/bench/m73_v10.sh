#!/usr/bin/env bash
set -u
W=scripts/bench/m73_wait_vram.sh
$W build_m73_v10/maavo_gpu_tests window_ > bench/results/m7.3/test_window_v10.log 2>&1
for B in build_m73_refv6 build_m73_v10; do
  scripts/bench/m73_run.sh $B prof2_f16_$(basename $B) --mode prof --prof --lens 128,4096 --ctx 4352 --n 128 --kv-int8 0
done
BUILDS=build_m73_v10 REPS=1 scripts/bench/m73_crash.sh
