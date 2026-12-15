#!/usr/bin/env bash
# M7.10: sample the GPU shader clock (hwmon freq1) and power while a maavo-long passes run executes. Hold the GPU lock.
set -u
B=$1
H=$(ls -d /sys/class/drm/card1/device/hwmon/hwmon*)
( while true; do echo "$(cat $H/freq1_input) $(cat $H/power1_average)"; sleep 0.05; done > bench/results/m7.10/clk_samples.txt ) &
SP=$!
scripts/bench/m78_run.sh $B/maavo-long m710_clk --mode passes --lens 4096 --ns 1 --runs 2 --n 128 --warm 32 --ctx 8192
mv bench/results/m7.8/m710_clk.log bench/results/m7.10/
kill $SP
