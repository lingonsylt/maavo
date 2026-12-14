#!/usr/bin/env bash
# M7.3 v16 (nsel loaded once per attention phase, n1 spills back to 55): window + spec GPU tests, then the 3-prompt short A/B refv16 / v12 / v16 in one session.
#   systemd-run --user ... scripts/bench/m73_v16.sh   (takes the GPU lock per section)
set -u
L=scripts/gpu_run.sh
O=bench/results/m7.3/v16; mkdir -p $O
$L build_m73_v16/maavo_gpu_tests window_ > $O/test_window.log 2>&1; echo "window exit $?" >> $O/test_window.log
$L build_m73_v16/maavo_gpu_tests spec_ > $O/test_spec.log 2>&1; echo "spec exit $?" >> $O/test_spec.log
for B in build_m73_refv16 build_m73_v12 build_m73_v16; do rm -rf bench/results/m7.3/short3_$(basename $B); done
$L scripts/bench/m73_short3.sh build_m73_refv16 build_m73_v12 build_m73_v16
