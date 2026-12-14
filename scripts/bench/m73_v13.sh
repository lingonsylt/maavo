#!/usr/bin/env bash
# narrow checks of v13: window tests, the two parity cases that hit the barrier timeout with v12, the 32K F16 reset/regrow repro
set -u
W=scripts/bench/m73_wait_vram.sh; P=scripts/bench/m73_parity.sh
$W build_m73_v13/maavo_gpu_tests window_ > bench/results/m7.3/test_window_v13.log 2>&1
$W $P build_m73_v13 build_m73_refv13 4096 1 0
$W $P build_m73_v13 build_m73_refv13 32768 1 1
BUILDS=build_m73_v13 REPS=1 scripts/bench/m73_crash.sh
