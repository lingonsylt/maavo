#!/usr/bin/env bash
set -u
scripts/bench/m73_wait_vram.sh build_m73_v11/maavo_gpu_tests window_ > bench/results/m7.3/test_window_v11.log 2>&1
scripts/bench/m73_short3.sh build_m73_refv11 build_m73_v11
