#!/usr/bin/env bash
# M7.3 decode-at-depth (plain + speculative), same settings as m72_depth.sh, log in bench/results/m7.3/depth_<tag>.log. Hold the GPU lock:
#   scripts/gpu_run.sh scripts/bench/m73_depth.sh <build dir> <tag> [extra maavo-long args]
set -u
B=${1:-build_m73}; TAG=${2:-base}; shift 2
LENS=${LENS:-4096,32768,131072} CTX=${CTX:-131344}
scripts/bench/m73_run.sh $B depth_$TAG --mode depth --lens $LENS --ctx $CTX --n ${N:-256} --runs ${RUNS:-2} "$@"
