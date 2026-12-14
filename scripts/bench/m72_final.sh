#!/usr/bin/env bash
# M7.2 measurement batch (hold the GPU lock for the whole call):
#   systemd-run --user --unit=maavo-m72-final --collect --working-directory=$PWD scripts/gpu_run.sh scripts/bench/m72_final.sh [build dir]
set -u
B=${1:-build_m72}
LENS=4096,32768,131072 CTX=131344 N=256 RUNS=2 scripts/bench/m72_depth.sh $B depth_auto
LENS=4096,32768,131072 CTX=131344 N=256 RUNS=2 scripts/bench/m72_depth.sh $B depth_f16 --kv-int8 0
LENS=4096,32768,131072 CTX=131344 N=256 RUNS=2 scripts/bench/m72_depth.sh $B depth_i8 --kv-int8 1
scripts/bench/m72_run.sh $B needle_auto --mode needle --lens 32768,65536,131072 --positions 0.1,0.5,0.9 --ctx 131344 --no-mtp --n 256
scripts/bench/m72_run.sh $B needle_f16 --mode needle --lens 32768,65536,131072 --positions 0.1,0.5,0.9 --ctx 131344 --no-mtp --n 256 --kv-int8 0
TOOL_CHARS=10000 EXTEND=1 scripts/bench/m72_run.sh $B prefix_small_extend --mode prefix --ctx 26352 --prefix-mib 1024 --kv-int8 0
TOOL_CHARS=60000 scripts/bench/m72_run.sh $B prefix_large --mode prefix --ctx 106352 --prefix-mib 2048 --kv-int8 0
