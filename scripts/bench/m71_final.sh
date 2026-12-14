#!/usr/bin/env bash
# M7.1 final batch (one GPU lock): needle F16 / int8, depth with int8 KV, large prefix replay with the blob pool.
set -u
B=build_m71_fin
scripts/bench/m71_run.sh $B needle2_f16 --mode needle --lens 32768,65536,131072 --positions 0.1,0.5,0.9 --ctx 131344 --no-mtp
scripts/bench/m71_run.sh $B needle2_i8 --mode needle --lens 32768,65536,131072 --positions 0.1,0.5,0.9 --ctx 131344 --no-mtp --kv-int8 1
LENS=4096,32768,131072 scripts/bench/m71_depth.sh $B i8 --kv-int8 1
TOOL_CHARS=60000 scripts/bench/m71_run.sh $B prefix_large2 --mode prefix --ctx 106352 --prefix-mib 2048
echo done
