#!/usr/bin/env bash
# M7.1: 128K needles with a 256-token answer budget (the first run cut the answer at 24 tokens), F16 and int8 KV.
set -u
B=build_m71_n2
scripts/bench/m71_run.sh $B needle3_f16 --mode needle --lens 131072 --positions 0.1,0.9 --ctx 131344 --no-mtp --n 256
scripts/bench/m71_run.sh $B needle3_i8 --mode needle --lens 131072 --positions 0.1,0.9 --ctx 131344 --no-mtp --n 256 --kv-int8 1
