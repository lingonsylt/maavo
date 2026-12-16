#!/usr/bin/env bash
# M10.1 items 4 and 6 and the zero-copy block read test as ONE lock hold: scripts/gpu_run.sh scripts/study/m10_1_chunk_all.sh build_m101
cd "$(dirname "$0")/../.."
B=$1
R=$PWD/bench/results/m10.1
for st in state fit churn; do scripts/study/m10_1_chunk.sh $B $st; done
{ echo "uptime: $(uptime)"; $B/study/m10_1_zc_blocks; echo "uptime: $(uptime)"; } > $R/zc_blocks.txt 2>&1
rm -f $R/incr16384.state $R/incr32768.state $R/incr58000.state
