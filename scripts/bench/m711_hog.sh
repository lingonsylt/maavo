#!/usr/bin/env bash
# M7.11: an engine open (short quick run) while a helper process of this script holds <MiB> of anonymous memory, to see what a lower MemAvailable at the start costs (swap, open time).
#   scripts/bench/m711_hog.sh <build dir> <hog MiB> <tag>
# The hog is started and killed by this script (never any other process).
set -u
cd "$(dirname "$0")/../.."
B=${1:?build dir}; MIB=${2:?hog MiB}; TAG=${3:?tag}
OUT=bench/results/m7.11/hog; mkdir -p "$OUT"
python3 -c "
import sys, time
b = bytearray(int(sys.argv[1]) * 1048576)
for i in range(0, len(b), 4096): b[i] = 1
print('hog ready', flush=True)
time.sleep(3600)" "$MIB" > "$OUT/$TAG.hog.log" 2>&1 &
HOG=$!
for i in $(seq 1 100); do grep -q ready "$OUT/$TAG.hog.log" && break; sleep 0.3; done
RUNS=1 N=64 QPREFILL=2048 QDEPTH=4096 python3 scripts/bench/m711_ram.py "$OUT/$TAG" -- scripts/bench/quick.sh "$B" "m711hog_$TAG" > "$OUT/$TAG.sampler.txt" 2>&1
echo "exit $?"
kill $HOG 2>/dev/null; wait $HOG 2>/dev/null
