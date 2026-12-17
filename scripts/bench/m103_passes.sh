#!/usr/bin/env bash
# M10.3 acceptance (c): ms per pass of the multi-session window (C=2 k=1, C=4 k=0) against the single-session window passes, at 4K and 32K, int8 KV,
# expert cache with the production profile and the MTP engine (as M7.8). One process, configurations interleaved in a rotated order per round (maavo-long --mode mspasses).
# Run it with the server stopped, holding the GPU lock for the whole batch:
#   scripts/gpu_run.sh scripts/bench/m103_passes.sh [build dir] [log tag]
# Defaults: build_m103, tag "passes". Output: bench/results/m10.3/<tag>.log (uptime and MemAvailable before and after; a batch at a load average above 3 does not count).
# Env: OUT (output and state dir, default bench/results/m10.3), RUNS (rounds, default 5), N (measured passes per block, 48), WARM (8), LENS (4096,32768), RESERVE (--cache-reserve MiB, 2800: room for the rings and pages).
set -u
B=${1:-build_m103}; TAG=${2:-passes}
IQ4=$(ls $HOME/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf)
MTP=$HOME/ai/models/gguf/unsloth-qwen4/MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf
OUT=${OUT:-bench/results/m10.3}
mkdir -p $OUT
LOG=$OUT/$TAG.log
{ echo "binary $B/maavo-long runs ${RUNS:-5} n ${N:-48} warm ${WARM:-8} lens ${LENS:-4096,32768} reserve ${RESERVE:-2800}"; echo "before: $(uptime)"; grep MemAvailable /proc/meminfo; } > $LOG
scripts/bench/m73_wait_vram.sh $B/maavo-long --mode mspasses --model "$IQ4" --cache-profile bench/results/m2.3/expert_profile_iq4xs.bin --mtp-file "$MTP" \
    --lens ${LENS:-4096,32768} --kv-int8 1 --runs ${RUNS:-5} --n ${N:-48} --warm ${WARM:-8} --cache-reserve ${RESERVE:-2800} --state-dir $OUT >> $LOG 2>&1
echo "exit $?" >> $LOG
{ echo "after: $(uptime)"; grep MemAvailable /proc/meminfo; } >> $LOG
grep -E "^mspasses|summary|^  L=[0-9]+ [A-Z0-9a-z]+ +[0-9.]+ ms|exit|uptime|load average" $LOG
