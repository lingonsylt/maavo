#!/usr/bin/env bash
# M9.4: host stamps of every window pass (MAAVO_M94_TRACE=1) in maavo-long quick mode. Usage: gpu_run.sh run_trace.sh <build> <outdir> [qdepth] [n] [extra env]
set -u
cd "$(dirname "$0")/../.."
B=$1; OUT=$2; QD=${3:-4096}; NT=${4:-128}
IQ4=$(ls $HOME/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf | head -1)
MTP=$HOME/ai/models/gguf/unsloth-qwen4/MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf
mkdir -p "$OUT"
echo "# start $(date +%T) load $(cut -d' ' -f1-3 /proc/loadavg) MemAvail $(awk '/MemAvailable/{print $2}' /proc/meminfo) kB" >> "$OUT/runs.log"
MAAVO_M94_TRACE=1 timeout -k 5 600 $B/maavo-long --model "$IQ4" --cache-profile bench/results/m2.3/expert_profile_iq4xs.bin --mtp-file "$MTP" \
  --mode quick --qprompts bench/prompts/chat_1.txt --qprefill 512 --qdepth $QD --runs ${RUNS:-1} --n $NT > "$OUT/long.stdout" 2> "$OUT/long.stderr"
echo "# end rc $? $(date +%T) load $(cut -d' ' -f1-3 /proc/loadavg)" >> "$OUT/runs.log"
