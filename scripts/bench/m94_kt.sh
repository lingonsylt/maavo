#!/usr/bin/env bash
# M9.4: rocprofv3 kernel trace only (no HIP runtime trace: it inflates host time). Usage: gpu_run.sh m94_kt.sh <build> <outdir> [qdepth] [n] ; RUNS=n
set -u
cd "$(dirname "$0")/../.."
B=$1; OUT=$2; QD=${3:-4096}; NT=${4:-128}
R=$HOME/.local/opt/rocm-sdk-7.13
export LD_LIBRARY_PATH=$PWD/bench/results/m7.14/libshim${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
IQ4=$(ls $HOME/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf | head -1)
MTP=$HOME/ai/models/gguf/unsloth-qwen4/MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf
mkdir -p "$OUT"
echo "# kt start $(date +%T) load $(cut -d' ' -f1-3 /proc/loadavg)" >> "$OUT/runs.log"
timeout -k 5 600 $R/bin/rocprofv3 --kernel-trace -d "$OUT/kt" -o kt --output-format csv -- \
  $B/maavo-long --model "$IQ4" --cache-profile bench/results/m2.3/expert_profile_iq4xs.bin --mtp-file "$MTP" \
  --mode quick --qprompts bench/prompts/chat_1.txt --qprefill 512 --qdepth $QD --runs ${RUNS:-1} --n $NT > "$OUT/long.stdout" 2> "$OUT/long.stderr"
echo "# kt end rc $? $(date +%T) load $(cut -d' ' -f1-3 /proc/loadavg)" >> "$OUT/runs.log"
