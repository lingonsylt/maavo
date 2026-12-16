#!/usr/bin/env bash
# M7.14 kernel-gap trace of the speculative decode loop: rocprofv3 kernel + memory-copy + HIP runtime trace of maavo-long --mode quick
# (chat_1 plain and spec-adaptive at short context, then plain and spec-adaptive at depth --qdepth). Hold the GPU lock:
#   scripts/gpu_run.sh scripts/bench/m714_gap.sh <build dir> <outdir> [qdepth=4096] [n=128]
# Parse with scripts/bench/m714_gap.py <outdir>.
set -u
cd "$(dirname "$0")/../.."
B=$1; OUT=$2; QD=${3:-4096}; NT=${4:-128}
R=$HOME/.local/opt/rocm-sdk-7.13
IQ4=$(ls $HOME/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf | head -1)
MTP=$HOME/ai/models/gguf/unsloth-qwen4/MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf
mkdir -p "$OUT"
export LD_LIBRARY_PATH=$PWD/bench/results/m7.14/libshim${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
echo "# gap qdepth $QD n $NT start $(date +%T) load $(cut -d' ' -f1-3 /proc/loadavg) MemAvailable $(awk '/MemAvailable/{print $2}' /proc/meminfo) kB" >> "$OUT/runs.log"
timeout -k 5 ${TMO:-420} scripts/bench/m73_wait_vram.sh $R/bin/rocprofv3 --kernel-trace --memory-copy-trace --hip-runtime-trace -d "$OUT/gap" -o gap --output-format csv -- \
  $B/maavo-long --model "$IQ4" --cache-profile bench/results/m2.3/expert_profile_iq4xs.bin --mtp-file "$MTP" \
  --mode quick --qprompts bench/prompts/chat_1.txt --qprefill 512 --qdepth $QD --runs 1 --n $NT > "$OUT/gap.stdout" 2> "$OUT/gap.stderr"
rc=$?
echo "# gap exit $rc end $(date +%T) load $(cut -d' ' -f1-3 /proc/loadavg) MemAvailable $(awk '/MemAvailable/{print $2}' /proc/meminfo) kB" >> "$OUT/runs.log"
exit $rc
