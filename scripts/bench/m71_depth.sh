#!/usr/bin/env bash
# M7.1 decode-at-depth batch. Run through the GPU lock:
#   systemd-run --user --unit=maavo-m71-depth --collect --working-directory=$PWD scripts/gpu_run.sh scripts/bench/m71_depth.sh <build dir> <tag> [extra maavo-long args]
set -u
B=${1:-build_m71}; TAG=${2:-base}; shift 2
IQ4=$(ls $HOME/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf)
MTP=$HOME/ai/models/gguf/unsloth-qwen4/MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf
LENS=${LENS:-4096,16384,32768,65536,131072}
CTX=${CTX:-131344}
$B/maavo-long --model "$IQ4" --mode depth --lens $LENS --ctx $CTX --n ${N:-256} --runs ${RUNS:-2} --cache-profile bench/results/m2.3/expert_profile_iq4xs.bin \
  --mtp-file "$MTP" --vram-file /sys/class/drm/card1/device/mem_info_vram_used "$@" > bench/results/m7.1/depth_$TAG.log 2>&1
echo "exit $?"
