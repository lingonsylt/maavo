#!/usr/bin/env bash
# M7.3 generic maavo-long call (hold the GPU lock for the whole call):
#   scripts/gpu_run.sh scripts/bench/m73_run.sh <build dir> <log tag> <maavo-long args...>   -> bench/results/m7.3/<tag>.log
set -u
B=$1; TAG=$2; shift 2
IQ4=$(ls $HOME/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf)
MTP=$HOME/ai/models/gguf/unsloth-qwen4/MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf
mkdir -p bench/results/m7.3
echo "build $B args $*" > bench/results/m7.3/$TAG.log
scripts/bench/m73_wait_vram.sh $B/maavo-long --model "$IQ4" --cache-profile bench/results/m2.3/expert_profile_iq4xs.bin --mtp-file "$MTP" --vram-file /sys/class/drm/card1/device/mem_info_vram_used "$@" >> bench/results/m7.3/$TAG.log 2>&1
echo "exit $?" >> bench/results/m7.3/$TAG.log
