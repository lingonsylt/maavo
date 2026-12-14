#!/usr/bin/env bash
IQ4=$(ls $HOME/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf)
build_m71_k/maavo-long --model "$IQ4" --cache-profile bench/results/m2.3/expert_profile_iq4xs.bin --no-mtp --mode kvstat --lens ${1:-4096} > bench/results/m7.1/kvstat_${1:-4096}.log 2>&1
echo "exit $?" >> bench/results/m7.1/kvstat_${1:-4096}.log
