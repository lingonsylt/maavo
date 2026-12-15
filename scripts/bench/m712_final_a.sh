#!/usr/bin/env bash
# M7.12 final correctness: logit hashes (3 prompts x N=1..4) of the embedded kernel, then the KL gate. Hold the GPU lock: scripts/gpu_run.sh scripts/bench/m712_final_a.sh <build dir>
cd "$(dirname "$0")/../.."
B=$1
scripts/bench/m78_hash.sh $B default chat_1,code_1,math_1 1,2,3,4 > bench/results/m7.12/hash_final.txt 2>&1
IQ4=$(ls $HOME/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf | head -1)
$B/maavo-run --model "$IQ4" --exec window --coop --kl-base bench/results/m2.3/ref-f32/base.kld > bench/results/m7.12/kl.log 2>&1
