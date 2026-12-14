#!/usr/bin/env bash
# M7.4c: cache table audit (--cache-audit: device tables vs the policy's view after every pass) through a growth that retires slot rows (about 18K prompt tokens, max_ctx 131344), plain and spec adaptive.
set -u
cd "$(dirname "$0")/../.."
IQ4=$(ls ~/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-IQ4_XS/*00001-of-00002.gguf | head -1)
MTP=$HOME/ai/models/gguf/unsloth-qwen4/MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf
P=$(head -c 80000 bench/long/long_corpus.txt)
scripts/bench/m73_wait_vram.sh ${1:-build_m74c}/maavo-run --model "$IQ4" --prompt "$P" --raw --exec window --coop --experts cache --cache-profile bench/results/m2.3/expert_profile_iq4xs.bin --ctx 131344 --spec a --n 64 --runs 2 --cache-audit --mtp-file "$MTP" > bench/results/m7.4c/audit.log 2>&1
echo "exit $?" >> bench/results/m7.4c/audit.log
