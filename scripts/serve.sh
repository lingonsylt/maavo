#!/usr/bin/env bash
# Production start of maavo-server on the target PC: UD-IQ4_XS, expert cache, adaptive MTP speculation, batched prefill,
# 128K context, prefix reuse across turns (agent sessions). Holds the GPU lock for as long as it runs.
#   scripts/serve.sh [build dir (build_release)] [extra maavo-server args, e.g. --host 0.0.0.0 --api-key KEY]
# As a background service:
#   systemd-run --user --unit=maavo-server --property=MemorySwapMax=0 --working-directory=$PWD scripts/serve.sh
#   journalctl --user -u maavo-server -f        systemctl --user stop maavo-server
set -euo pipefail
cd "$(dirname "$0")/.."
B=${1:-build_release}; shift || true
MODEL=$(ls "$HOME"/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf | head -1)
source scripts/serve_env.sh
exec scripts/gpu_run.sh "$B/maavo-server" --model "$MODEL" --model-id qwen4-35b-a3b \
    --exec window --experts cache --cache-profile config/expert_profile_iq4xs.bin \
    --ctx 131344 --spec 3 --spec-adaptive --mtp-vocab 32768 --mtp-list config/draft_vocab_agent.i32 --mtp-request-rows 2048 \
    --miss-lanes "${MAAVO_MISS_LANES:-8}" --head "${MAAVO_HEAD:-screened}" --prefix-reuse --sessions 4 --port 8081 "$@"
