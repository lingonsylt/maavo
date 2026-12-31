#!/usr/bin/env bash
# Production start of maavo-server on the development machine: the regular model, expert cache, 128K positions, speculative decoding, conversations kept between
# requests. Holds the GPU lock for as long as it runs. `maavo start` (scripts/maavo.sh) calls it with the model and the memory settings of the moment.
#   scripts/serve.sh [build directory (build_release)] [more options of maavo-server, e.g. --host 0.0.0.0 --api-key KEY]
set -euo pipefail
cd "$(dirname "$0")/.."
B=${1:-build_release}; shift || true
MODEL=$(ls "$HOME"/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf | head -1)
MTP=$HOME/ai/models/gguf/unsloth-qwen4/MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf   # the updated MTP block. The server says in its log which one it uses
[[ ! -r $MTP ]] || set -- --mtp-file "$MTP" "$@"
exec scripts/gpu_run.sh "$B/maavo-server" --model "$MODEL" --model-id qwen4-35b-a3b --experts cache --cache-profile config/expert_profile_iq4xs.bin \
    --ctx 131344 --prefix-reuse --sessions 4 "$@"
