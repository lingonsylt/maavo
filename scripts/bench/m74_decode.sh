#!/usr/bin/env bash
# M7.4: short decode check, m41_run.sh style (plain + speculative adaptive, 3 prompts x 3 runs, UD-IQ4_XS, expert cache, updated MTP), to compare with
# bench/results/headless/run1/decode_ctx4096. One batch under the GPU lock:
#   systemd-run --user --unit=maavo-m74-decode --collect --working-directory=$PWD scripts/gpu_run.sh scripts/bench/m74_decode.sh <build dir> <tag>
set -u
cd "$(dirname "$0")/../.."
B=${1:-build_m74}; TAG=${2:-decode}
OUT=bench/results/m7.4/$TAG; mkdir -p "$OUT"
MTP=$HOME/ai/models/gguf/unsloth-qwen4/MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf
IQ4=$(ls $HOME/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf)
for name in chat_1 code_1 math_1; do
  echo "$name start $(uptime)" >> "$OUT/load.txt"
  $B/maavo-run --model "$IQ4" --prompt "$(cat bench/prompts/$name.txt)" --exec window --coop --experts cache --cache-profile bench/results/m2.3/expert_profile_iq4xs.bin \
    --spec a --n 256 --runs 3 --quiet --mtp-file "$MTP" "${@:3}" > "$OUT/$name.txt" 2> "$OUT/$name.err" || echo "FAILED $name"
done
echo "end $(uptime)" >> "$OUT/load.txt"; echo done
