#!/usr/bin/env bash
# M7.4: plain decode only (code_1, 5 runs), the A/B probe for the plain-decode comparison. One batch: scripts/gpu_run.sh scripts/bench/m74_plain.sh <tag> <build dir>...
set -u
cd "$(dirname "$0")/../.."
TAG=$1; shift
OUT=bench/results/m7.4/$TAG; mkdir -p "$OUT"
IQ4=$(ls $HOME/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf)
for r in 1 2 3; do
  i=0
  for B in "$@"; do
    i=$((i+1))
    echo "b$i=$B round $r $(uptime)" >> "$OUT/load.txt"
    $B/maavo-run --model "$IQ4" --prompt "$(cat bench/prompts/code_1.txt)" --exec window --coop --experts cache --cache-profile bench/results/m2.3/expert_profile_iq4xs.bin \
      --n 256 --runs 5 --quiet > "$OUT/b${i}_$r.txt" 2> "$OUT/b${i}_$r.err" || echo "FAILED $B $r"
  done
done
echo done
