#!/usr/bin/env bash
# M7.6: window-pass A/B (ms per pass, logit hash) on a short prompt for N = 2..4, builds interleaved.
#   scripts/bench/m76_win.sh "<build1> <build2> ..." [reps=2] [Ns="2 3 4"] [prompt=chat_1]
# A build may carry env settings as build:VAR=1 (e.g. build_m76:MAAVO_NO_NS_KERNELS=1). Takes the GPU lock per run.
set -u
cd "$(dirname "$0")/../.."
BUILDS=$1; REPS=${2:-2}; NS=${3:-"2 3 4"}; P=${4:-chat_1}
M=${MODEL:-$(ls $HOME/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf | head -1)}
for r in $(seq 1 $REPS); do for n in $NS; do for spec in $BUILDS; do
  b=${spec%%:*}; envs=(); [ "$b" != "$spec" ] && envs=(env "${spec#*:}")
  out=$(scripts/gpu_run.sh "${envs[@]}" $b/maavo-run --model "$M" --prompt "$(cat bench/prompts/$P.txt)" --n 96 --quiet --exec window --coop --bench-window $n --hash-logits 2>&1)
  h=$(echo "$out" | grep -o "logit hash.*" | awk '{print $NF}'); mm=$(echo "$out" | grep -o "[0-9]* mismatches" | head -1)
  t=$(echo "$out" | grep "ms per pass" | sed 's/.*min/min/')
  echo "$spec N=$n rep$r hash=${h:-FAIL} ($mm) $t"
done; done; done
