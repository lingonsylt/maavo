#!/usr/bin/env bash
# M7.12 ceiling: hot vs cold vs flushed phase times (M3.8 phase_bench harness) on UD-IQ4_XS, N=1 and N=3. Hold the GPU lock for the whole call:
#   scripts/gpu_run.sh scripts/bench/m712_ceiling.sh <build dir> [outdir]
# modes: 0 qkvz 1 ssm_out 2 qsa_qkv+idx 3 qsa_o 4 hc down 5 hc up 6 router 7 shared gate/up (T phase)
set -u
cd "$(dirname "$0")/../.."
B=$1; OUT=${2:-bench/results/m7.12/ceiling}; mkdir -p "$OUT"
IQ4=$(ls $HOME/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf | head -1)
for n in 1 3; do
  U=8; [ $n = 3 ] && U=17
  s=""
  for m in 0 1 2 3 4 5 6 7; do s+="$m,300,0,$U,0;$m,300,1,$U,0;$m,300,0,$U,256;"; done
  scripts/bench/m73_wait_vram.sh $B/maavo-run --model "$IQ4" --cache-profile bench/results/m2.3/expert_profile_iq4xs.bin --prompt "$(cat bench/prompts/chat_1.txt)" --n 40 --quiet --exec window --coop --bench-window $n --phase-bench "${s%;}" 2>&1 | grep -E "phase_bench|rror" > "$OUT/pb_N$n.txt"
  echo "done N=$n: $(wc -l < "$OUT/pb_N$n.txt") lines"
done
