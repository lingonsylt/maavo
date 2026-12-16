#!/usr/bin/env bash
# M7.14 phase_bench timing on UD-IQ4_XS (expert cache; MoE modes map their ids to resident experts). Hold the GPU lock for the whole call:
#   scripts/gpu_run.sh scripts/bench/m714_pb.sh <build dir> <out file> <N> "<spec;spec;...>" [code object|default]
# spec = MODE,REPS,HOT,U,FLUSH_MB. Modes: 0 qkvz 1 ssm_out 2 qsa q/k/v/idx 3 qsa o 4 hc down 5 hc up 6 router 7 shared gate/up (T) 8 MoE gate/up 9 GQ 10 MoE down 12 A0 13 GDN step
set -u
cd "$(dirname "$0")/../.."
B=$1; OUT=$2; N=$3; SPEC=$4; CO=${5:-default}
IQ4=$(ls $HOME/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf | head -1)
mkdir -p "$(dirname "$OUT")"
if [ "$CO" != default ]; then export MAAVO_CODE_phase_bench=$CO; else unset MAAVO_CODE_phase_bench; fi
echo "# build $B co $CO N=$N spec $SPEC $(date +%T)" >> "$OUT"
timeout -k 5 300 scripts/bench/m73_wait_vram.sh $B/maavo-run --model "$IQ4" --cache-profile bench/results/m2.3/expert_profile_iq4xs.bin --no-cache-thread \
  --prompt "$(cat bench/prompts/chat_1.txt)" --n 40 --quiet --exec window --coop --bench-window $N --phase-bench "$SPEC" 2>&1 | grep -E "phase_bench|rror|abort" >> "$OUT"
echo "# exit ${PIPESTATUS[0]} $(date +%T)" >> "$OUT"
