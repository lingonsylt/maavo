#!/usr/bin/env bash
# M7.3 quick short-prompt A/B (tiered testing): 3 prompts, plain + spec-adaptive, 2 runs, per build; output in m41_run layout -> bench/results/m7.3/short3_<build>/
#   scripts/gpu_run.sh scripts/bench/m73_short3.sh build_a build_b ...
set -u
MODEL=$(ls ~/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-IQ4_XS/*00001-of-00002.gguf | head -1)
MTP=$HOME/ai/models/gguf/unsloth-qwen4/MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf
for B in "$@"; do
  out=bench/results/m7.3/short3_$(basename $B); mkdir -p $out
  for name in chat_1 code_1 math_1; do
    scripts/bench/m73_wait_vram.sh $B/maavo-run --model "$MODEL" --prompt "$(cat bench/prompts/$name.txt)" --exec window --coop --experts cache --cache-profile bench/results/m2.3/expert_profile_iq4xs.bin \
      --spec a --n 256 --runs 2 --quiet --mtp-file "$MTP" > $out/$name.txt 2> $out/$name.err || echo "FAILED $B $name"
  done
done
