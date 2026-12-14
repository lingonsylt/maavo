#!/usr/bin/env bash
# M7.6: fixed-k speculative decoding A/B (k = 1, 2, 3 -> windows N = 2, 3, 4; the token stream does not depend on timing, unlike --spec a), 3 short prompts, builds interleaved.
#   scripts/bench/m76_spec.sh "<build1> <build2>" [reps=1]    (a build may carry env: build_m76:MAAVO_NO_NS_KERNELS=1)
set -u
cd "$(dirname "$0")/../.."
MODEL=$(ls ~/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-IQ4_XS/*00001-of-00002.gguf | head -1)
MTP=$HOME/ai/models/gguf/unsloth-qwen4/MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf
OUT=bench/results/m7.6/spec_$(date +%H%M%S); mkdir -p $OUT
for r in $(seq 1 ${2:-1}); do for name in chat_1 code_1 math_1; do for spec in $1; do
  b=${spec%%:*}; envs=(); [ "$b" != "$spec" ] && envs=(env "${spec#*:}")
  f=$OUT/${name}_${spec//[:=\/]/_}_r$r.txt
  scripts/gpu_run.sh scripts/bench/m73_wait_vram.sh "${envs[@]}" $b/maavo-run --model "$MODEL" --prompt "$(cat bench/prompts/$name.txt)" --exec window --coop --experts cache \
    --cache-profile bench/results/m2.3/expert_profile_iq4xs.bin --spec 1,2,3 --n 256 --runs 2 --quiet --mtp-file "$MTP" > $f 2>&1
  echo "$name $spec r$r: $(grep -E '^(plain|spec)' $f | head -0)"; grep -E "^(plain|spec)|verify N=|exactness" $f | sed 's/^/    /'
done; done; done
echo "logs: $OUT"
