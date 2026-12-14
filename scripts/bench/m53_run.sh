#!/usr/bin/env bash
# M5.3 measurements on UD-IQ4_XS (expert cache): sampler cost, then plain vs speculative decoding at temperature 0 (must reproduce the M4.1b numbers) and at
# temperature 0.7 / top_p 0.95, with the acceptance counters. Run it as ONE call through the GPU lock, with Strata stopped:
#   scripts/gpu_run.sh scripts/bench/m53_run.sh <tag> [bindir (default build_m53)]
# Output: bench/results/m5.3/<tag>/  sampler_timing.txt, t0_<prompt>.txt, t07_<prompt>.txt, t10_<prompt>.txt (+ .err), info.txt
set -u
cd "$(dirname "$0")/../.."
tag=${1:?tag}
bin=${2:-build_m53}
MODEL=$(ls ~/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-IQ4_XS/*00001-of-00002.gguf | head -1)
PROFILE=bench/results/m2.3/expert_profile_iq4xs.bin
out=bench/results/m5.3/$tag
mkdir -p "$out"
echo "model $MODEL  profile $PROFILE  binaries $bin" | tee "$out/info.txt"
free -m | tee -a "$out/info.txt"
echo "== sampler timing"
"$bin/maavo_gpu_tests" smpgpu_timing > "$out/sampler_timing.txt" 2>&1 || echo "FAILED sampler timing"
common=(--model "$MODEL" --exec window --coop --experts cache --cache-profile "$PROFILE" --n 256 --runs 3 --quiet)
prompts=(bench/prompts/{chat,code,math}_{1,2,3}.txt bench/mtp_study/prompts/ml_{de,zh,sv}.txt)
for f in "${prompts[@]}"; do
    name=$(basename "$f" .txt)
    echo "== T=0 $name"
    "$bin/maavo-run" --prompt "$(cat "$f")" "${common[@]}" --spec 1,2,3,a > "$out/t0_$name.txt" 2> "$out/t0_$name.err" || echo "FAILED t0 $name"
done
for f in "${prompts[@]}"; do
    name=$(basename "$f" .txt)
    echo "== T=0.7 $name"
    "$bin/maavo-run" --prompt "$(cat "$f")" "${common[@]}" --spec 2,3,a --temp 0.7 --top-p 0.95 --seed 1 > "$out/t07_$name.txt" 2> "$out/t07_$name.err" || echo "FAILED t07 $name"
done
for name in chat_1 code_1 math_1; do
    echo "== T=1.0 $name"
    "$bin/maavo-run" --prompt "$(cat bench/prompts/$name.txt)" "${common[@]}" --spec 3,a --temp 1.0 --top-p 0.95 --seed 1 > "$out/t10_$name.txt" 2> "$out/t10_$name.err" || echo "FAILED t10 $name"
done
free -m | tee -a "$out/info.txt"
echo done
