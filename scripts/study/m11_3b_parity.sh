#!/usr/bin/env bash
# M11.3b: next-token logits and rotated keys of prompts with and without images. From the repository root:
#   scripts/gpu_run.sh scripts/study/m11_3b_parity.sh gpu   BUILD_DIR OUT_DIR MODEL MMPROJ PROFILE     engine against the F32 CPU reference (about 5 minutes)
#   scripts/gpu_run.sh scripts/study/m11_3b_parity.sh llama BUILD_DIR OUT_DIR MODEL MMPROJ             llama.cpp (CPU, after m11_1_build_mtmd.sh) against the same reference
# The prompts are in scripts/study/m11_3b_cases; their images are drawn first by m11_3b_images.py into bench/results/m11.3b/img. What the lines mean: src/models/qwen4/tools/vision/parity_main.cpp.
set -euo pipefail
what=$1 build=$2 out=$3 model=$4 mmproj=$5
cases=(scripts/study/m11_3b_cases/*.txt)
images=bench/results/m11.3b/img
mkdir -p "$out" "$images"
[ -f "$images/count256.ppm" ] || python3 scripts/study/m11_3b_images.py "$images"
case $what in
    gpu)
        list=config/draft_vocab_corpus.i32
        "$build/maavo-image-parity" gpu -m "$model" --mmproj "$mmproj" -d "$out" --cache-profile "$6" --mtp-list $list "${cases[@]}" 2>&1 | grep '^gpu\|parity:'
        nice -n 19 "$build/maavo-image-parity" ref -m "$model" -d "$out" --mtp --mtp-list $list --emulate --control --differences -t 10 "${cases[@]}" ;;
    llama)
        nice -n 19 build/m11_1_mtmd/out/image_logits "$model" "$mmproj" "$out" 10 "${cases[@]}" 2>&1 | grep '^llama.cpp\|image_logits:'
        nice -n 19 "$build/maavo-image-parity" ref -m "$model" -d "$out" --control -t 10 "${cases[@]}" ;;
    *) echo "unknown: $what" >&2; exit 2 ;;
esac
