#!/usr/bin/env bash
# M9.6 batch D (one lock hold): chunk time with every expert in VRAM (UD-IQ2_XXS, --experts vram, no PCIe expert traffic at all) at 64 / 128 / 256 tokens, with the phase profile.
# This bounds the GPU-only part G of a short chunk from below for the (smaller) IQ2 experts. scripts/gpu_run.sh scripts/study/m9_6_measure_d.sh <build dir with maavo-run> <outfile>
set -u
B=${1:?build dir}; OUT=${2:?outfile}
cd "$(dirname "$0")/../.."
IQ2=$(ls $HOME/ai/models/gguf/unsloth-qwen4/UD-IQ2_XXS/*00001-of-00002.gguf)
{ echo "# $(date -Is) $(uptime)"; grep MemAvailable /proc/meminfo
  $B/maavo-run --model "$IQ2" --exec window --experts vram --prefill batched --prefill-bench 64,128,256 --bench-text bench/results/m10.1/m10_corpus.txt --ctx 131344 --runs 3 --prefill-prof
  echo "exit $?"; echo "# end $(uptime)"; } > "$OUT" 2>&1
