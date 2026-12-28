#!/usr/bin/env bash
# M7.15: CPU-only dumps of head inputs (and inline router screening) for the head-screening study.
# Teacher-forced: first 1400 tokens of each corpus file; greedy generation: 128 tokens for each of the 12 benchmark prompts
# (chat template, thinking on, as maavo-run's default). 4 threads. Output: bench/results/m7.15/dump/
# The CPU reference maps the whole model (about 16 GB RSS), so every batch runs under the GPU lock at idle priority
# (rule of 2026-12-15), one batch per lock hold (each well under 15 minutes):
#   scripts/gpu_run.sh nice -n 19 ionice -c 3 scripts/study/m715_dump.sh <batch> [build dir]
# batches: tf1 (prose_en code_cpp code_py) tf2 (text_de text_zh text_sv) g1 g2 g3 (4 prompts each)
set -eu
cd "$(dirname "$0")/../.."
BATCH=$1
B=${2:-build_m715}
M=$(ls $HOME/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf)
R=bench/results/m7.15
mkdir -p $R/dump
tf() {
  for f in "$@"; do
    [ -s $R/dump/tf_$f.x ] && [ "$(stat -c %s $R/dump/tf_$f.x)" = $((1400 * 8192)) ] && { echo "tf $f exists"; continue; }
    $B/maavo-headscreen-dump --model "$M" --out $R/dump/tf_$f --tokens $R/tok/tf_$f.txt --max 1400 --first 0 --batch 256 --threads 4 2> $R/dump/tf_$f.log
    echo "tf $f done $(date +%T)"
  done
}
gen() {
  for n in "$@"; do
    $B/maavo-headscreen-dump --model "$M" --out $R/dump/gen_$n --tokens $R/tok/gen_$n.txt --gen 128 --eog 248046 --eog 248044 --threads 4 2> $R/dump/gen_$n.log
    echo "gen $n done $(date +%T)"
  done
}
case $BATCH in
  tf1) tf prose_en code_cpp code_py ;;
  tf2) tf text_de text_zh text_sv ;;
  g1) gen chat_1 chat_2 chat_3 code_1 ;;
  g2) gen code_2 code_3 math_1 math_2 ;;
  g3) gen math_3 ml_de ml_zh ml_sv ;;
  *) echo "unknown batch $BATCH"; exit 2 ;;
esac
echo "batch $BATCH done"
