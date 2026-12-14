#!/usr/bin/env bash
# M7.1 KV parity: teacher-forced logits of the last 128 positions (+ 64 greedy tokens) after an L-token prompt, F16 KV vs int8 KV, then the comparison.
set -u
B=${1:-build_m71_i8}; L=${2:-32768}; D=$PWD/bench/results/scratch
IQ4=$(ls $HOME/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf)
C="--model $IQ4 --cache-profile bench/results/m2.3/expert_profile_iq4xs.bin --no-mtp --ctx $((L+128))"
OUT=bench/results/m7.1/parity_$L.log
: > $OUT
for K in 0 1; do $B/maavo-long $C --mode dump --lens $L --kv-int8 $K --dump-n 128 --n 64 --out $D/dump_${L}_$K.bin >> $OUT 2>&1; done
$B/maavo-long --mode cmp --in1 $D/dump_${L}_0.bin --in2 $D/dump_${L}_1.bin >> $OUT 2>&1
echo "exit $?" >> $OUT
