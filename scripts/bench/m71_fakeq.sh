#!/usr/bin/env bash
# M7.1 debug: F16 cache with int8-round-tripped K/V values (MAAVO_KV_FAKEQ 2 = K+V, 3 = K only, 4 = V only) vs the plain F16 dump of the same prompt.
set -u
B=${1:-build_m71_fq}; L=${2:-256}
D=$PWD/bench/results/scratch
IQ4=$(ls $HOME/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf)
C="--model $IQ4 --cache-profile bench/results/m2.3/expert_profile_iq4xs.bin --no-mtp --ctx $((L+128))"
OUT=bench/results/m7.1/fakeq_${L}${TAG:-}.log; : > $OUT
for M in ${MODES:-0 2 3 4}; do echo "== FAKEQ $M" >> $OUT; MAAVO_KV_FAKEQ=$M $B/maavo-long $C --mode dump --lens $L --dump-n 128 --n 32 --out $D/fq_${L}_$M.bin >> $OUT 2>&1; done
for M in ${CMPS:-2 3 4}; do echo "== cmp F16 vs FAKEQ $M" >> $OUT; $B/maavo-long --mode cmp --in1 $D/fq_${L}_0.bin --in2 $D/fq_${L}_$M.bin >> $OUT 2>&1; done
echo "exit $?" >> $OUT
