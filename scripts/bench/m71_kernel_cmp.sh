#!/usr/bin/env bash
# M7.1: new QSA score/top-k kernels (build $1) vs the pre-change binary (build $2): dump logits + greedy tokens after an L-token prompt, F16 KV, then cmp.
set -u
NEW=${1:-build_m71}; OLD=${2:-build_m71_p}; L=${3:-32768}
D=$PWD/bench/results/scratch
IQ4=$(ls $HOME/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf)
C="--model $IQ4 --cache-profile bench/results/m2.3/expert_profile_iq4xs.bin --no-mtp --ctx $((L+128))"
OUT=bench/results/m7.1/kernelcmp_$L.log; : > $OUT
$OLD/maavo-long $C --mode dump --lens $L --dump-n 128 --n 64 --out $D/kc_old_$L.bin >> $OUT 2>&1
$NEW/maavo-long $C --mode dump --lens $L --dump-n 128 --n 64 --out $D/kc_new_$L.bin >> $OUT 2>&1
$NEW/maavo-long --mode cmp --in1 $D/kc_old_$L.bin --in2 $D/kc_new_$L.bin >> $OUT 2>&1
cmp $D/kc_old_$L.bin.tokens $D/kc_new_$L.bin.tokens >> $OUT 2>&1 && echo "greedy tokens identical" >> $OUT
echo "exit $?" >> $OUT
