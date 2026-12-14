#!/usr/bin/env bash
# M7.4 exactness (copy of m72_exact.sh, writes into m7.4): logits of the last 128 positions + 64 greedy tokens after an L-token prompt, old engine (build $2, e.g. build_m71) vs new (build $1), F16 KV, then cmp.
#   scripts/gpu_run.sh scripts/bench/m72_exact.sh build_m72 build_m71 <L> [<ctx>]
set -u
NEW=${1:-build_m72}; OLD=${2:-build_m71}; L=${3:-4096}; CTX=${4:-$((L+128))}
D=${SCRATCH:-$PWD/bench/results/scratch}
IQ4=$(ls $HOME/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf)
C="--model $IQ4 --cache-profile bench/results/m2.3/expert_profile_iq4xs.bin --no-mtp --ctx $CTX --kv-int8 0"
OUT=bench/results/m7.4/exact_${L}_${CTX}.log; : > $OUT
$OLD/maavo-long $C --mode dump --lens $L --dump-n 128 --n 64 --out $D/ex_old_$L.bin >> $OUT 2>&1
$NEW/maavo-long $C --mode dump --lens $L --dump-n 128 --n 64 --out $D/ex_new_$L.bin >> $OUT 2>&1
$NEW/maavo-long --mode cmp --in1 $D/ex_old_$L.bin --in2 $D/ex_new_$L.bin >> $OUT 2>&1
cmp $D/ex_old_$L.bin.tokens $D/ex_new_$L.bin.tokens >> $OUT 2>&1 && echo "greedy tokens identical" >> $OUT
echo "exit $?" >> $OUT
