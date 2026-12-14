#!/usr/bin/env bash
# M7.4c exactness: logits of the last 128 positions + 64 greedy tokens after an L-token prompt, reference binaries (the tree before M7.4c: runtime VMM remapping, same kernels; dir $2)
# vs the new engine (build $1), F16 KV, then cmp.   scripts/gpu_run.sh scripts/bench/m74c_exact.sh build_m74c build_m74c_ref <L> [<ctx>]
set -u
cd "$(dirname "$0")/../.."
NEW=${1:-build_m74c}; OLD=${2:-build_m74c_ref}; L=${3:-4096}; CTX=${4:-$((L+128))}
D=${SCRATCH:-$PWD/bench/results/scratch}
IQ4=$(ls $HOME/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf)
C="--model $IQ4 --cache-profile bench/results/m2.3/expert_profile_iq4xs.bin --no-mtp --ctx $CTX --kv-int8 0"
OUT=bench/results/m7.4c/exact_${L}_${CTX}.log; : > $OUT
$OLD/maavo-long $C --mode dump --lens $L --dump-n 128 --n 64 --out $D/ex_old_$L.bin >> $OUT 2>&1
$NEW/maavo-long $C --mode dump --lens $L --dump-n 128 --n 64 --out $D/ex_new_$L.bin >> $OUT 2>&1
$NEW/maavo-long --mode cmp --in1 $D/ex_old_$L.bin --in2 $D/ex_new_$L.bin >> $OUT 2>&1
cmp $D/ex_old_$L.bin.tokens $D/ex_new_$L.bin.tokens >> $OUT 2>&1 && echo "greedy tokens identical" >> $OUT
echo "exit $?" >> $OUT
