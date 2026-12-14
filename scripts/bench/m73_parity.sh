#!/usr/bin/env bash
# M7.3 parity: logits of the last 128 positions of an L-token prompt, teacher-forced through the DECODE window kernel (--dump-win W),
# new split-K binary (build $1) vs the reference (build $2: same source built with -DM73_SPLIT=0, i.e. the M7.2 attention), then 128 greedy tokens.
#   scripts/gpu_run.sh scripts/bench/m73_parity.sh build_m73 build_m73_ref <L> <W> [<kv_int8>] [<ctx>]
set -u
NEW=${1:-build_m73}; OLD=${2:-build_m73_ref}; L=${3:-4096}; W=${4:-1}; I8=${5:-0}; CTX=${6:-$((L+256))}
WO=${WOLD:-$W}   # WOLD=0: the old side uses the prefill logits (noise-floor control: prefill vs decode kernel)
D=${SCRATCH:-$HOME/.cache/maavo_m73}
mkdir -p $D
IQ4=$(ls $HOME/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf)
C="--model $IQ4 --cache-profile bench/results/m2.3/expert_profile_iq4xs.bin --no-mtp --ctx $CTX --kv-int8 $I8"
TAG=${L}_w${W}_i8${I8}_$(basename $OLD)$([ $WO != $W ] && echo _wo$WO)
OUT=bench/results/m7.3/parity_$TAG.log; : > $OUT
echo "new $NEW old $OLD L $L win $W (old $WO) kv_int8 $I8 ctx $CTX" >> $OUT
$OLD/maavo-long $C --mode dump --lens $L --dump-n 128 --dump-win $WO --n 128 --out $D/par_old_$TAG.bin >> $OUT 2>&1
$NEW/maavo-long $C --mode dump --lens $L --dump-n 128 --dump-win $W --n 128 --out $D/par_new_$TAG.bin >> $OUT 2>&1
$NEW/maavo-long --mode cmp --in1 $D/par_old_$TAG.bin --in2 $D/par_new_$TAG.bin >> $OUT 2>&1
cmp $D/par_old_$TAG.bin.tokens $D/par_new_$TAG.bin.tokens >> $OUT 2>&1 && echo "greedy tokens identical" >> $OUT
echo "exit $?" >> $OUT
rm -f $D/par_old_$TAG.bin $D/par_new_$TAG.bin   # 122 MB each; tokens files kept
