#!/usr/bin/env bash
# M7.3 final batch (hold the GPU lock for the whole call; frozen binaries, see m73_freeze.sh):
#   systemd-run --user --unit=maavo-m73-final --collect --working-directory=$PWD scripts/gpu_run.sh scripts/bench/m73_final.sh
# NEW = split-K, REF = same source with -DM73_SPLIT=0, C48 = split-K with -DM73_MINC=48 (noise control), OLD = the M7.2 build
set -u
NEW=${NEW:-build_m73_v7}; REF=${REF:-build_m73_refv6}; C48=${C48:-build_m73_c48v7}; OLD=${OLD:-build_m72}
R=bench/results/m7.3; W=scripts/bench/m73_wait_vram.sh; P=scripts/bench/m73_parity.sh
date
# 1. ctest (all tests of build_m73, which must not be rebuilt meanwhile)
$W true; (cd build_m73 && ctest --output-on-failure) > $R/ctest_final.log 2>&1; echo "ctest exit $?" | tee -a $R/ctest_final.log
# 2. parity of the decode-kernel logits
for L in 4096 32768; do
  for N in 1 4; do $W $P $NEW $REF $L $N 0; done
  $W $P $C48 $NEW $L 1 0
done
$W $P $NEW $REF 32768 1 1
# 3. phase profile, before / after, F16 and int8-auto
scripts/bench/m73_prof.sh $NEW $OLD f16 _final
scripts/bench/m73_prof.sh $NEW $OLD auto _final
# 4. decode at depth (plain + spec), F16 and int8
N=256 RUNS=2 scripts/bench/m73_depth.sh $NEW f16 --kv-int8 0
N=256 RUNS=2 scripts/bench/m73_depth.sh $NEW i8 --kv-int8 1
# 5. needles
scripts/bench/m73_run.sh $NEW needle_f16 --mode needle --lens 32768,65536,131072 --positions 0.1,0.5,0.9 --ctx 131344 --no-mtp --n 512 --kv-int8 0
scripts/bench/m73_run.sh $NEW needle_auto --mode needle --lens 32768,65536,131072 --positions 0.1,0.5,0.9 --ctx 131344 --no-mtp --n 512
# 6. short prompts (m41_run, plain + spec-adaptive) vs bench/results/headless/run1/decode_ctx4096
$W true; MAAVO_RUN=$NEW/maavo-run MTP_FILE=$HOME/ai/models/gguf/unsloth-qwen4/MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf scripts/bench/m41_run.sh iq4xs m73_short > $R/m41_short.log 2>&1
rm -rf $R/short; cp -r bench/results/m4.1/m73_short $R/short
python3 scripts/bench/m41_compare.py bench/results/headless/run1/decode_ctx4096 $R/short > $R/short_compare.md 2>&1
date
