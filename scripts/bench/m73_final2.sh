#!/usr/bin/env bash
# M7.3 final batch on the combined tree (M7.3 + M7.4), once (tiered testing). NOT run under the lock as a whole: each section (one comparison) takes the GPU lock
# itself, so other agents (M7.4b) can run between sections:
#   systemd-run --user --unit=maavo-m73-final2 --collect --working-directory=$PWD scripts/bench/m73_final2.sh
# NEW = split-K (frozen copy of build_m73), REF = same tree with -DM73_SPLIT=0 (the M7.2 attention), S16 = split-K with -DM73_SMAX=16 (summation-order control)
set -u
NEW=${NEW:-build_m73_v15}; REF=${REF:-build_m73_refv15}; S16=${S16:-build_m73_s16v15}
R=bench/results/m7.3/final; mkdir -p $R
W=scripts/bench/m73_wait_vram.sh; P=scripts/bench/m73_parity.sh
L="scripts/gpu_run.sh"   # per-section lock
date
# 1. full ctest of build_m73 (NEW is its frozen copy; build_m73 is not rebuilt during the batch)
$L bash -c "$W true; cd build_m73 && ctest --output-on-failure" > $R/ctest.log 2>&1; echo "ctest exit $?" | tee -a $R/ctest.log
# 2. parity of the decode-kernel logits + noise floors
$L $W $P $NEW $REF 4096 1 0
$L $W $P $NEW $REF 32768 1 0
$L $W $P $NEW $REF 32768 4 0
$L $W $P $NEW $REF 32768 1 1
WOLD=0 $L $W $P $REF $REF 32768 1 0     # floor: M7.2 attention, decode vs prefill kernel
$L $W $P $S16 $NEW 32768 1 0            # floor: split-K, other chunk count
$L $W $P $S16 $NEW 32768 1 1
mv bench/results/m7.3/parity_*_build_m73_refv15*.log bench/results/m7.3/parity_*_build_m73_v15.log $R/ 2>/dev/null
# 3. phase profile before (REF) / after (NEW), F16 and int8-auto
for KV in f16 auto; do $L scripts/bench/m73_prof.sh $NEW $REF $KV _final2; done
mv bench/results/m7.3/prof_*_final2.log $R/
# 4. decode at depth, plain + spec, F16 and int8, REF and NEW
for KV in f16 i8; do
  I8=$([ $KV = f16 ] && echo 0 || echo 1)
  $L bash -c "N=256 RUNS=2 scripts/bench/m73_depth.sh $REF ${KV}_$(basename $REF) --kv-int8 $I8; N=256 RUNS=2 scripts/bench/m73_depth.sh $NEW ${KV}_$(basename $NEW) --kv-int8 $I8"
done
mv bench/results/m7.3/depth_f16_build_m73_*v15.log bench/results/m7.3/depth_i8_build_m73_*v15.log $R/
# 5. needles, --n 512 (ctx 131600 so 131072 + 512 fits)
$L scripts/bench/m73_run.sh $NEW final/needle_f16 --mode needle --lens 32768,65536,131072 --positions 0.1,0.5,0.9 --ctx 131600 --no-mtp --n 512 --kv-int8 0
$L scripts/bench/m73_run.sh $NEW final/needle_auto --mode needle --lens 32768,65536,131072 --positions 0.1,0.5,0.9 --ctx 131600 --no-mtp --n 512
# 6. short prompts, full m41_run set: REF and NEW in this session, and NEW vs the headless run1 baseline
BUILDS="$REF $NEW" SUF=_final2 $L scripts/bench/m73_short_ab.sh
for B in $REF $NEW; do rm -rf $R/short_$(basename $B); mv bench/results/m7.3/m73_short_$(basename $B)_final2 $R/short_$(basename $B); mv bench/results/m7.3/m73_short_$(basename $B)_final2.log $R/; done
python3 scripts/bench/m41_compare.py $R/short_$(basename $REF) $R/short_$(basename $NEW) > $R/short_ref_vs_new.md 2>&1
python3 scripts/bench/m41_compare.py bench/results/headless/run1/decode_ctx4096 $R/short_$(basename $NEW) > $R/short_headless_vs_new.md 2>&1
date
