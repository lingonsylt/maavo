#!/usr/bin/env bash
# M7.4 test battery, every stage a separate GPU-lock holder (so another agent can interleave). Run detached:
#   systemd-run --user --unit=maavo-m74-battery --collect --working-directory=$PWD scripts/bench/m74_battery.sh <build dir> <stage...>
# stages: vmm (new tests), multi5 (cache_vmm_multi_engine x5), spec5 (maavo_gpu_tests spec_ x5, the M7.2 multi-engine process), decode, exact, ctest, server
set -u
cd "$(dirname "$0")/../.."
B=${1:-build_m74}; shift
OUT=$PWD/bench/results/m7.4; mkdir -p $OUT
G=$PWD/scripts/gpu_run.sh
for st in "$@"; do
  echo "== $st $(date +%T)" >> $OUT/battery.log
  case $st in
    vmm)    $G $B/maavo_gpu_tests cache_vmm_reset > $OUT/vmm_reset.log 2>&1; echo "vmm_reset exit $?" >> $OUT/battery.log ;;
    multi5) for i in 1 2 3 4 5; do $G $B/maavo_gpu_tests cache_vmm_multi > $OUT/multi_$i.log 2>&1; echo "multi $i exit $?" >> $OUT/battery.log; done ;;
    spec5)  for i in 1 2 3 4 5; do $G $B/maavo_gpu_tests spec_ > $OUT/spec_$i.log 2>&1; echo "spec $i exit $?" >> $OUT/battery.log; done ;;
    decode) $G scripts/bench/m74_decode.sh $B decode > $OUT/decode.stdout 2>&1; echo "decode exit $?" >> $OUT/battery.log ;;
    exact)  for L in 4096 20000; do ctx=$((L+128)); [ $L = 20000 ] && ctx=131344
              SCRATCH=$PWD/bench/results/scratch $G scripts/bench/m74_exact.sh $B build_m71 $L $ctx; echo "exact $L exit $?" >> $OUT/battery.log; done ;;
    ctest)  (cd $B && $G ctest --output-on-failure > $OUT/ctest_full.log 2>&1; echo "ctest exit $?" >> $OUT/battery.log) ;;
    server) $G scripts/bench/m74_server.sh $B > $OUT/server.stdout 2>&1; echo "server exit $?" >> $OUT/battery.log ;;
  esac
done
echo "== battery done $(date +%T)" >> $OUT/battery.log
