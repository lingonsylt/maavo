#!/usr/bin/env bash
# M7.4c battery (hold the GPU lock for the whole call, run as a systemd user unit):
#   systemd-run --user --unit=maavo-m74c-<name> --collect --working-directory=$PWD scripts/gpu_run.sh scripts/bench/m74c_battery.sh <build dir> <stage>...
# stages: spec5 (maavo_gpu_tests spec_ x5), regrow10 (cache_vmm_regrow_cycles x10), multi (cache_vmm_ x3), crash (m73_crash.sh, the M7.3 repro), exact (m72_exact.sh L=4096 and 20000), decode (m41_run style), ctest
set -u
cd "$(dirname "$0")/../.."
B=${1:-build_m74c}; shift
OUT=bench/results/m7.4c; mkdir -p $OUT
for st in "$@"; do
  echo "== $st $(date +%T)" | tee -a $OUT/battery.log
  case $st in
    spec5) for r in 1 2 3 4 5; do $B/maavo_gpu_tests spec_ > $OUT/spec_$r.log 2>&1; echo "spec_ run $r exit $?" | tee -a $OUT/battery.log; tail -3 $OUT/spec_$r.log | tee -a $OUT/battery.log; done ;;
    regrow10) for r in $(seq 1 10); do $B/maavo_gpu_tests cache_vmm_regrow > $OUT/regrow_$r.log 2>&1; echo "regrow run $r exit $?" | tee -a $OUT/battery.log; done ;;
    multi) for r in 1 2 3; do $B/maavo_gpu_tests cache_vmm_ > $OUT/vmm_all_$r.log 2>&1; echo "cache_vmm_ run $r exit $?" | tee -a $OUT/battery.log; done ;;
    crash) scripts/bench/m74c_crash.sh $B build_m74c_s0 > $OUT/crash_all.log 2>&1; echo "crash exit $?" | tee -a $OUT/battery.log; cat $OUT/crash_summary.txt | tee -a $OUT/battery.log ;;
    exact) scripts/bench/m74c_exact.sh $B build_m74c_ref 4096; scripts/bench/m74c_exact.sh $B build_m74c_ref 20000 131344 ;;
    decode) MAAVO_RUN=$B/maavo-run MTP_FILE=$HOME/ai/models/gguf/unsloth-qwen4/MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf scripts/bench/m74c_decode.sh ;;
    slots) scripts/bench/m73_run.sh $B m74c_slots_auto --mode depth --lens 4096,32768,131000 --ctx 131344 --n 64 --runs 1 --cache-reserve ${RES:-512}; cp bench/results/m7.3/m74c_slots_auto.log $OUT/slots_auto.log
           scripts/bench/m73_run.sh $B m74c_slots_f16 --mode depth --lens 4096,32768 --ctx 131344 --n 64 --runs 1 --kv-int8 0 --cache-reserve ${RES:-512}; cp bench/results/m7.3/m74c_slots_f16.log $OUT/slots_f16.log ;;
    ctest) (cd $B && ctest --output-on-failure > ../$OUT/ctest_full.log 2>&1; echo "ctest exit $?" | tee -a ../$OUT/battery.log) ;;
  esac
done
echo "battery done $(date +%T)" | tee -a $OUT/battery.log
