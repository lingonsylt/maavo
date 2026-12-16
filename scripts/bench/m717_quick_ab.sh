#!/usr/bin/env bash
# M7.17 end-to-end: maavo-long --mode quick (chat_1 / code_1 / math_1 plain + adaptive spec decode, exact column, 4K prefill and depth) for the HEAD window
# kernels (A: MAAVO_NO_SPEC_KERNELS=1) and the decode_window_spec kernels (B), in the given order inside one lock hold:
#   scripts/gpu_run.sh scripts/bench/m717_quick_ab.sh <build dir> <tag prefix> "A B"      (RUNS=1, N=128 unless set)
set -u
cd "$(dirname "$0")/../.."
B=$1; P=$2; ORDER=$3
for v in $ORDER; do
  echo "# $v start $(date +%T) load $(cut -d' ' -f1-3 /proc/loadavg)"
  if [ $v = A ]; then export MAAVO_NO_SPEC_KERNELS=1; else unset MAAVO_NO_SPEC_KERNELS; fi
  MAAVO_GPU_LOCKED=1 RUNS=${RUNS:-1} N=${N:-128} QPREFILL=${QPREFILL:-4096} QDEPTH=${QDEPTH:-4096} scripts/bench/quick.sh "$B" "${P}_${v}_$(date +%H%M%S)" | tail -25
done
echo "# end $(date +%T) load $(cut -d' ' -f1-3 /proc/loadavg)"
