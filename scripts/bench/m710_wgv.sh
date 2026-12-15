#!/usr/bin/env bash
# M7.10: like m710_wg.sh but for a code object and selected Ns: scripts/gpu_run.sh scripts/bench/m710_wgv.sh <build dir> <tag> <co|default> <Ns...>
set -u
B=$1; TAG=$2; CO=$3; shift 3
if [ "$CO" = default ]; then unset MAAVO_CODE_decode_window; else export MAAVO_CODE_decode_window=$CO; fi
for n in "$@"; do
  MAAVO_WG_KIND=${KIND:-7} scripts/bench/m78_run.sh $B/maavo-long m710_${TAG}_n$n --mode passes --prof --lens 4096 --ns $n --runs 2 --n 128 --warm 32 --ctx 8192
  mv bench/results/m7.8/m710_${TAG}_n$n.log bench/results/m7.10/
done
