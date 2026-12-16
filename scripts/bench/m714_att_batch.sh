#!/usr/bin/env bash
# M7.14: thread traces of the isolated phases (phase_bench, cold, 20 repetitions each), one process per (phase, N). Hold the GPU lock:
#   scripts/gpu_run.sh scripts/bench/m714_att_batch.sh <build dir> <outdir> "tag:N:spec ..."
# Keeps the per-instruction stats CSV and code.json; the raw .att and the per-wave JSON are deleted (ATT_KEEP=1 keeps them).
set -u
cd "$(dirname "$0")/../.."
B=$1; O=$2; shift 2
for item in $*; do
  IFS=: read -r tag n spec <<< "$item"
  TMO=200 scripts/bench/m714_att.sh "$B" "$O" "$tag" "$n" "$spec" "phase_bench_n$n"
  echo "$tag exit $? $(ls $O/$tag/stats_*.csv 2>/dev/null | head -1)"
  if [ "${ATT_KEEP:-0}" != 1 ]; then rm -f $O/$tag/*.att; find $O/$tag -name 'se*_sm*_sl*_wv*.json' -delete; rm -f $O/$tag/ui_output*/other_simd*.json; fi
done
