#!/usr/bin/env bash
# M9.6: GPU zero-copy stream rate (CPU idle) against workgroup count and loads in flight, to find the setting that reaches the PCIe ceiling. scripts/gpu_run.sh scripts/study/m9_6_stream_sweep.sh <bindir> <outfile>
B=${1:?}; OUT=${2:?}; D=$(dirname "$OUT"); H="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
{ echo "# $(date -Is) $(uptime)"
CFGS=${CFGS:-"240,4,2,1744|240,8,2,1744|240,16,2,1744|120,8,4,1744|96,8,5,1744|96,16,5,1744|60,16,8,1744|480,8,1,1744"}
for cfg in ${CFGS//|/ }; do IFS=, read w u p pool <<< "$cfg"
  "$B/m9_6_gpu_stream" --secs 3 --wgs $w --unroll $u --per-wg $p --pool-mb $pool > "$D/sweep.log" 2>&1; echo -n "wgs=$w unroll=$u per_wg=$p pool_mb=$pool: "; python3 -I "$H/m9_6_gpu_window.py" "$D/sweep.log" 0 99999999999999
done; } > "$OUT" 2>&1
