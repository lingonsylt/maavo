#!/usr/bin/env bash
# M7.12: per-phase census (--prof) of window code objects, 4K, N=1 and 3 by default.  Hold the GPU lock: scripts/gpu_run.sh scripts/bench/m712_prof.sh <build dir> <ns> <name=path.co|default> ...
# Output: bench/results/m7.12/prof_<name>_n<ns>.log (+ a short summary on stdout)
set -u
cd "$(dirname "$0")/../.."
B=$1; NS=$2; shift 2
for v in "$@"; do
  name=${v%%=*}; co=${v#*=}
  if [ "$co" = default ]; then unset MAAVO_CODE_decode_window; else export MAAVO_CODE_decode_window=$co; fi
  scripts/bench/m78_run.sh $B/maavo-long m712_prof_${name}_n$NS --mode passes --prof --lens 4096 --ns $NS --runs 2 --n 96 --warm 16 --ctx 8192 >/dev/null 2>&1
  mv bench/results/m7.8/m712_prof_${name}_n$NS.log bench/results/m7.12/prof_${name}_n$NS.log
  echo "== $name N=$NS"; grep -E '^ +PH ' bench/results/m7.12/prof_${name}_n$NS.log | sed -n 1,40p | awk '{print}' | grep -E 'gdn|hc|router|top-8|qsa' | head -16
done
