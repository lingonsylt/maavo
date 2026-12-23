#!/usr/bin/env bash
# Run a timing batch: takes the GPU lock, keeps scripts/build_run.sh jobs out, and starts only when the one-minute load is low enough.
#   scripts/timing_run.sh <cmd...>     do not nest it in gpu_run.sh or build_run.sh, and do not call either from <cmd>
# MAAVO_TIMING_LOAD (2.5): highest one-minute load at the start. Gives up with exit 75 after 300 s. Prints load and MemAvailable before and after.
set -u
if [ "${MAAVO_TIMING_INNER:-0}" != 1 ]; then
    MAAVO_TIMING_INNER=1 exec "$(dirname "${BASH_SOURCE[0]}")/gpu_run.sh" "${BASH_SOURCE[0]}" "$@"
fi
unset MAAVO_TIMING_INNER
d=${XDG_RUNTIME_DIR:-/tmp}
exec 7>"$d/maavo-build-gate.lock" 8>"$d/maavo-build.lock"
flock 7; flock 8
state() { echo "timing_run $1: $(date -u +%FT%TZ) load $(cut -d' ' -f1-3 /proc/loadavg), MemAvailable $(awk '/MemAvailable/{print $2}' /proc/meminfo) kB" >&2; }
end=$((SECONDS + 300))
while ! awk -v m="${MAAVO_TIMING_LOAD:-2.5}" 'NR == 1 {exit $1 > m}' /proc/loadavg; do
    if [ $SECONDS -ge $end ]; then state "unavailable: load too high"; exit 75; fi
    sleep 2
done
state start
"$@" 7>&- 8>&-
rc=$?
state end
exit $rc
