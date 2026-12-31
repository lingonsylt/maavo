#!/usr/bin/env bash
# Run a compile or other CPU-heavy job so that it never overlaps a timing batch and at most two run at once on this machine:
#   scripts/build_run.sh <cmd...>
# Lowest priority. Waits while scripts/timing_run.sh holds (or waits for) the machine, then takes one of two slots.
# Inside of timing_run.sh it refuses. Lock files are in ${XDG_RUNTIME_DIR:-/tmp}. MAAVO_BUILD_MEMFREE_GIB (4): stops the job below this MemAvailable (AGENTS.md).
set -u
if [[ ${MAAVO_TIMING:-0} == 1 ]]; then echo "build_run: refused: a timing run is on, and it would wait for this job" >&2; exit 2; fi
d=${XDG_RUNTIME_DIR:-/tmp}
exec 7>"$d/maavo-build-gate.lock" 8>"$d/maavo-build.lock"
flock 7; flock -s 8; flock -u 7
while :; do
    for s in 1 2; do
        exec 9>"$d/maavo-build-slot$s.lock"
        flock -n 9 && break 2
    done
    sleep 1
done
min_kb=$((${MAAVO_BUILD_MEMFREE_GIB:-4} * 1024 * 1024))
setsid nice -n 19 ionice -c 3 "$@" 7>&- 8>&- 9>&- &
pid=$!
trap 'kill -TERM -- -$pid 2>/dev/null' INT TERM
while kill -0 "$pid" 2>/dev/null; do
    avail=$(awk '/MemAvailable/{print $2}' /proc/meminfo)
    if [ "$avail" -lt "$min_kb" ]; then
        echo "build_run: MemAvailable $avail kB is below $min_kb kB, stopping the job" >&2
        kill -TERM -- "-$pid" 2>/dev/null
        wait "$pid"
        exit 99
    fi
    sleep 0.5
done
wait "$pid"
