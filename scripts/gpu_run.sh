#!/usr/bin/env bash
# Serialize GPU use between concurrent agents: every GPU command (tests, benchmarks, maavo-run) goes through this.
#   scripts/gpu_run.sh <cmd...>     waits for the lock, then runs <cmd>; the lock is released when <cmd> exits.
# Lock file: ${XDG_RUNTIME_DIR:-/tmp}/maavo-gpu.lock. Timing runs must hold the lock for the whole A/B batch
# (wrap the batch script, not each run), so no other agent's kernels run in between.
# Once the lock is held, prints MemAvailable and the swap use to stderr, with a warning when MemAvailable is too low for an engine open (scripts/memcheck.sh). It never refuses.
# MAAVO_NO_MEMCHECK=1 turns the print off.
# <cmd> runs in a control group that may not swap. The GPU reads the experts from host memory that the driver does not lock: while the kernel tries to swap it out, the driver
# stops the queues of the process again and again, and replies take almost twice the time (measured 2026-12-31 without this).
# Inside of a command that holds the lock (MAAVO_GPU_LOCKED=1) it runs <cmd> at once: waiting for the lock would wait forever.
if [[ ${MAAVO_GPU_LOCKED:-0} == 1 ]]; then exec "$@"; fi
if [[ ${MAAVO_GPU_INNER:-0} != 1 ]]; then MAAVO_GPU_INNER=1 exec flock "${XDG_RUNTIME_DIR:-/tmp}/maavo-gpu.lock" "${BASH_SOURCE[0]}" "$@"; fi
unset MAAVO_GPU_INNER
export MAAVO_GPU_LOCKED=1
source "$(dirname "${BASH_SOURCE[0]}")/memcheck.sh"
[[ ${MAAVO_NO_MEMCHECK:-0} == 1 ]] || maavo_memcheck "gpu_run, lock held"

may_swap() {   # unless the control group of this process, or one above it, forbids it
    local group
    group=$(sed -n 's/^0:://p' /proc/self/cgroup)
    while [[ $group == /?* ]]; do
        [[ $(cat "/sys/fs/cgroup$group/memory.swap.max" 2>/dev/null) != 0 ]] || return 1
        group=${group%/*}
    done
}
if may_swap; then
    scope=(systemd-run --user --scope --quiet --collect --property=MemorySwapMax=0)
    if "${scope[@]}" true 2>/dev/null; then exec "${scope[@]}" "$@"; fi
    echo "gpu_run: unavailable: a control group without swap (systemd-run --user --scope). Timings are not valid while the kernel swaps." >&2
fi
exec "$@"
