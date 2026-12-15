#!/usr/bin/env bash
# Serialize GPU use between concurrent agents: every GPU command (tests, benchmarks, maavo-run) goes through this.
#   scripts/gpu_run.sh <cmd...>     waits for the lock, then runs <cmd>; the lock is released when <cmd> exits.
# Lock file: ${XDG_RUNTIME_DIR:-/tmp}/maavo-gpu.lock. Timing runs must hold the lock for the whole A/B batch
# (wrap the batch script, not each run), so no other agent's kernels run in between.
# M7.11: once the lock is held, prints MemAvailable and the swap use to stderr, with a warning when MemAvailable is too low for an engine open (scripts/memcheck.sh). It never refuses.
# MAAVO_NO_MEMCHECK=1 turns the print off.
if [ "${MAAVO_NO_MEMCHECK:-0}" = 1 ]; then exec flock "${XDG_RUNTIME_DIR:-/tmp}/maavo-gpu.lock" "$@"; fi
exec flock "${XDG_RUNTIME_DIR:-/tmp}/maavo-gpu.lock" bash -c 'source "$1"; shift; maavo_memcheck "gpu_run, lock held"; exec "$@"' gpu_run "$(dirname "${BASH_SOURCE[0]}")/memcheck.sh" "$@"
