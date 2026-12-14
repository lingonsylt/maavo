#!/usr/bin/env bash
# Serialize GPU use between concurrent agents: every GPU command (tests, benchmarks, maavo-run) goes through this.
#   scripts/gpu_run.sh <cmd...>     waits for the lock, then runs <cmd>; the lock is released when <cmd> exits.
# Lock file: ${XDG_RUNTIME_DIR:-/tmp}/maavo-gpu.lock. Timing runs must hold the lock for the whole A/B batch
# (wrap the batch script, not each run), so no other agent's kernels run in between.
exec flock "${XDG_RUNTIME_DIR:-/tmp}/maavo-gpu.lock" "$@"
