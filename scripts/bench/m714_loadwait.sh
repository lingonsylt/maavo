#!/usr/bin/env bash
# M7.14: run inside the GPU lock; wait up to <max wait s> for the 1-min load average to fall below <max load> (other agents' GPU jobs cannot
# start while the lock is held, so their load decays), print the load, then exec the command. It never refuses: the timing batch logs its own load.
#   scripts/gpu_run.sh scripts/bench/m714_loadwait.sh <max load> <max wait s> <cmd...>
L=$1; W=$2; shift 2
t0=$(date +%s)
until awk -v l="$L" '{exit !($1 < l)}' /proc/loadavg || [ $(( $(date +%s) - t0 )) -ge "$W" ]; do sleep 5; done
echo "loadwait: $(( $(date +%s) - t0 )) s, load $(cut -d' ' -f1-3 /proc/loadavg)" >&2
exec "$@"
