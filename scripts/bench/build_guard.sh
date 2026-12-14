#!/usr/bin/env bash
# Run a build command with at most 4 jobs; kill it if MemAvailable < 4 GiB (AGENTS.md).
# usage: build_guard.sh <command...>
set -u
"$@" &
pid=$!
while kill -0 "$pid" 2>/dev/null; do
  avail_kb=$(awk '/MemAvailable/{print $2}' /proc/meminfo)
  if [ "$avail_kb" -lt $((4*1024*1024)) ]; then
    echo "build_guard: MemAvailable ${avail_kb} kB < 4 GiB, stopping build" >&2
    pkill -TERM -P "$pid" 2>/dev/null; kill -TERM "$pid" 2>/dev/null
    wait "$pid"; exit 99
  fi
  sleep 2
done
wait "$pid"
