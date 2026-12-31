#!/usr/bin/env bash
# M7.11: prints MemAvailable, MemFree and swap use, and a warning when MemAvailable is too low for an engine open. Never refuses (always exits 0).
#   scripts/memcheck.sh [label]          run it,
#   source scripts/memcheck.sh; maavo_memcheck [label]     or call the function.
# Threshold (MiB, override with MAAVO_MEM_WARN_MIB): MAAVO_PINNED_MIB (the weights of UD-IQ4_XS that stay in pinned host memory: experts, output matrix, embeddings of the draft vocabulary; 17514 MiB, measured: EngineStats::host_pinned_bytes)
# + 5120 MiB. The 5120 are the engine's own refusal floor (4096: Engine::open throws "unavailable" below pinned + 4 GiB) plus 1024 of margin (the report used 2048; lowered so the idle target machine does not warn), and the same constant as kOpenWarnHeadroom in
# src/models/qwen4/engine/engine.cpp. Why that much: the open pins 17 GB that no reclaim can take back, MemAvailable counts page cache that is still mapped or dirty as free, and below this level the
# measured opens pushed other processes' pages to swap (docs/reports/task_m7.11_report.md). Linux only (reads /proc/meminfo).
maavo_memcheck() {
  local label=${1:-}
  local avail free st sf
  avail=$(awk '/^MemAvailable:/{print int($2/1024)}' /proc/meminfo 2>/dev/null)
  free=$(awk '/^MemFree:/{print int($2/1024)}' /proc/meminfo 2>/dev/null)
  st=$(awk '/^SwapTotal:/{print int($2/1024)}' /proc/meminfo 2>/dev/null)
  sf=$(awk '/^SwapFree:/{print int($2/1024)}' /proc/meminfo 2>/dev/null)
  if [ -z "$avail" ]; then echo "mem: unavailable: /proc/meminfo unreadable" >&2; return 0; fi
  local need=${MAAVO_MEM_WARN_MIB:-$(( ${MAAVO_PINNED_MIB:-17514} + 5120 ))}
  echo "mem${label:+ ($label)}: MemAvailable ${avail} MiB, MemFree ${free} MiB, swap used $(( st - sf )) of ${st} MiB" >&2
  if [ "$avail" -lt "$need" ]; then
    echo "mem: WARNING: MemAvailable ${avail} MiB is below ${need} MiB (pinned weights + 5 GiB headroom). The engine open will reclaim page cache and push other programs to swap, so timings of this run are not trustworthy; below $(( need - 1024 )) MiB the engine refuses to open. Close other programs first." >&2
  fi
  return 0
}
if [ "${BASH_SOURCE[0]}" = "$0" ]; then maavo_memcheck "$@"; fi
