#!/usr/bin/env bash
# M6.8 paired A/B batch: MAAVO_PF_M68 0:1 (all M6.8 modes off / on: router, sort2, convn, attnp). Run each step under scripts/gpu_run.sh:
#   scripts/gpu_run.sh scripts/bench/m68_ab.sh <build> <tag prefix> <step>...   steps: s4, s16, s32, incr49, short32
# Before each step waits up to 60 s for a 1-minute load average at most 3.
# Other switches: M68_AB=MAAVO_PF_ATTNP:0:1 (default MAAVO_PF_M68:0:1).
set -eu
cd "$(dirname "$0")/../.."
B=$1; P=$2; shift 2
export M65_OUT=${M65_OUT:-bench/results/m6.8}
AB=${M68_AB:-MAAVO_PF_M68:0:1}
waitload() {
  for i in $(seq 12); do
    awk '{exit !($1 <= 3)}' /proc/loadavg && return
    sleep 5
  done
  echo "unavailable: start load above 3 or unreadable" >&2
  return 1
}
for s in "$@"; do
  waitload
  case $s in
    s4)      scripts/bench/m65_run.sh "$B" "${P}_4k" --prefill-bench 4096 --runs 8 --prefill-prof --prefill-ab "$AB" ;;
    s16)     scripts/bench/m65_run.sh "$B" "${P}_16k" --prefill-bench 16384 --runs 6 --prefill-prof --prefill-ab "$AB" ;;
    s32)     scripts/bench/m65_run.sh "$B" "${P}_32k" --prefill-bench 32768 --runs 4 --prefill-prof --prefill-ab "$AB" ;;
    incr49)  scripts/bench/m65_run.sh "$B" "${P}_incr49" --prefill-bench 8192 --prefill-incr 49152 --incr-state bench/results/m6.4/incr49152.state --bench-text bench/long/long_corpus.txt --runs 5 --prefill-prof --prefill-ab "$AB" ;;
    short32) scripts/bench/m65_run.sh "$B" "${P}_short32" --prefill-bench 300 --prefill-incr 32768 --incr-state bench/results/m6.6c/incr32768.state --bench-text bench/long/long_corpus.txt --runs 10 --prefill-prof --prefill-ab "$AB" ;;
    *) echo "unavailable: unknown step $s" >&2; exit 2 ;;
  esac
done
