#!/usr/bin/env bash
# M6.5 paired A/B batch (run as ONE batch under scripts/gpu_run.sh). Usage: m65_ab.sh <build> <tag prefix> <step>...
#   steps: all16 (MAAVO_PF_M65 0:1, 16K, 6 pairs), incr (8K at 49,152, 5 pairs), all4 (4K, 6 pairs), all32 (32K, 3 pairs),
#          attns | hcx | scan3 (that mode 0:1 with the other M6.5 modes on, 16K, 5 pairs)
# Before each step waits up to 60 s for a 1-minute load average below 3 (logged by m65_run.sh either way).
cd "$(dirname "$0")/../.."
B=$1; P=$2; shift 2
waitload() { for i in $(seq 12); do awk '{exit !($1 < 3)}' /proc/loadavg && return; sleep 5; done; }
for s in "$@"; do
  waitload
  case $s in
    all16) scripts/bench/m65_run.sh $B ${P}_m65_16k --prefill-bench 16384 --runs 6 --prefill-prof --prefill-ab MAAVO_PF_M65:0:1 ;;
    all4)  scripts/bench/m65_run.sh $B ${P}_m65_4k --prefill-bench 4096 --runs 6 --prefill-prof --prefill-ab MAAVO_PF_M65:0:1 ;;
    all32) scripts/bench/m65_run.sh $B ${P}_m65_32k --prefill-bench 32768 --runs 3 --prefill-prof --prefill-ab MAAVO_PF_M65:0:1 ;;
    incr)  scripts/bench/m65_run.sh $B ${P}_m65_incr --prefill-bench 8192 --prefill-incr 49152 --incr-state bench/results/m6.4/incr49152.state --bench-text bench/long/long_corpus.txt --runs 5 --prefill-prof --prefill-ab MAAVO_PF_M65:0:1 ;;
    attns|hcx|scan3) V=$(echo $s | tr a-z A-Z); scripts/bench/m65_run.sh $B ${P}_$s --prefill-bench 16384 --runs 5 --prefill-prof --prefill-ab MAAVO_PF_$V:0:1 ;;
  esac
done
