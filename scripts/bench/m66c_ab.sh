#!/usr/bin/env bash
# M6.6c paired A/B batch (run as ONE batch under scripts/gpu_run.sh): MAAVO_PF_GDNC 0:1 (per-token pf_gdn_scan3_k4 against the chunked pf_gdn_c1 + pf_gdn_c2, with the M6.6c aligned cuts).
# Usage: m66b_ab.sh <build> <tag prefix> <step>...   steps: s16, s16t, incr32
# Before each step waits up to 60 s for a 1-minute load average below 3 (logged by m65_run.sh either way).
cd "$(dirname "$0")/../.."
B=$1; P=$2; shift 2
export M65_OUT=bench/results/m6.6c
waitload() { for i in $(seq 12); do awk '{exit !($1 < 3)}' /proc/loadavg && return; sleep 5; done; }
for s in "$@"; do
  waitload
  case $s in
    s16)   scripts/bench/m65_run.sh $B ${P}_16k --prefill-bench 16384 --runs 6 --prefill-prof --prefill-ab MAAVO_PF_GDNC:0:1 ;;
    s16t)  scripts/bench/m65_run.sh $B ${P}_16k_tail --prefill-bench 16421 --runs 6 --prefill-prof --prefill-ab MAAVO_PF_GDNC:0:1 ;;   # a 37-token tail chunk
    incr32) scripts/bench/m65_run.sh $B ${P}_incr32 --prefill-bench 100,128,300,320,500,512 --prefill-incr 32768 --incr-state bench/results/m6.6c/incr32768.state --bench-text bench/long/long_corpus.txt --runs 8 --prefill-prof --prefill-ab MAAVO_PF_GDNC:0:1 ;;   # agent turns at 32K (tails 36, 0, 44, 0, 52, 0)
  esac
done
