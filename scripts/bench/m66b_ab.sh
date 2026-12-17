#!/usr/bin/env bash
# M6.6b paired A/B batch (run as ONE batch under scripts/gpu_run.sh): MAAVO_PF_GDNC 0:1 (per-token pf_gdn_scan3_k4 against the chunked pf_gdn_c1 + pf_gdn_c2).
# Usage: m66b_ab.sh <build> <tag prefix> <step>...   steps: s4 (4K, 6 pairs), s16 (16K, 6 pairs), s32 (32K, 3 pairs), incr (8K at 49,152, 5 pairs)
# Before each step waits up to 60 s for a 1-minute load average below 3 (logged by m65_run.sh either way).
cd "$(dirname "$0")/../.."
B=$1; P=$2; shift 2
export M65_OUT=bench/results/m6.6b
waitload() { for i in $(seq 12); do awk '{exit !($1 < 3)}' /proc/loadavg && return; sleep 5; done; }
for s in "$@"; do
  waitload
  case $s in
    s4)   scripts/bench/m65_run.sh $B ${P}_4k --prefill-bench 4096 --runs 6 --prefill-prof --prefill-ab MAAVO_PF_GDNC:0:1 ;;
    s16)  scripts/bench/m65_run.sh $B ${P}_16k --prefill-bench 16384 --runs 6 --prefill-prof --prefill-ab MAAVO_PF_GDNC:0:1 ;;
    s32)  scripts/bench/m65_run.sh $B ${P}_32k --prefill-bench 32768 --runs 3 --prefill-prof --prefill-ab MAAVO_PF_GDNC:0:1 ;;
    incr) scripts/bench/m65_run.sh $B ${P}_incr --prefill-bench 8192 --prefill-incr 49152 --incr-state bench/results/m6.4/incr49152.state --bench-text bench/long/long_corpus.txt --runs 5 --prefill-prof --prefill-ab MAAVO_PF_GDNC:0:1 ;;
  esac
done
