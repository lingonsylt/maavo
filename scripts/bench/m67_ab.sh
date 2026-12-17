#!/usr/bin/env bash
# M6.7 paired A/B batch (run as ONE batch under scripts/gpu_run.sh). Usage: m67_ab.sh <build> <tag prefix> <step>...
#   steps: s16 (MAAVO_PF_M67 0:1, 16K, 6 pairs), s4 (4K, 6 pairs), s32 (32K, 3 pairs), incr (8K at 49,152, 5 pairs), short (300 tokens at 32,768, 8 pairs),
#          g2d | g2h | g2g | g2n | g2x (that switch 0:1 with the other M6.7 switches at their defaults, 16K, 5 pairs)
# Env AB=VAR:A:B overrides the A/B variable of the s* / incr / short steps. Before each step waits up to 60 s for a 1-minute load average below 3
# (logged by m65_run.sh either way, together with MemAvailable, sclk and power).
cd "$(dirname "$0")/../.."
B=$1; P=$2; shift 2
export M65_OUT=bench/results/m6.7
V=${AB:-MAAVO_PF_M67:0:1}
waitload() { for i in $(seq 12); do awk '{exit !($1 < 3)}' /proc/loadavg && return; sleep 5; done; }
for s in "$@"; do
  waitload
  case $s in
    s16)   scripts/bench/m65_run.sh $B ${P}_16k --prefill-bench 16384 --runs 6 --prefill-prof --prefill-ab $V ;;
    s4)    scripts/bench/m65_run.sh $B ${P}_4k --prefill-bench 4096 --runs 6 --prefill-prof --prefill-ab $V ;;
    s32)   scripts/bench/m65_run.sh $B ${P}_32k --prefill-bench 32768 --runs 3 --prefill-prof --prefill-ab $V ;;
    incr)  scripts/bench/m65_run.sh $B ${P}_incr --prefill-bench 8192 --prefill-incr 49152 --incr-state bench/results/m6.4/incr49152.state --bench-text bench/long/long_corpus.txt --runs 5 --prefill-prof --prefill-ab $V ;;
    short) scripts/bench/m65_run.sh $B ${P}_short --prefill-bench 300 --prefill-incr 32768 --incr-state bench/results/m6.6c/incr32768.state --bench-text bench/long/long_corpus.txt --runs 8 --prefill-prof --prefill-ab $V ;;
    g2d|g2h|g2g|g2n|g2x) X=$(echo $s | tr a-z A-Z); scripts/bench/m65_run.sh $B ${P}_$s --prefill-bench 16384 --runs 5 --prefill-prof --prefill-ab MAAVO_PF_$X:0:1 ;;
  esac
done
