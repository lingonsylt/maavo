#!/usr/bin/env bash
# M6.5 iteration batch (run under scripts/gpu_run.sh): scan unit/perf tests, hc down diagnostic profiles
cd "$(dirname "$0")/../.."
O=bench/results/m6.5
uptime > $O/batch1.log
build_m65/maavo_gpu_tests prefill_gdn_scan >> $O/batch1.log 2>&1
MAAVO_PF_PERF=1 build_m65/maavo_gpu_tests prefill_perf_scan >> $O/batch1.log 2>&1
MAAVO_PF_HCD=1 M65_OUT=$O scripts/bench/m65_run.sh build_m65 prof6_16k_hcd --prefill-bench 16384 --runs 1 --prefill-prof > /dev/null 2>&1
uptime >> $O/batch1.log
