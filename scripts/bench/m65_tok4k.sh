#!/usr/bin/env bash
# M6.5: next token after the 4K bench prompt per mode (MAAVO_PF_M65=0 / all on / attns off / scan3 off), one run each, in-process
cd "$(dirname "$0")/../.."
scripts/bench/m65_run.sh build_m65 tok4k_attns --prefill-bench 4096 --runs 1 --prefill-ab MAAVO_PF_ATTNS:0:1
scripts/bench/m65_run.sh build_m65 tok4k_scan3 --prefill-bench 4096 --runs 1 --prefill-ab MAAVO_PF_SCAN3:0:1
