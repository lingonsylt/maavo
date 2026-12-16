#!/usr/bin/env bash
# M6.5 final batch on the final build (one GPU lock hold): reproduction dump, 4K and 32K A/B, then ctest chunk 1 (chunk 2 runs in its own lock hold)
cd "$(dirname "$0")/../.."
O=bench/results/m6.5
scripts/bench/m65_check.sh build_m65 dumpf cmpf
scripts/bench/m65_ab.sh build_m65 fin all4 all32
(cd build_m65 && ctest -L full -E "gpu_spec|gpu_cache|server_api|gpu_spec_sampling" --output-on-failure) > $O/ctest_chunk1.log 2>&1
