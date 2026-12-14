#!/usr/bin/env bash
# M7.4b: regrow-cycle test at several cache reserves (one lock hold; each value picks a different retire path)
cd "${MAAVO_ROOT:-$PWD}" || exit 1
B=${B:-build_m74}
for R in ${RESERVES:-524 540 560 580}; do
  echo "== reserve $R"
  MAAVO_VMM_RESERVE=$R MAAVO_VMM_CYCLES=${CYCLES:-4} MAAVO_VERBOSE=1 $B/maavo_gpu_tests cache_vmm_regrow_cycles 2>&1
done
