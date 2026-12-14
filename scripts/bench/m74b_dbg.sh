#!/usr/bin/env bash
cd "${MAAVO_ROOT:-$PWD}" || exit 1
for V in "$@"; do
  echo "== $V"
  env $V MAAVO_VMM_RESERVE=524 MAAVO_VMM_CYCLES=${CYCLES:-4} ${B:-build_m74}/maavo_gpu_tests cache_vmm_regrow_cycles 2>&1
done
