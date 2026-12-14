#!/usr/bin/env bash
# is the 32K F16 abort tied to cache refills concurrent with the kernels? same binary, policy thread off (x2) vs on (x1)
set -u
BUILDS=build_m73_v14 REPS=2 EXTRA="--cache-thread 0" TAGSUF=_ct0 scripts/bench/m73_crash.sh
BUILDS=build_m73_v14 REPS=1 TAGSUF=_ct1 scripts/bench/m73_crash.sh
