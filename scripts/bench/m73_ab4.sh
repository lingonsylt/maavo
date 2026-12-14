#!/usr/bin/env bash
# sporadic 32K F16 abort: interleaved A/B, SPLIT=0 (refv13) vs split-K (v14), 4 repros each (2 plain + 2 spec runs per repro, resets in between)
set -u
for r in 1 2 3 4; do
  for B in build_m73_refv13 build_m73_v14; do BUILDS=$B REPS=1 TAGSUF=_ab$r scripts/bench/m73_crash.sh; done
done
