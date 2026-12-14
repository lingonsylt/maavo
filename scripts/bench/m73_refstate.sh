#!/usr/bin/env bash
# is the 32K F16 prefill abort independent of split-K? push the SPLIT=0 build into the slot-count path the split builds hit (reset gives back 11 rows to 187,
# then 187 -> 177 -> 176) by raising the VRAM reserve a few MiB
set -u
for R in ${RESERVES:-516 520 524 528 536 544}; do
  BUILDS=build_m73_refv13 REPS=1 EXTRA="--cache-reserve $R" TAGSUF=_res$R scripts/bench/m73_crash.sh
done
