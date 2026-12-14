#!/usr/bin/env bash
# (1) short-prompt quick A/B in one session: refv15 vs v12 vs v15 (did v13..v15 cost speed at short prompts?)
# (2) the 128K needle sequence (0.1, 0.5, 0.9) for SPLIT=0 vs split-K, F16 and int8-auto: are the 128K/0.9 failures the split kernel or the engine?
set -u
L=scripts/gpu_run.sh
mkdir -p bench/results/m7.3/check16
for B in build_m73_refv15 build_m73_v12 build_m73_v15; do rm -rf bench/results/m7.3/short3_$(basename $B); done
$L scripts/bench/m73_short3.sh build_m73_refv15 build_m73_v12 build_m73_v15
for B in build_m73_refv15 build_m73_v15; do
  for KV in 0 -1; do
    $L scripts/bench/m73_run.sh $B check16/needle128_$(basename $B)_kv$KV --mode needle --lens 131072 --positions 0.1,0.5,0.9 --ctx 131600 --no-mtp --n 512 --kv-int8 $KV
  done
done
