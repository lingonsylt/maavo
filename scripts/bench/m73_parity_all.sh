#!/usr/bin/env bash
# M7.3 parity batch (hold the GPU lock): split-K (build_m73) vs the M7.2 attention (build_m73_ref, -DM73_SPLIT=0), decode-kernel logits, N=1 and N=4 windows,
# F16 at 4K / 32K, int8 at 32K; control: split-K with another chunk size (build_m73_c48, -DM73_MINC=48) vs build_m73 = summation-order noise of the same algorithm.
set -u
P=scripts/bench/m73_parity.sh
W=scripts/bench/m73_wait_vram.sh
for L in 4096 32768; do
  for N in 1 4; do $W $P build_m73 build_m73_ref $L $N 0; done
  $W $P build_m73_c48 build_m73 $L 1 0
done
$W $P build_m73 build_m73_ref 32768 1 1
