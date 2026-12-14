#!/usr/bin/env bash
# M7.3 noise floors for the parity numbers (hold the GPU lock):
#  a) the M7.2 attention itself, decode kernel (W=1) vs prefill kernel logits: two valid implementations of the same math (no split-K involved)
#  b) split-K with SMAX=16 vs split-K (SMAX 32, i.e. 30 chunks): same algorithm, other summation order
set -u
P=scripts/bench/m73_parity.sh; W=scripts/bench/m73_wait_vram.sh
REF=${REF:-build_m73_refv6}; NEW=${NEW:-build_m73_v7}; S16=${S16:-build_m73_s16v7}
WOLD=0 $W $P $REF $REF 4096 1 0
WOLD=0 $W $P $REF $REF 32768 1 0
WOLD=0 $W $P $REF $REF 32768 1 1
WOLD=0 $W $P $NEW $NEW 32768 1 1
$W $P $S16 $NEW 32768 1 0
$W $P $S16 $NEW 32768 1 1
# the 128K needle at depth 0.9 that overran max_ctx with --n 512 (131072 + 512 > 131344): --n 256 as in M7.2's needle runs
scripts/bench/m73_run.sh $NEW needle_auto_128k_09 --mode needle --lens 131072 --positions 0.9 --ctx 131344 --no-mtp --n 256
