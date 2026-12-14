#!/usr/bin/env bash
# M7.3 short-prompt A/B in one lock hold: m41_run (plain + spec-adaptive) with the split-K binary and with the same source built -DM73_SPLIT=0
set -u
R=bench/results/m7.3; MTP=$HOME/ai/models/gguf/unsloth-qwen4/MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf
for B in ${BUILDS:-build_m73_refv6 build_m73_v7}; do
  T=m73_short_$(basename $B)${SUF:-}
  scripts/bench/m73_wait_vram.sh true
  MAAVO_RUN=$B/maavo-run MTP_FILE=$MTP scripts/bench/m41_run.sh iq4xs $T > $R/$T.log 2>&1
  rm -rf $R/$T; cp -r bench/results/m4.1/$T $R/$T
done
