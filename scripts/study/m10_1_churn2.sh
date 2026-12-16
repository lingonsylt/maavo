#!/usr/bin/env bash
# M10.1 item 4, one lock hold: scripts/gpu_run.sh scripts/study/m10_1_churn2.sh build_m101
#  (a) selected blocks of 4096 consecutive tokens at depth 32768 and 58000 (prefill path, 10 QSA layers, MAAVO_M101_SEL), production KV format (--ctx 131344);
#  (b) the same for the LAST QSA layer on real decode tokens of a 2-agent replay (plain decode, MAAVO_M101_DSEL).
cd "$(dirname "$0")/../.."
B=$1
R=$PWD/bench/results/m10.1
export M65_OUT=$R/fit
CORPUS=$R/m10_corpus.txt
mkdir -p $R/churn2
for P in 32768 58000; do
  scripts/bench/m65_run.sh $B state2_$P --prefill-bench 64 --prefill-incr $P --incr-state $R/incr$P.state --bench-text $CORPUS --ctx 131344 --runs 1
  MAAVO_M101_SEL=$R/churn2/sel_$P.bin scripts/bench/m65_run.sh $B churn2_$P --prefill-bench 4096 --prefill-incr $P --incr-state $R/incr$P.state --bench-text $CORPUS --ctx 131344 --runs 1
  rm -f $R/incr$P.state
done
PORT=8097 AGENTS=2 TURNS=10 MAXTOK=512 SESSIONS=1 NOSPEC=1 scripts/bench/agent_replay.sh $R/churn_decode $B "d2|warm|--sessions 4|MAAVO_M101_DSEL=$R/churn_decode/d2.dsel"
