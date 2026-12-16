#!/usr/bin/env bash
# M10.1 item 2: route dump of 4 interleaved agents (plain decode, sessions 4, round robin), one lock hold:
#   [LABEL=r4 TURNS=10 TOOLMAX=8000] scripts/gpu_run.sh scripts/study/m10_1_routes.sh
# Output: bench/results/m10.1/<LABEL>/ (<LABEL>.route = MAAVO_M101_ROUTE dump, <LABEL>.server.log, <LABEL>_s1.jsonl, batch.log)
cd "$(dirname "$0")/../.."
L=${LABEL:-r4}
OUT=$PWD/bench/results/m10.1/$L
mkdir -p "$OUT"
PORT=8097 AGENTS=4 TURNS=${TURNS:-10} TOOLMIN=${TOOLMIN:-1000} TOOLMAX=${TOOLMAX:-8000} MAXTOK=512 SESSIONS=1 NOSPEC=1 \
  scripts/bench/agent_replay.sh "$OUT" build_m101 "$L|warm|--sessions 4|MAAVO_M101_ROUTE=$OUT/$L.route"
