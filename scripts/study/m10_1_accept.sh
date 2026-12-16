#!/usr/bin/env bash
# M10.1 item 3: acceptance at the production sampling (T 1.0, top_k 20, top_p 0.95: the server defaults, nothing sent by the client), 2 agents round robin, per draft length.
#   scripts/gpu_run.sh scripts/study/m10_1_accept.sh k1 k2        (labels: k1 k2 k3 ad)
# Output: bench/results/m10.1/accept/<label>*.{server.log,jsonl}; the server prints spec_* counters in the "[req N] timing" line (MAAVO_M101_SPECSTATS=1).
cd "$(dirname "$0")/../.."
OUT=$PWD/bench/results/m10.1/accept
mkdir -p "$OUT"
specs=()
for l in "$@"; do
  case $l in
    k1) specs+=("k1|warm|--sessions 4 --spec-sampled-k 1|MAAVO_M101_SPECSTATS=1") ;;
    k2) specs+=("k2|warm|--sessions 4 --spec-sampled-k 2|MAAVO_M101_SPECSTATS=1") ;;
    k3) specs+=("k3|warm|--sessions 4 --spec-sampled-k 3|MAAVO_M101_SPECSTATS=1") ;;
    ad) specs+=("ad|warm|--sessions 4|MAAVO_M101_SPECSTATS=1 MAAVO_M101_ROUTE=$OUT/ad.route") ;;
  esac
done
PORT=8097 AGENTS=2 TURNS=10 MAXTOK=384 SESSIONS=1 scripts/bench/agent_replay.sh "$OUT" build_m101 "${specs[@]}"
