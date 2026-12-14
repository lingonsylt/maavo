#!/usr/bin/env bash
# M7.4 (copy of m71_server.sh, writes into m7.4): maavo-server with and without --prefix-reuse, the same agentic replay against each (under the GPU lock, one batch).
#   systemd-run --user --unit=maavo-m74-server --collect --working-directory=$PWD scripts/gpu_run.sh scripts/bench/m71_server.sh <build dir> [TURNS TOOL_CHARS SYS_CHARS]
set -u
B=${1:-build_m71_i8}; shift
IQ4=$(ls $HOME/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf)
OUT=${OUT:-bench/results/m7.4}; mkdir -p $OUT
for MODE in noreuse reuse; do
  EXTRA=""; [ $MODE = reuse ] && EXTRA="--prefix-reuse"
  $B/maavo-server --model "$IQ4" --model-id qwen4-35b-a3b-ud-iq4_xs --exec window --coop --experts cache --cache-profile bench/results/m2.3/expert_profile_iq4xs.bin --ctx ${CTX:-40960} \
     --spec 3 --spec-adaptive --mtp-vocab 32768 --mtp-list config/draft_vocab_corpus.i32 --port 8082 $EXTRA > $OUT/server_$MODE.log 2>&1 &
  SP=$!
  for i in $(seq 1 300); do curl -sf http://127.0.0.1:8082/health >/dev/null 2>&1 && break; sleep 1; done
  python3 bench/long/server_replay.py 8082 $OUT/server_replay_$MODE.json "$@" > $OUT/server_replay_$MODE.log 2>&1
  kill $SP; wait $SP 2>/dev/null
done
echo done
