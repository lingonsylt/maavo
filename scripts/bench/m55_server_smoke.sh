#!/usr/bin/env bash
# M5.5 server smoke: default MTP file lookup + default adaptive speculative decoding, and prefill cancellation by a client disconnect.
#   scripts/gpu_run.sh scripts/bench/m55_server_smoke.sh [bindir (build_m55)]   Output: bench/results/m5.5/server_smoke.log (+ server_stderr.log)
set -u
cd "$(dirname "$0")/../.."
B=${1:-build_m55}
OUT=bench/results/m5.5
mkdir -p $OUT
MODEL=$(ls ~/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-IQ4_XS/*00001-of-00002.gguf | head -1)
LOG=$OUT/server_smoke.log
: > $LOG
$B/maavo-server --model "$MODEL" --exec window --coop --experts cache --cache-profile bench/results/m2.3/expert_profile_iq4xs.bin --ctx 20480 --port 8095 > $OUT/server_stderr.log 2>&1 &
pid=$!
for i in $(seq 1 240); do grep -q "listening on" $OUT/server_stderr.log && break; kill -0 $pid 2>/dev/null || { echo "server died" >> $LOG; break; }; sleep 1; done
echo "== startup lines" >> $LOG
grep -E "mtp-file|speculative decoding|listening|default sampling" $OUT/server_stderr.log >> $LOG
req() { curl -s -m 120 localhost:8095/v1/chat/completions -d "$1"; }
echo "== short request (greedy)" >> $LOG
t0=$(date +%s%N)
req '{"messages":[{"role":"user","content":"What is 17*23? Answer with the number only."}],"enable_thinking":false,"max_tokens":16,"temperature":0}' >> $LOG
echo >> $LOG; echo "short request wall $(( ($(date +%s%N) - t0) / 1000000 )) ms" >> $LOG
python3 -I - > $OUT/long_req.json <<'PY'
import json
text = " ".join(f"Sentence number {i} is about the weather in town {i % 97}, which was fine." for i in range(700))
print(json.dumps({"messages":[{"role":"user","content":text + " Summarise."}],"enable_thinking":False,"max_tokens":8,"temperature":0}))
PY
echo "== full long request (no cancel)" >> $LOG
t0=$(date +%s%N)
curl -s -m 120 localhost:8095/v1/chat/completions -d @$OUT/long_req.json | head -c 600 >> $LOG
echo >> $LOG; echo "long request wall $(( ($(date +%s%N) - t0) / 1000000 )) ms" >> $LOG
echo "== long request, client disconnects after 1.5 s" >> $LOG
curl -s -m 1.5 localhost:8095/v1/chat/completions -d @$OUT/long_req.json > /dev/null; echo "curl exit $? (28 = timeout)" >> $LOG
t0=$(date +%s%N)
req '{"messages":[{"role":"user","content":"What is 17*23? Answer with the number only."}],"enable_thinking":false,"max_tokens":16,"temperature":0}' >> $LOG
echo >> $LOG; echo "short request after the disconnect: wall $(( ($(date +%s%N) - t0) / 1000000 )) ms" >> $LOG
echo "== server log tail" >> $LOG
tail -8 $OUT/server_stderr.log >> $LOG
kill $pid; wait $pid 2>/dev/null
echo done >> $LOG
