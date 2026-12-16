#!/usr/bin/env bash
# M10.2b: does a server open keep the page cache of the engram shard? Warms the first WARM_GB of shard 2, opens the server with the extra args, reports fincore of shard 2
# before the start, right after "listening on", and after DONE_WAIT more seconds, with MemAvailable and the open time. Run under scripts/gpu_run.sh. Usage: BUILD OUT [server args]
set -uo pipefail
cd "$(dirname "$0")/../.."
B=$1; OUT=$2; shift 2
PORT=${PORT:-8093}; WARM_GB=${WARM_GB:-6}
MODEL=$(ls "$HOME"/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf | head -1)
S2=$(readlink -f "${MODEL%00001-of-00002.gguf}00002-of-00002.gguf"); S1=$(readlink -f "$MODEL")
MTPF="$HOME/ai/models/gguf/unsloth-qwen4/MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf"
fc() { echo "$1: shard2 cached $(fincore -n -b "$S2" | awk '{print $1}') B, shard1 cached $(fincore -n -b "$S1" | awk '{print $1}') B, MemAvailable $(awk '/MemAvailable/{print $2}' /proc/meminfo) kB"; }
python3 -I -c 'import os,sys
for p in sys.argv[1:]:
    fd=os.open(p,os.O_RDONLY); os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED); os.close(fd)' "$S1" "$S2" "$MTPF"
dd if="$S2" of=/dev/null bs=16M count=$((WARM_GB*64)) 2>/dev/null
fc "before start"
T0=$(date +%s.%N)
"$B/maavo-server" --model "$MODEL" --model-id qwen4-35b-a3b --exec window --coop --experts cache --cache-profile bench/results/m2.3/expert_profile_iq4xs.bin \
  --ctx 131344 --spec 3 --spec-adaptive --mtp-vocab 32768 --mtp-list config/draft_vocab_corpus.i32 --prefix-reuse --port "$PORT" "$@" > "$OUT.server.log" 2>&1 &
sp=$!
for _ in $(seq 1 240); do grep -q "listening on" "$OUT.server.log" && break; sleep 0.2; done
echo "open time: $(echo "$(date +%s.%N) - $T0" | bc) s"
fc "server ready"
kill $sp; wait $sp 2>/dev/null
