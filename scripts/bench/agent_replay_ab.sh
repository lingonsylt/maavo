#!/usr/bin/env bash
# Paired, interleaved decode A/B over server configurations (task M9.3), inside ONE lock hold:
#   scripts/gpu_run.sh scripts/bench/agent_replay_ab.sh OUTDIR BUILD_DIR REPS 'LABEL|extra server args' 'LABEL|extra server args' ...
# For rep in 1..REPS, for each configuration in order: start maavo-server (production arguments of scripts/serve.sh, port 8091, plus the extra
# args), run scripts/bench/agent_replay_decode.py (greedy, 6 fixed prompts; SAMPLED=1 adds a sampled pass), stop it. The configurations
# alternate within every rep, so drift (load, clocks, page cache) hits them alike. Logs load average and MemAvailable around every run.
set -uo pipefail
cd "$(dirname "$0")/../.."
OUT=$1; B=$2; REPS=$3; shift 3
PORT=${PORT:-8091}; MAXTOK=${MAXTOK:-256}; SAMPLED=${SAMPLED:-0}
mkdir -p "$OUT"
MODEL=$(ls "$HOME"/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf | head -1)
state() { echo "[$(date +%T)] $1: load $(cut -d' ' -f1-3 /proc/loadavg), MemAvailable $(awk '/MemAvailable/{print $2}' /proc/meminfo) kB" | tee -a "$OUT/batch.log"; }
state "batch start"
git rev-parse HEAD > "$OUT/commit.txt" 2>/dev/null; git status --short >> "$OUT/commit.txt" 2>/dev/null
for rep in $(seq 1 "$REPS"); do
    for spec in "$@"; do
        IFS='|' read -r label extra <<< "$spec"
        log="$OUT/${label}_r$rep.server.log"
        # shellcheck disable=SC2086
        python3 scripts/bench/arm_hashes.py "$B/maavo-server" > "$OUT/${label}_r$rep.arm.json" || exit 1
        "$B/maavo-server" --model "$MODEL" --model-id qwen4-35b-a3b \
            --exec window --coop --experts cache --cache-profile bench/results/m2.3/expert_profile_iq4xs.bin \
            --ctx 131344 --spec 3 --spec-adaptive --mtp-vocab 32768 --mtp-list config/draft_vocab_corpus.i32 \
            --prefix-reuse --port "$PORT" $extra > "$log" 2>&1 &
        spid=$!
        ok=0
        for _ in $(seq 1 240); do
            if grep -q "listening on" "$log" 2>/dev/null; then ok=1; break; fi
            if ! kill -0 $spid 2>/dev/null; then break; fi
            sleep 1
        done
        if [ $ok = 1 ]; then
            state "$label r$rep ready"
            python3 -I scripts/bench/agent_replay_decode.py --url "http://127.0.0.1:$PORT" --server-log "$log" --out "$OUT/${label}_r$rep.jsonl" --label "$label" \
                --max-tokens "$MAXTOK" >> "$OUT/client.txt" 2>&1 || echo "[$(date +%T)] $label r$rep: client failed" | tee -a "$OUT/batch.log"
            if [ "$SAMPLED" = 1 ]; then
                python3 -I scripts/bench/agent_replay_decode.py --url "http://127.0.0.1:$PORT" --server-log "$log" --out "$OUT/${label}_r${rep}_smp.jsonl" --label "${label}_smp" \
                    --max-tokens "$MAXTOK" --sampled --warmup 0 >> "$OUT/client.txt" 2>&1 || echo "[$(date +%T)] $label r$rep sampled: client failed" | tee -a "$OUT/batch.log"
            fi
        else
            echo "[$(date +%T)] $label r$rep: server did not become ready" | tee -a "$OUT/batch.log"
        fi
        kill $spid 2>/dev/null; wait $spid 2>/dev/null
        state "$label r$rep done"
    done
done
state "batch end"
