#!/usr/bin/env bash
# Agent-replay batch (task M9.3): runs scripts/bench/agent_replay.py against fresh maavo-server instances, one per configuration, in order.
# Run the whole batch under the GPU lock (it starts the servers directly, so it must NOT be nested in another gpu_run.sh):
#   scripts/gpu_run.sh scripts/bench/agent_replay.sh OUTDIR BUILD_DIR 'LABEL|cold|extra server args' 'LABEL|warm|extra server args|VAR=value ...' ...
#   (the optional fourth field sets environment variables for that server only; the optional fifth field is another build dir for that run, e.g. a HEAD build for an A/B)
# cold: the page cache of the model files (both shards, the MTP file) is dropped with posix_fadvise(DONTNEED) before the server starts (no root;
#       pages another process maps stay). warm: nothing is dropped (whatever the previous run left in the page cache).
# Each server uses UD-IQ4_XS, cache, ctx 131344, adaptive spec and prefix reuse on port 8091.
# Pass --sessions 4 and the launcher's reserve, workgroup, park and vision options explicitly to reproduce desktop mode.
# Env: TOOLMIN / TOOLMAX (1000 / 8000 tokens per tool result), TURNS (16), MAXTOK (512), SEED (9300), SYS_TOKENS (20000), PORT (8091), SESSIONS (1): sessions per server, each with its own --salt (no shared prefix);
# M10.2: AGENTS (1): agents per session (agent_replay.py --agents), CONCURRENT=1 (--concurrent), AGENT_SALT=1 (--agent-salt), SESSION_HEADER=1 (--session-header).
# session 1 starts with the page cache the engine open left (open evicts the model files' page cache, engram shard included), later ones find the rows the earlier ones read.
# Logs uptime and MemAvailable at the start and end of the batch and around every run (rule of 2026-12-15).
# ARM_START_LOAD (optional): allow up to 120 s for load to settle before each fresh server. Keep all load samples, including those after shutdown.
# PI_TOOL_LOOP=1: after the synthetic sessions, run the installed Pi CLI with just the fixed next_page tool. See pi_tool_loop.py.
set -uo pipefail
cd "$(dirname "$0")/../.."
OUT=$1; B=$2; shift 2
PORT=${PORT:-8091}
TOOLMIN=${TOOLMIN:-1000}; TOOLMAX=${TOOLMAX:-8000}
TURNS=${TURNS:-16}; MAXTOK=${MAXTOK:-512}; SEED=${SEED:-9300}; SYS_TOKENS=${SYS_TOKENS:-20000}; SESSIONS=${SESSIONS:-1}
AGENTS=${AGENTS:-1}; MA=(--agents "$AGENTS")
[ "${CONCURRENT:-0}" = 1 ] && MA+=(--concurrent)
[ "${AGENT_SALT:-0}" = 1 ] && MA+=(--agent-salt)
[ "${SESSION_HEADER:-0}" = 1 ] && MA+=(--session-header)
# M9.5: NOSPEC=1 starts the server with --no-spec (the server default is speculation ON), NOPREFIX=1 without prefix reuse
SPECARGS="${SPECARGS-"--spec 3 --spec-adaptive --mtp-vocab 32768 --mtp-list config/draft_vocab_corpus.i32"}"; [ "${NOSPEC:-0}" = 1 ] && SPECARGS="--no-spec"
PREFIXARGS="--prefix-reuse"; [ "${NOPREFIX:-0}" = 1 ] && PREFIXARGS=""
mkdir -p "$OUT"
MODEL=$(ls "$HOME"/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf | head -1)
SHARD2=${MODEL%00001-of-00002.gguf}00002-of-00002.gguf
MTPF="$HOME/ai/models/gguf/unsloth-qwen4/MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf"
state() { echo "[$(date +%T)] $1: load $(cut -d' ' -f1-3 /proc/loadavg), MemAvailable $(awk '/MemAvailable/{print $2}' /proc/meminfo) kB, model page cache: $(fincore -n -b "$(readlink -f "$MODEL")" "$(readlink -f "$SHARD2")" 2>/dev/null | awk '{s+=$1} END{print s}') B" | tee -a "$OUT/batch.log"; }
state "batch start"
if [[ -n ${ARM_START_LOAD:-} ]]; then
    [[ $ARM_START_LOAD =~ ^[0-9]+([.][0-9]+)?$ ]] || { echo "unavailable: invalid ARM_START_LOAD" >&2; exit 1; }
fi
failed=0
git rev-parse HEAD > "$OUT/commit.txt" 2>/dev/null; git status --short >> "$OUT/commit.txt" 2>/dev/null
for spec in "$@"; do
    IFS='|' read -r label mode extra envs bdir <<< "$spec"
    BIN="${bdir:-$B}/maavo-server"
    if [[ -n ${ARM_START_LOAD:-} ]]; then
        deadline=$((SECONDS + 120))
        while ! awk -v max="$ARM_START_LOAD" 'NR == 1 {exit $1 > max}' /proc/loadavg; do
            state "$label waiting"
            if (( SECONDS >= deadline )) || awk 'NR == 1 {exit $1 <= 3}' /proc/loadavg; then
                echo "unavailable: load too high before $label" >&2
                exit 1
            fi
            sleep 2
        done
    fi
    if [ "$mode" = cold ]; then
        python3 -I -c 'import os,sys
for p in sys.argv[1:]:
    if os.path.exists(p):
        fd=os.open(p,os.O_RDONLY); os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED); os.close(fd)' "$(readlink -f "$MODEL")" "$(readlink -f "$SHARD2")" "$MTPF"
    fi
    state "$label ($mode) before server start"
    # shellcheck disable=SC2086
    env $envs python3 scripts/bench/arm_hashes.py "$BIN" > "$OUT/$label.arm.json" || exit 1
    env $envs "$BIN" --model "$MODEL" --model-id qwen4-35b-a3b \
        --exec window --coop --experts cache --cache-profile config/expert_profile_iq4xs.bin \
        --ctx 131344 $SPECARGS $PREFIXARGS --port "$PORT" $extra > "$OUT/$label.server.log" 2>&1 &
    spid=$!
    ok=0
    for _ in $(seq 1 240); do
        if grep -q "listening on" "$OUT/$label.server.log" 2>/dev/null; then ok=1; break; fi
        if ! kill -0 $spid 2>/dev/null; then break; fi
        sleep 1
    done
    if [ $ok = 1 ]; then
        state "$label ($mode) server ready"
        for sess in $(seq 1 "$SESSIONS"); do
            python3 -I scripts/bench/agent_replay.py --url "http://127.0.0.1:$PORT" --turns "$TURNS" --max-tokens "$MAXTOK" --seed "$SEED" --sys-tokens "$SYS_TOKENS" \
                --tool-min "$TOOLMIN" --tool-max "$TOOLMAX" --salt "s$sess" "${MA[@]}" ${REPLAY_ARGS:-} --server-log "$OUT/$label.server.log" --out "$OUT/${label}_s$sess.jsonl" --label "${label}_s$sess" > "$OUT/${label}_s$sess.client.txt" 2>&1
            status=$?
            echo "[$(date +%T)] $label session $sess: client exit $status" | tee -a "$OUT/batch.log"
            if [ "$status" -ne 0 ]; then failed=1; break; fi
            state "$label ($mode) after session $sess"
        done
        if [[ $failed == 0 && ${PI_TOOL_LOOP:-0} == 1 ]]; then
            python3 -I scripts/bench/pi_tool_loop.py "$PORT" "$OUT/$label.server.log" "$OUT/$label.pi.json" || failed=1
            state "$label ($mode) after Pi"
        fi
    else
        failed=1
        echo "[$(date +%T)] $label: server did not become ready (see $label.server.log)" | tee -a "$OUT/batch.log"
    fi
    kill $spid 2>/dev/null; wait $spid 2>/dev/null
    state "$label ($mode) after"
    if [ "$failed" -ne 0 ]; then exit 1; fi
done
state "batch end"
