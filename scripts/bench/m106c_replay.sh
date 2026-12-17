#!/usr/bin/env bash
# Correctness only. Run from the repo root, outside the GPU lock.
set -euo pipefail
out=${1:-bench/results/m10.6c/replay}
build=${2:-build_release}
mkdir -p "$out"
if [[ -e "$out/ram" || -e "$out/disk" ]]; then
    echo "Use a fresh output directory to avoid mixing replays" >&2
    exit 1
fi
sha256sum "$build/maavo-server" "$build"/hip/*.co > "$out/build.sha256"
export AGENTS=3 SESSION_HEADER=1 TURNS=11 REPLAY_ARGS="--temperature 0" SESSIONS=1
for arm in ram disk; do
    budget=4096
    if [[ $arm == disk ]]; then budget=1024; fi   # holds one image (400-1000 MiB), so the others spill
    scripts/gpu_run.sh nice -n 19 ionice -c 3 scripts/bench/agent_replay.sh "$out/$arm" "$build" \
        "$arm|warm|--sessions 4 --park-mib $budget --park-spill-gib 16"
    log="$out/$arm/$arm.server.log"
    grep -q 'client exit 0' "$out/$arm/batch.log"
    [[ $(wc -l < "$out/$arm/${arm}_s1.jsonl") -eq $((AGENTS * TURNS)) ]]
    if grep -Eq 'spill_error=|spill_restore_error=|dropped=|evicted=|pf_resume_inexact=[1-9]' "$log"; then
        echo "Unexpected loss or inexact resume in $log" >&2
        exit 1
    fi
done
grep -q 'route=unpark ' "$out/ram/ram.server.log"
grep -q 'route=spill-restore ' "$out/disk/disk.server.log"
python3 -I scripts/bench/m106c_compare.py "$out/ram/ram_s1.jsonl" "$out/disk/disk_s1.jsonl"
