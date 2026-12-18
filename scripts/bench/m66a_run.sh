#!/usr/bin/env bash
# M6.6a prefill batch (run as ONE batch under scripts/gpu_run.sh): scripts/bench/m66a_run.sh <build dir> <tag> [VAR=value ...] -- <maavo-run prefill args...>
# Logs uptime / MemAvailable at start and end; writes bench/results/m6.6a/<tag>.log. Defaults: UD-IQ4_XS, window, expert cache with the M2.3 profile, batched prefill.
set -u
cd "$(dirname "$0")/../.."
B=$1; TAG=$2; shift 2
ENVS=()
while [ $# -gt 0 ] && [ "$1" != "--" ]; do ENVS+=("$1"); shift; done
[ "${1:-}" = "--" ] && shift
OUT=$PWD/bench/results/m6.6a
mkdir -p $OUT
IQ4=$(ls $HOME/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf)
LOG=$OUT/$TAG.log
{
  echo "== m66a_run $TAG  build $B  commit $(git rev-parse --short HEAD) (+ uncommitted tree)  $(date -Is)"
  echo "start: uptime $(uptime)"
  echo "start: $(grep MemAvailable /proc/meminfo)"
  echo "env: ${ENVS[*]:-}"
  env "${ENVS[@]}" python3 scripts/bench/arm_hashes.py "$B/maavo-run" || exit 1
  echo "cmd: $B/maavo-run --model <IQ4_XS> --exec window --experts cache --cache-profile bench/results/m2.3/expert_profile_iq4xs.bin --prefill batched $*"
} > $LOG
env "${ENVS[@]}" $B/maavo-run --model "$IQ4" --exec window --experts cache --cache-profile bench/results/m2.3/expert_profile_iq4xs.bin --prefill batched "$@" >> $LOG 2>&1
RC=$?
{ echo "exit $RC"; echo "end: uptime $(uptime)"; echo "end: $(grep MemAvailable /proc/meminfo)"; } >> $LOG
grep -E "^AB|median|exit" $LOG | tail -12
