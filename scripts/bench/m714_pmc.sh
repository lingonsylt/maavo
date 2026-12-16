#!/usr/bin/env bash
# M7.14 hardware counters (rocprofv3 --pmc) on the phase_bench dispatches (one dispatch = REPS repetitions of one phase) or on the real window kernel.
# Hold the GPU lock for the whole call:
#   scripts/gpu_run.sh scripts/bench/m714_pmc.sh <build dir> <outdir> <tag> <N> "<phase-bench spec>" "<counters...>" [kernel regex, default phase_bench]
# With an empty spec the real decode window kernel is profiled (maavo-run --bench-window N replay of chat_1).
set -u
cd "$(dirname "$0")/../.."
B=$1; OUT=$2; TAG=$3; N=$4; SPEC=$5; PMC=$6; RX=${7:-phase_bench}
R=$HOME/.local/opt/rocm-sdk-7.13
IQ4=$(ls $HOME/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf | head -1)
mkdir -p "$OUT"
# the HSA runtime dlopens the unversioned libhsa-amd-aqlprofile64.so, the SDK ships only .so.1: a symlink in our own results dir (the SDK is not modified)
export LD_LIBRARY_PATH=$PWD/bench/results/m7.14/libshim${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
PB=(); [ -n "$SPEC" ] && PB=(--phase-bench "$SPEC")
echo "# $TAG N=$N spec '$SPEC' pmc '$PMC' regex $RX start $(date +%T) load $(cut -d' ' -f1-3 /proc/loadavg) MemAvailable $(awk '/MemAvailable/{print $2}' /proc/meminfo) kB" >> "$OUT/runs.log"
timeout -k 5 ${TMO:-300} scripts/bench/m73_wait_vram.sh $R/bin/rocprofv3 --pmc $PMC --kernel-include-regex "$RX" -d "$OUT/$TAG" -o "$TAG" --output-format csv -- \
  $B/maavo-run --model "$IQ4" --cache-profile bench/results/m2.3/expert_profile_iq4xs.bin --no-cache-thread \
  --prompt "$(cat bench/prompts/chat_1.txt)" --n 40 --quiet --exec window --coop --bench-window $N "${PB[@]}" > "$OUT/$TAG.stdout" 2> "$OUT/$TAG.stderr"
rc=$?
echo "# $TAG exit $rc end $(date +%T) load $(cut -d' ' -f1-3 /proc/loadavg)" >> "$OUT/runs.log"
exit $rc
