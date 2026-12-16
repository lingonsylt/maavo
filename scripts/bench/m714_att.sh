#!/usr/bin/env bash
# M7.14 thread trace (rocprofv3 --att) of one kernel: a phase_bench dispatch (spec "MODE,REPS,HOT,U,0") or, with an empty spec, the real window kernel
# (--kernel-iteration-range picks one dispatch). Hold the GPU lock:
#   scripts/gpu_run.sh scripts/bench/m714_att.sh <build dir> <outdir> <tag> <N> "<spec>" [kernel regex] [iteration range, e.g. "[60]"] [extra maavo-run args]
set -u
cd "$(dirname "$0")/../.."
B=$1; OUT=$2; TAG=$3; N=$4; SPEC=$5; RX=${6:-phase_bench}; IT=${7:-}; EXTRA=${8:-}
R=$HOME/.local/opt/rocm-sdk-7.13
export LD_LIBRARY_PATH=$PWD/bench/results/m7.14/libshim${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
IQ4=$(ls $HOME/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf | head -1)
mkdir -p "$OUT"
PB=(); [ -n "$SPEC" ] && PB=(--phase-bench "$SPEC")
ITA=(); [ -n "$IT" ] && ITA=(--kernel-iteration-range "$IT")
echo "# $TAG N=$N spec '$SPEC' regex $RX it '$IT' cu ${ATT_CU:-1} simd ${ATT_SIMD:-0} start $(date +%T) load $(cut -d' ' -f1-3 /proc/loadavg) MemAvailable $(awk '/MemAvailable/{print $2}' /proc/meminfo) kB" >> "$OUT/runs.log"
timeout -k 5 ${TMO:-400} scripts/bench/m73_wait_vram.sh $R/bin/rocprofv3 --att --att-library-path $PWD/bench/results/m7.14/libshim --att-target-cu ${ATT_CU:-1} --att-simd-select ${ATT_SIMD:-0} \
  --att-buffer-size ${ATT_BUF:-536870912} --kernel-include-regex "$RX" "${ITA[@]}" -d "$OUT/$TAG" -o "$TAG" --output-format csv -- \
  $B/maavo-run --model "$IQ4" --cache-profile bench/results/m2.3/expert_profile_iq4xs.bin --no-cache-thread \
  --prompt "$(cat bench/prompts/chat_1.txt)" --n ${NGEN:-40} --quiet --exec window --coop --bench-window $N "${PB[@]}" $EXTRA > "$OUT/$TAG.stdout" 2> "$OUT/$TAG.stderr"
rc=$?
echo "# $TAG exit $rc end $(date +%T) load $(cut -d' ' -f1-3 /proc/loadavg) size $(du -sh "$OUT/$TAG" 2>/dev/null | cut -f1)" >> "$OUT/runs.log"
exit $rc
