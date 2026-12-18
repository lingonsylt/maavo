#!/usr/bin/env bash
# M7.5 quick benchmark: ONE engine process (maavo-long --mode quick), UD-IQ4_XS + updated MTP + expert profile, about 3 to 5 minutes.
#   scripts/bench/quick.sh <build dir> [tag]
# Measures: plain and adaptive-speculative decode on chat_1 / code_1 / math_1 (run 0 is a warm-up, 2 counted runs, the spec output must equal the plain output),
# batched prefill at 16K, plain and adaptive-spec decode at 32K depth (the 32K prompt is prefilled once; later runs restore its prefix checkpoint, so they cost the decode only).
# Prints one summary table. Output: bench/results/quick/<tag>/{run.log,summary.txt,open_profile.txt}. Default tag: the date and time.
# The script takes the GPU lock itself (scripts/gpu_run.sh) unless MAAVO_GPU_LOCKED=1 says the caller already holds it.
# Options through the environment: RUNS (2), N (256 new tokens), QPREFILL (16384), QDEPTH (32768), MODEL, MTP_FILE, EXTRA (more maavo-long options).
set -u
cd "$(dirname "$0")/../.."
B=${1:?usage: scripts/bench/quick.sh <build dir> [tag]}
TAG=${2:-$(date +%Y%m%d_%H%M%S)}
if [ "${MAAVO_GPU_LOCKED:-0}" != 1 ]; then
    exec scripts/gpu_run.sh env MAAVO_GPU_LOCKED=1 bash scripts/bench/quick.sh "$B" "$TAG"
fi
OUT=bench/results/quick/$TAG
mkdir -p "$OUT"
MODEL=${MODEL:-$(ls $HOME/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf | head -1)}
MTP=${MTP_FILE:-$HOME/ai/models/gguf/unsloth-qwen4/MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf}
PROFILE=bench/results/m2.3/expert_profile_iq4xs.bin
[ -x "$B/maavo-long" ] || { echo "quick.sh: $B/maavo-long not found (build it first)"; exit 2; }
# M7.11: MemAvailable and swap use at the start, with a warning when too little memory is available for an engine open (never refuses; scripts/memcheck.sh)
source scripts/memcheck.sh; maavo_memcheck "quick.sh start" 2>&1 | tee -a "$OUT/info.txt"

{ echo "build $B  commit $(git rev-parse --short HEAD 2>/dev/null)  tag $TAG  $(date)"; echo "model $MODEL"; free -m | sed -n 2p; } > "$OUT/info.txt"
t0=$(date +%s)
python3 scripts/bench/arm_hashes.py "$B/maavo-long" > "$OUT/arm.json" || exit 1
MAAVO_OPEN_PROFILE=1 "$B/maavo-long" --model "$MODEL" --mode quick --cache-profile "$PROFILE" --mtp-file "$MTP" \
  --runs "${RUNS:-2}" --n "${N:-256}" --qprefill "${QPREFILL:-16384}" --qdepth "${QDEPTH:-32768}" --summary-file "$OUT/summary.txt" ${EXTRA:-} > "$OUT/run.log" 2> "$OUT/stderr.log"
rc=$?
grep -E "^engine:" "$OUT/stderr.log" > "$OUT/open_profile.txt"
echo "wall $(( $(date +%s) - t0 )) s, exit $rc  (log: $OUT/run.log)"
sed -n '/^QUICK SUMMARY/,$p' "$OUT/run.log"
[ $rc -eq 0 ] || { echo "FAILED, last lines of stderr:"; tail -5 "$OUT/stderr.log"; }
exit $rc
