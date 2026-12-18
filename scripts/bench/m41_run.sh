#!/usr/bin/env bash
# M4.1 measurement: expert cache + miss lane. For one model file: plain vs speculative decoding (fixed k = 1, 2, 3 and adaptive, V = 32768) per M5.2 prompt with the
# cache counters of the timed runs, and the per-token latency distribution of plain decoding for three prompts. The GPU must be free (Strata stopped).
#   scripts/bench/m41_run.sh <iq4xs|iq3xxs> <tag> [maavo-run options, e.g. --cache-slots 100]
# M5.4: MTP_FILE=<gguf> loads block 40 from that file (--mtp-file on the speculative runs); the plain latency runs do not use the MTP and are skipped then.
# Output: bench/results/m4.1/<tag>/<prompt>.txt (spec) and lat_<prompt>.txt (plain, per-token latency)
set -u
cd "$(dirname "$0")/../.."
BIN=${MAAVO_RUN:-build_gpu/maavo-run}   # M6.2: MAAVO_RUN=<build dir>/maavo-run selects another binary
which=${1:?iq4xs|iq3xxs}
tag=${2:?tag}
shift 2
case "$which" in
  iq4xs)  MODEL=$(ls ~/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-IQ4_XS/*00001-of-00002.gguf | head -1)
          PROFILE=bench/results/m2.3/expert_profile_iq4xs.bin ;;
  iq3xxs) MODEL=$(ls ~/ai/models/gguf/unsloth-qwen4/UD-IQ3_XXS/*00001-of-00002.gguf | head -1)
          PROFILE=${M41_PROFILE_IQ3:-bench/results/m2.3/expert_profile_iq4xs.bin} ;;   # the profile of the UD-IQ4_XS routing seeds the IQ3_XXS cache too (same base model; only a warm start)
  *) echo "unknown model $which"; exit 2 ;;
esac
mtpf=()
[ -n "${MTP_FILE:-}" ] && mtpf=(--mtp-file "$MTP_FILE")
prof=()
[ -n "$PROFILE" ] && prof=(--cache-profile "$PROFILE")
out=bench/results/m4.1/$tag
mkdir -p "$out"
echo "model $MODEL  profile ${PROFILE:-none}" | tee "$out/info.txt"
free -m | tee -a "$out/info.txt"
# free RAM while the engine holds its pinned store: one sample every 5 s (the minimum of the "available" column is reported)
( while :; do echo "$(date +%T) $(free -m | sed -n 2p)" >> "$out/free_samples.txt"; sleep 5; done ) &
sampler=$!
trap 'kill "$sampler" 2>/dev/null || true' EXIT
for f in bench/prompts/{chat,code,math}_{1,2,3}.txt bench/mtp_study/prompts/ml_{de,zh,sv}.txt; do
    name=$(basename "$f" .txt)
    echo "== $name"
    python3 scripts/bench/arm_hashes.py "$BIN" > "$out/$name.arm.json" || exit 1
    $BIN --model "$MODEL" --prompt "$(cat "$f")" --exec window --coop --experts cache "${prof[@]}" --spec 1,2,3,a --n 256 --runs 3 --quiet "${mtpf[@]}" "$@" > "$out/$name.txt" 2> "$out/$name.err" || echo "FAILED $name"
done
for name in chat_1 code_1 math_1; do
    [ -n "${MTP_FILE:-}" ] && break
    echo "== latency $name"
    python3 scripts/bench/arm_hashes.py "$BIN" > "$out/lat_$name.arm.json" || exit 1
    $BIN --model "$MODEL" --prompt "$(cat bench/prompts/$name.txt)" --exec window --coop --experts cache "${prof[@]}" --n 512 --quiet "$@" > "$out/lat_$name.txt" 2> "$out/lat_$name.err" || echo "FAILED lat_$name"
done
free -m | tee -a "$out/info.txt"
echo done
