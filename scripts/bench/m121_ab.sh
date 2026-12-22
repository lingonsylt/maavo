#!/usr/bin/env bash
# M12.1: the regular model (UD-IQ4_XS) on two builds, in one lock hold (planned under 15 minutes):
#   scripts/gpu_run.sh scripts/bench/m121_ab.sh <build A, main> <build B, this task> <out dir>
#   1. exactness: greedy ids of 3 prompts (256 tokens) and the per-position KLD file of one 4096-token chunk (batched prefill) must be identical byte for byte
#   2. speed: A B B A (M121_ORDER), each: plain and speculative (adaptive) decode of the 3 prompts, 256 tokens; then batched prefill of 4096 and 16384 tokens
# Waits (inside the hold, at most 3 minutes) for a load average of 2 before every speed run, and logs it at the start and the end of the run. Env: M121_BASE, M121_PROFILE as in m121_ad.sh
set -eu
cd "$(dirname "$0")/../.."
A=$1 B=$2 O=$3
mkdir -p "$O"
M=$(ls "$HOME"/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf | head -1)
MTPF=$HOME/ai/models/gguf/unsloth-qwen4/MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf
BASE=${M121_BASE:-bench/results/m2.3/ref-f32/base.kld}
C=(--model "$M" --exec window --coop --experts cache --cache-profile "${M121_PROFILE:-bench/results/m2.3/expert_profile_iq4xs.bin}")
build() { [ "$1" = A ] && echo "$A" || echo "$B"; }
M121_EXACT=${M121_EXACT:-1}   # 0: skip part 1
if [ "$M121_EXACT" = 1 ]; then
rm -f "$O"/ids_* "$O"/kld_*
for x in A B; do
  for p in chat_1 code_1 math_1; do
    "$(build $x)/maavo-run" "${C[@]}" --prompt "$(cat bench/prompts/$p.txt)" --n 256 --ids --quiet > "$O/ids_${x}_$p.txt" 2> "$O/ids_${x}_$p.log"
  done
  "$(build $x)/maavo-run" "${C[@]}" --ctx 4096 --prefill batched --kl-base "$BASE" --chunks 1 --kld-out "$O/kld_$x.bin" > "$O/kld_$x.log" 2>&1
done
for p in chat_1 code_1 math_1; do
  for x in A B; do grep -aE '^ids:' "$O/ids_${x}_$p.txt" > "$O/ids_${x}_$p.only" || true; done
  [ -s "$O/ids_A_$p.only" ] || { echo "no ids found for $p" >&2; exit 1; }
  cmp -s "$O/ids_A_$p.only" "$O/ids_B_$p.only" && echo "greedy ids $p: identical" || echo "greedy ids $p: DIFFERENT"
done
cmp -s "$O/kld_A.bin" "$O/kld_B.bin" && [ -s "$O/kld_A.bin" ] && echo "KLD file, chunk 1: identical" || echo "KLD file, chunk 1: DIFFERENT"
fi
rm -f "$O"/speed_*
i=0
for x in ${M121_ORDER:-A B B A}; do
  for _ in $(seq 36); do awk '{exit !($1>2.0)}' /proc/loadavg || break; sleep 5; done   # the opens of the previous run raise the load average
  i=$((i+1)); L=$O/speed_${i}_$x.log
  { uptime; grep MemAvailable /proc/meminfo; } > "$L"
  for p in chat_1 code_1 math_1; do
    "$(build $x)/maavo-run" "${C[@]}" --prompt "$(cat bench/prompts/$p.txt)" --spec a --mtp-vocab 32768 --mtp-list config/draft_vocab_corpus.i32 --mtp-file "$MTPF" --n 256 --runs 1 --quiet 2>/dev/null |
      grep -E '^(plain|spec a)|^exactness' | sed "s/^/$p /" >> "$L"
  done
  "$(build $x)/maavo-run" "${C[@]}" --ctx 20480 --prefill batched --prefill-bench 4096,16384 --runs 3 2>/dev/null | grep -aE 'prefill|tok/s' | sed 's/^/prefill /' >> "$L"
  uptime >> "$L"
done
