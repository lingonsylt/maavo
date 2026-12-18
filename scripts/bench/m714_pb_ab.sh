#!/usr/bin/env bash
# M7.14 paired, interleaved A/B of two phase_bench code objects (ABBA rounds, one maavo-run process per variant per N per round). Hold the GPU lock:
#   scripts/gpu_run.sh scripts/bench/m714_pb_ab.sh <build dir> <out file> <A> <B> [rounds=6] [Ns="1 3"] [modes="0 1 4 5 6 7 8 9 10 13"] [reps=100]
# A / B = <x.co|default>[+VAR=value...]: the phase_bench code object and extra environment of the variant (e.g. solo_0.co+MAAVO_PB_WGS=120)
# Every mode is timed cold (HOT=0, no flush; U = 8 / 13 / 17 / 20 at N = 1..4, the measured expert union sizes, as in m714_pmc_batch.sh) in each process. Summarise with scripts/bench/m714_pb_ab.py <out file>.
set -u
cd "$(dirname "$0")/../.."
B=$1; OUT=$2; CA=$3; CB=$4; RN=${5:-6}; NS=${6:-"1 3"}; MODES=${7:-"0 1 4 5 6 7 8 9 10 13"}; REPS=${8:-100}
IQ4=$(ls $HOME/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf | head -1)
mkdir -p "$(dirname "$OUT")"
echo "# batch start $(date +%T) load $(cut -d' ' -f1-3 /proc/loadavg) MemAvailable $(awk '/MemAvailable/{print $2}' /proc/meminfo) kB; A=$CA B=$CB" >> "$OUT"
for r in $(seq 0 $((RN - 1))); do
  if [ $((r % 2)) = 0 ]; then ORDER="A B"; else ORDER="B A"; fi
  for N in $NS; do
    U=8; [ $N = 2 ] && U=13; [ $N = 3 ] && U=17; [ $N = 4 ] && U=20; SPEC=""
    for m in $MODES; do SPEC="$SPEC${SPEC:+;}$m,$REPS,0,$U,0"; done
    for v in $ORDER; do
      if [ $v = A ]; then VS=$CA; else VS=$CB; fi
      IFS=+ read -r CO ENVS <<< "$VS"
      if [ "$CO" != default ]; then export MAAVO_CODE_phase_bench=$CO; else unset MAAVO_CODE_phase_bench; fi
      EV=(); [ -n "$ENVS" ] && EV=(env ${ENVS//+/ })
      echo "@ round $r variant $v co $CO N=$N $(date +%T) load $(cut -d' ' -f1 /proc/loadavg) env '${ENVS}'" >> "$OUT"
      timeout -k 5 300 "${EV[@]}" scripts/bench/m73_wait_vram.sh $B/maavo-run --model "$IQ4" --cache-profile bench/results/m2.3/expert_profile_iq4xs.bin --no-cache-thread \
        --prompt "$(cat bench/prompts/chat_1.txt)" --n 40 --quiet --exec window --coop --bench-window $N --phase-bench "$SPEC" 2>&1 | grep -E "^phase_bench|sha256|rror|abort|unavailable" >> "$OUT"
    done
  done
  echo "# after round $r $(date +%T) load $(cut -d' ' -f1-3 /proc/loadavg) MemAvailable $(awk '/MemAvailable/{print $2}' /proc/meminfo) kB" >> "$OUT"
done
echo "# batch end $(date +%T) load $(cut -d' ' -f1-3 /proc/loadavg) MemAvailable $(awk '/MemAvailable/{print $2}' /proc/meminfo) kB" >> "$OUT"
