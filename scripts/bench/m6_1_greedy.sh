#!/usr/bin/env bash
# M6.1: greedy continuation after the prompt, teacher-forced prefill vs batched prefill (same engine options), per prompt file. Run through the GPU lock:
#   scripts/gpu_run.sh scripts/bench/m6_1_greedy.sh <build dir> <model shard1> <experts: vram|cache|host> <exec: ops|window> <out log> [n]
set -u
B=$1; MODEL=$2; EXP=$3; EXEC=$4; OUT=$5; N=${6:-64}
extra=()
[ "$EXP" = cache ] && [ -f bench/results/m2.3/expert_profile_iq4xs.bin ] && extra=(--cache-profile bench/results/m2.3/expert_profile_iq4xs.bin)
: > $OUT
bad=0
for f in bench/prompts/*.txt; do
  for mode in teacher batched; do
    $B/maavo-run --model "$MODEL" --prompt "$(cat $f)" --n $N --ids --quiet --exec $EXEC --experts $EXP --prefill $mode "${extra[@]}" > /tmp/m61_$mode.out 2>/tmp/m61_$mode.err
    grep '^ids:' /tmp/m61_$mode.out > /tmp/m61_$mode.ids
  done
  if cmp -s /tmp/m61_teacher.ids /tmp/m61_batched.ids; then r=EQUAL; else r=DIFFERENT; bad=$((bad+1)); fi
  echo "$f: $r ($(wc -w < /tmp/m61_batched.ids) words)" | tee -a $OUT
  if [ $r = DIFFERENT ]; then echo " teacher: $(cat /tmp/m61_teacher.ids)" >> $OUT; echo " batched: $(cat /tmp/m61_batched.ids)" >> $OUT; fi
  grep -h '^prefill' /tmp/m61_teacher.out /tmp/m61_batched.out | tee -a $OUT
done
echo "prompts with a different continuation: $bad" | tee -a $OUT
