#!/usr/bin/env bash
# M6.5 prefill timing batch (copy of m64_run.sh with the m6.5 output dir). Run through the GPU lock as ONE batch:
#   scripts/gpu_run.sh scripts/bench/m64_run.sh <build dir> <tag> <maavo-run prefill args...>
# Logs uptime and MemAvailable at the start and the end, samples the shader clock / power (hwmon) every 50 ms during the run,
# and writes everything to bench/results/m6.4/<tag>.log (+ <tag>.clk). Example args:
#   --prefill-bench 4096,16384,32768 --runs 3 --prefill-prof
#   --prefill-bench 8192 --prefill-incr 49152 --incr-state bench/results/m6.4/incr49152.state --bench-text bench/long/long_corpus.txt --runs 5
#   --prefill-bench 16384 --runs 6 --prefill-ab MAAVO_PF_X:0:1
set -u
B=$1
TAG=$2
shift 2
OUT=${M65_OUT:-bench/results/m6.5}
mkdir -p $OUT
IQ4=$(ls $HOME/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf)
H=$(ls -d /sys/class/drm/card1/device/hwmon/hwmon*)
LOG=$OUT/$TAG.log
{
  echo "== m65_run $TAG  build $B  commit $(git rev-parse --short HEAD) (+ uncommitted tree)  $(date -Is)"
  echo "start: uptime $(uptime)"
  echo "start: $(grep MemAvailable /proc/meminfo)  swap used $(free -m | awk '/Swap/{print $3}') MiB"
  echo "power cap $(cat $H/power1_cap) uW, perf level $(cat /sys/class/drm/card1/device/power_dpm_force_performance_level 2>/dev/null)"
  python3 scripts/bench/arm_hashes.py "$B/maavo-run" || exit 1
  echo "cmd: $B/maavo-run --model <IQ4_XS> --exec window --experts cache --cache-profile bench/results/m2.3/expert_profile_iq4xs.bin --prefill batched $*"
} > $LOG
( while true; do echo "$(date +%s.%N) $(cat $H/freq1_input) $(cat $H/power1_average)"; sleep 0.05; done > $OUT/$TAG.clk ) &
SP=$!
$B/maavo-run --model "$IQ4" --exec window --experts cache --cache-profile bench/results/m2.3/expert_profile_iq4xs.bin --prefill batched "$@" >> $LOG 2>&1
RC=$?
kill $SP
{
  echo "exit $RC"
  echo "end: uptime $(uptime)"
  echo "end: $(grep MemAvailable /proc/meminfo)  swap used $(free -m | awk '/Swap/{print $3}') MiB"
} >> $LOG
python3 - "$OUT/$TAG.clk" >> $LOG <<'EOF'
import sys
v = [l.split() for l in open(sys.argv[1]) if len(l.split()) == 3]
busy = [(float(a) / 1e6, float(b) / 1e6) for _, a, b in v if float(b) / 1e6 > 120]   # samples with more than 120 W (GPU busy)
if busy:
    s = sorted(x for x, _ in busy); p = sorted(y for _, y in busy)
    print(f"clock while busy (>120 W, {len(busy)} samples of 50 ms): sclk median {s[len(s)//2]:.0f} MHz (p10 {s[len(s)//10]:.0f}, p90 {s[len(s)*9//10]:.0f}), power median {p[len(p)//2]:.1f} W")
else:
    print("clock: no busy samples")
EOF
tail -3 $LOG
exit "$RC"
