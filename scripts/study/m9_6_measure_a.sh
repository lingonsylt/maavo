#!/usr/bin/env bash
# M9.6 batch A: CPU expert throughput / latency with the GPU idle. Run as: scripts/gpu_run.sh scripts/study/m9_6_measure_a.sh <bindir> <outfile>
set -u
B="${1:?bindir}"; OUT="${2:?outfile}"; M=$(cat "$(dirname "$OUT")/model_path.txt"); X="$B/m9_6_cpu_expert"
{
echo "# batch A (GPU idle) $(date -Is)"; echo "uptime: $(uptime)"; grep -E "MemAvailable" /proc/meminfo; echo "gpu busy%: $(cat /sys/class/drm/card*/device/gpu_busy_percent 2>/dev/null | tr '\n' ' ')"
echo "## DDR5 streaming read ceiling"; for r in 1 2; do $X bw --model "$M" --threads 1,2,3,4,5,6,8,12 --secs 1 | grep -v "^#"; done
echo "## barrier"; $X barrier --threads 2,3,4,6,12
echo "## single thread split"; for t in 2 1; do $X split --model "$M" --T 1,2,4,8 --terms $t | grep -v "^#"; done
echo "## throughput terms=2"; $X tput --model "$M" --T 1,2,4,8 --threads 1,2,3,4,5,6,12 --terms 2 --secs 2 | grep -v "^#"
echo "## throughput terms=1"; $X tput --model "$M" --T 1,2,4,8 --threads 6,12 --terms 1 --secs 2 | grep -v "^#"
echo "## latency (one layer call; rows split over threads)"
for E in 1 4 8; do $X lat --model "$M" --E $E --T 1,2,4,8 --threads 1,2,4,6,12 --terms 2 --iters 600 | grep -v "^#"; done
$X lat --model "$M" --E 4 --T 1 --threads 3,5 --terms 2 --iters 600 | grep -v "^#"
for E in 16 32; do $X lat --model "$M" --E $E --T 1,2,4,8 --threads 6,12 --terms 2 --iters 200 | grep -v "^#"; done
echo "uptime at end: $(uptime)"
} > "$OUT" 2>&1
