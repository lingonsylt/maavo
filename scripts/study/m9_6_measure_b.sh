#!/usr/bin/env bash
# M9.6 batch B: paired idle / concurrent-GPU runs of the CPU expert benchmark. The concurrent condition is a GPU kernel streaming random 1.7 MB records from a
# pinned host buffer (m9_6_gpu_stream) while the CPU benchmark runs. Run as: scripts/gpu_run.sh scripts/study/m9_6_measure_b.sh <bindir> <outfile>
set -u
B="${1:?bindir}"; OUT="${2:?outfile}"; D="$(dirname "$OUT")"; M=$(cat "$D/model_path.txt"); X="$B/m9_6_cpu_expert"; G="$B/m9_6_gpu_stream"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
now_ms() { date +%s%3N; }
paired() {   # label, then the benchmark command
  local label="$1"; shift
  echo "### $label  [idle]"; "$@" | grep -v "^#"
  rm -f "$D/stop.flag"; "$G" --secs 120 --stop-file "$D/stop.flag" > "$D/gpu_stream_$$.log" 2>&1 &
  local gp=$!; sleep 4
  local a; a=$(now_ms); echo "### $label  [GPU zero-copy stream running]"; "$@" | grep -v "^#"; local b; b=$(now_ms)
  touch "$D/stop.flag"; wait $gp; rm -f "$D/stop.flag"
  python3 -I "$HERE/m9_6_gpu_window.py" "$D/gpu_stream_$$.log" "$a" "$b"
}
{
echo "# batch B $(date -Is)"; echo "uptime: $(uptime)"; grep MemAvailable /proc/meminfo
echo "### GPU stream alone (CPU idle)"; rm -f "$D/stop.flag"; "$G" --secs 6 > "$D/gpu_alone_$$.log" 2>&1; python3 -I "$HERE/m9_6_gpu_window.py" "$D/gpu_alone_$$.log" 0 99999999999999
paired "DDR5 streaming read, 6 threads" "$X" bw --model "$M" --threads 6 --secs 3
paired "DDR5 streaming read, 12 threads" "$X" bw --model "$M" --threads 12 --secs 3
paired "DDR5 streaming read, 3 threads" "$X" bw --model "$M" --threads 3 --secs 3
for T in 1 2 4 8; do paired "tput terms=2 T=$T 6 threads" "$X" tput --model "$M" --T $T --threads 6 --terms 2 --secs 3; done
for T in 1 8; do paired "tput terms=2 T=$T 12 threads" "$X" tput --model "$M" --T $T --threads 12 --terms 2 --secs 3; done
paired "tput terms=2 T=1 3 threads" "$X" tput --model "$M" --T 1 --threads 3 --terms 2 --secs 3
paired "lat E=4 T=1 6 threads" "$X" lat --model "$M" --E 4 --T 1 --threads 6 --terms 2 --iters 1500
paired "lat E=4 T=1 3 threads" "$X" lat --model "$M" --E 4 --T 1 --threads 3 --terms 2 --iters 1500
paired "lat E=32 T=2 6 threads" "$X" lat --model "$M" --E 32 --T 2 --threads 6 --terms 2 --iters 200
echo "uptime at end: $(uptime)"
} > "$OUT" 2>&1
