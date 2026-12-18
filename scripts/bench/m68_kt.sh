#!/usr/bin/env bash
# M6.8 kernel trace (rocprofv3 --kernel-trace --stats) of one maavo-run prefill bench. Run under scripts/gpu_run.sh.
#   m68_kt.sh <build> <tag> <maavo-run prefill args...>     writes bench/results/m6.8/kt_<tag>/ (kt_kernel_stats.csv, run.log, top.txt)
set -eu
cd "$(dirname "$0")/../.."
B=$1; TAG=$2; shift 2
O=bench/results/m6.8/kt_$TAG
mkdir "$O" || { echo "unavailable: cannot create fresh trace directory $O" >&2; exit 1; }
IQ4=$(ls $HOME/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf)
R=$HOME/.local/opt/rocm-sdk-7.13
{ echo "start $(date -Is) $(cat /proc/loadavg)"; echo "env: $(env | grep '^MAAVO_PF' | tr '\n' ' ')"; echo "args: $*"; } > $O/run.log
python3 scripts/bench/arm_hashes.py "$B/maavo-run" > "$O/arm.json"
$R/bin/rocprofv3 --kernel-trace --stats -f csv -d $O -o kt -- $B/maavo-run --model "$IQ4" --exec window --experts cache --cache-profile bench/results/m2.3/expert_profile_iq4xs.bin --prefill batched "$@" >> $O/run.log 2>&1
echo "exit $? end $(date -Is) $(cat /proc/loadavg)" >> $O/run.log
f=$(find $O -name kt_kernel_stats.csv | head -1)
python3 - "$f" > $O/top.txt <<'PY'
import csv, sys
for x in list(csv.DictReader(open(sys.argv[1])))[:60]:
    print(f"{x['Name'][:44]:44s} calls {x['Calls']:>6s} total {float(x['TotalDurationNs'])/1e6:9.2f} ms avg {float(x['AverageNs'])/1e3:9.1f} us")
PY
find $O -name "*.csv" ! -name "*stats*" -delete
head -40 "$O/top.txt"
