#!/usr/bin/env bash
# M6.8 correctness batch (run under scripts/gpu_run.sh): m68_check.sh <build> <step>...
#   kl (KL gate, ctx 4096), needle (32K + 64K, 3 depths), prefix (5 turns, reuse vs full),
#   dumpa / dumpb (two 16K dumps) + cmp, dump0 (16K dump with MAAVO_PF_M68=0) + cmp0,
#   dump8 / dump80 (16K dumps with the int8 KV cache, M6.8 on / off) + cmp8
# Writes bench/results/m6.8/<step>.log; env MAAVO_PF_* is passed through and logged.
set -eu
cd "$(dirname "$0")/../.."
B=$1; shift
O=${M68_OUT:-bench/results/m6.8}
mkdir -p $O
IQ4=$(ls $HOME/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf)
CP="--experts cache --cache-profile bench/results/m2.3/expert_profile_iq4xs.bin"
run() {   # tag, command...
  local tag=$1; shift
  { echo "start $(date -Is) $(cat /proc/loadavg)"; echo "env: $(env | grep '^MAAVO_PF' | tr '\n' ' ')"; echo "cmd: $*"; } > $O/$tag.log
  python3 scripts/bench/arm_hashes.py "$1" > "$O/$tag.arm.json"
  local rc=0
  "$@" >> "$O/$tag.log" 2>&1 || rc=$?
  echo "exit $rc end $(date -Is) $(cat /proc/loadavg)" >> "$O/$tag.log"
  return "$rc"
}
for s in "$@"; do
  case $s in
    kl) run kl $B/maavo-run --model "$IQ4" --exec window $CP --ctx 4096 --kl-base bench/results/m2.3/ref-f32/base.kld ;;
    needle) run needle $B/maavo-long --model "$IQ4" --mode needle --lens 32768,65536 --positions 0.1,0.5,0.9 --ctx 65872 --no-mtp ;;
    prefix) run prefix $B/maavo-long --model "$IQ4" --mode prefix --ctx 32768 --kv-int8 0 --chunk 4096 --prefix-mib 2048 ;;
    dumpa|dumpb) run $s $B/maavo-long --model "$IQ4" --mode dump --lens 16384 --dump-n 256 --ctx 16656 --no-mtp --out $O/$s.bin ;;
    dump0) MAAVO_PF_M68=0 run dump0 $B/maavo-long --model "$IQ4" --mode dump --lens 16384 --dump-n 256 --ctx 16656 --no-mtp --out $O/dump0.bin ;;
    dumps) run dumps $B/maavo-long --model "$IQ4" --mode dump --lens 300 --dump-n 256 --ctx 4096 --no-mtp --out $O/dumps.bin ;;
    dumps0) MAAVO_PF_M68=0 run dumps0 $B/maavo-long --model "$IQ4" --mode dump --lens 300 --dump-n 256 --ctx 4096 --no-mtp --out $O/dumps0.bin ;;
    dump8) run dump8 $B/maavo-long --model "$IQ4" --mode dump --lens 16384 --dump-n 256 --ctx 16656 --kv-int8 1 --no-mtp --out $O/dump8.bin ;;
    dump80) MAAVO_PF_M68=0 run dump80 $B/maavo-long --model "$IQ4" --mode dump --lens 16384 --dump-n 256 --ctx 16656 --kv-int8 1 --no-mtp --out $O/dump80.bin ;;
    cmp8) run cmp8 $B/maavo-long --model "$IQ4" --mode cmp --in1 $O/dump80.bin --in2 $O/dump8.bin ;;
    cmp) run cmp_ab $B/maavo-long --model "$IQ4" --mode cmp --in1 $O/dumpa.bin --in2 $O/dumpb.bin ;;
    cmp0) run cmp_m68_0 $B/maavo-long --model "$IQ4" --mode cmp --in1 $O/dump0.bin --in2 $O/dumpa.bin ;;
    cmps) run cmp_short $B/maavo-long --model "$IQ4" --mode cmp --in1 $O/dumps0.bin --in2 $O/dumps.bin ;;
    *) echo "unavailable: unknown step $s" >&2; exit 2 ;;
  esac
done
