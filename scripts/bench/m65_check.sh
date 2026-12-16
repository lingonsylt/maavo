#!/usr/bin/env bash
# M6.5 correctness batch (run under scripts/gpu_run.sh): m65_check.sh <build> <step>...
#   kl (KL gate, ctx 4096), needle (32K + 64K, 3 depths), prefix (5 turns, reuse vs full), dumpa / dumpb (two 16K dumps) + cmp, dump0 (16K dump with MAAVO_PF_M65=0) + cmp0, dumpf + cmpf (final build against dumpa)
# Writes bench/results/m6.5/<step>.log; env MAAVO_PF_* is passed through and logged.
cd "$(dirname "$0")/../.."
B=$1; shift
O=bench/results/m6.5
IQ4=$(ls $HOME/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf)
CP="--experts cache --cache-profile bench/results/m2.3/expert_profile_iq4xs.bin"
run() {   # tag, command...
  local tag=$1; shift
  { echo "start $(date -Is) $(cat /proc/loadavg)"; echo "env: $(env | grep '^MAAVO_PF' | tr '\n' ' ')"; echo "cmd: $*"; } > $O/$tag.log
  "$@" >> $O/$tag.log 2>&1
  echo "exit $? end $(date -Is) $(cat /proc/loadavg)" >> $O/$tag.log
}
for s in "$@"; do
  case $s in
    kl) run kl $B/maavo-run --model "$IQ4" --exec window $CP --ctx 4096 --kl-base bench/results/m2.3/ref-f32/base.kld ;;
    needle) run needle $B/maavo-long --model "$IQ4" --mode needle --lens 32768,65536 --positions 0.1,0.5,0.9 --ctx 65872 --no-mtp ;;
    prefix) run prefix $B/maavo-long --model "$IQ4" --mode prefix --ctx 32768 --kv-int8 0 --chunk 4096 --prefix-mib 2048 ;;
    dumpa|dumpb) run $s $B/maavo-long --model "$IQ4" --mode dump --lens 16384 --dump-n 256 --ctx 16656 --no-mtp --out $O/$s.bin ;;
    dump0) MAAVO_PF_M65=0 run dump0 $B/maavo-long --model "$IQ4" --mode dump --lens 16384 --dump-n 256 --ctx 16656 --no-mtp --out $O/dump0.bin ;;
    cmp) run cmp_ab $B/maavo-long --model "$IQ4" --mode cmp --in1 $O/dumpa.bin --in2 $O/dumpb.bin ;;
    dumpf) run dumpf $B/maavo-long --model "$IQ4" --mode dump --lens 16384 --dump-n 256 --ctx 16656 --no-mtp --out $O/dumpf.bin ;;
    cmpf) run cmp_final $B/maavo-long --model "$IQ4" --mode cmp --in1 $O/dumpa.bin --in2 $O/dumpf.bin ;;
    d4a) run dump4k $B/maavo-long --model "$IQ4" --mode dump --lens 4096 --dump-n 256 --ctx 4368 --no-mtp --out $O/dump4k.bin ;;
    d40) MAAVO_PF_M65=0 run dump4k0 $B/maavo-long --model "$IQ4" --mode dump --lens 4096 --dump-n 256 --ctx 4368 --no-mtp --out $O/dump4k0.bin ;;
    c4) run cmp4k_m64 $B/maavo-long --model "$IQ4" --mode cmp --in1 $O/dump4k0.bin --in2 $O/dump4k.bin ;;
    d4u) MAAVO_PF_M65=0 MAAVO_PF_UPMIX=0 run dump4k_noupmix $B/maavo-long --model "$IQ4" --mode dump --lens 4096 --dump-n 256 --ctx 4368 --no-mtp --out $O/dump4k_noupmix.bin ;;
    c4u) run cmp4k_upmix $B/maavo-long --model "$IQ4" --mode cmp --in1 $O/dump4k_noupmix.bin --in2 $O/dump4k0.bin ;;
    cmp0) run cmp_m64 $B/maavo-long --model "$IQ4" --mode cmp --in1 $O/dump0.bin --in2 $O/dumpa.bin ;;
  esac
done
