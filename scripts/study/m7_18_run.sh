#!/usr/bin/env bash
# M7.18 measurement groups. Each group is ONE lock hold (< 5 min):  scripts/study/m7_18_run.sh <group> [outdir]
# Output: <outdir>/<group>.txt (default bench/results/m7.18). Build first: scripts/study/m7_18_build.sh
set -u
cd "$(dirname "$0")/../.."
G=${1:?group}; O=${2:-bench/results/m7.18}; B=$O/b
GAP="$B/gap --co $B/k.co --warm 300"; AQL="$B/aql --co $B/k_raw.co"
log() { echo "# $* | load $(cut -d' ' -f1-3 /proc/loadavg) | $(date +%T)"; }
run() { log "$*"; "$@" 2>&1; }
exec > "$O/$G.txt" 2>&1
case $G in
api)    # launch API at 60 WGs, spin 30 us, plus spin 0 (host-bound)
  A=""; for api in modk modcoop hipk hipcoop extk extmod extany; do A="$A --cfg $api:k_scratch:60:30"; done
  run $GAP --M 200 --reps 10 --rounds 3 $A
  A=""; for api in modk modcoop hipk hipcoop extk extmod; do A="$A --cfg $api:k_scratch:60:0"; done
  run $GAP --M 200 --reps 10 --rounds 3 $A ;;
kern)   # footprint: LDS / VGPR / scratch / kernarg size / grid barrier, normal and cooperative
  A=""; for k in k_base k_lds k_vgpr k_scratch k_big k_pad256 k_pad1024 k_pad3000; do A="$A --cfg modk:$k:60:30 --cfg modcoop:$k:60:30"; done
  run $GAP --M 200 --reps 10 --rounds 3 $A ;;
grid)   # WG count; occupancy
  A=""; for w in 1 15 60 90 120 240 480; do A="$A --cfg modk:k_scratch:$w:30 --cfg modk:k_big:$w:30"; done; for w in 1 15 60 90 120; do A="$A --cfg modcoop:k_scratch:$w:30"; done; for w in 1 15 60; do A="$A --cfg modcoop:k_big:$w:30"; done
  run $GAP --M 200 --reps 10 --rounds 2 $A ;;
spin)
  A=""; for s in 0 2 5 10 30 100 300; do A="$A --cfg modk:k_scratch:60:$s --cfg modcoop:k_scratch:60:$s"; done
  run $GAP --M 200 --reps 10 --rounds 2 $A ;;
graph)
  A=""; for k in k_scratch k_big; do A="$A --cfg modk:$k:60:30 --cfg graph:$k:60:30 --cfg modcoop:$k:60:30 --cfg graphcoop:$k:60:30"; done
  run $GAP --M 200 --reps 10 --rounds 3 $A ;;
env)    # HIP env knobs: one process per setting
  A="--cfg modk:k_scratch:60:30 --cfg modcoop:k_scratch:60:30 --cfg modk:k_big:60:30 --cfg modcoop:k_big:60:30 --cfg graph:k_scratch:60:30"
  for e in "X=1" "HIP_FORCE_DEV_KERNARG=0" "HIP_FORCE_DEV_KERNARG=1" "DEBUG_CLR_KERNARG_HDP_FLUSH_WA=0" "DEBUG_CLR_KERNARG_HDP_FLUSH_WA=1" "AMD_DIRECT_DISPATCH=0" "AMD_DIRECT_DISPATCH=1" \
           "GPU_FLUSH_ON_EXECUTION=1" "ROC_SYSTEM_SCOPE_SIGNAL=0" "ROC_SYSTEM_SCOPE_SIGNAL=1" "ROC_USE_FGS_KERNARG=0" "ROC_SKIP_KERNEL_ARG_COPY=1" "DEBUG_CLR_DOORBELL_SKIP=1" "AMD_OPT_FLUSH=0" "HIP_LAUNCH_BLOCKING=0" "DEBUG_CLR_GRAPH_PACKET_CAPTURE=0" "DEBUG_CLR_GRAPH_PACKET_CAPTURE=1" "HSA_ENABLE_SCRATCH_ALT=1" "HSA_ENABLE_INTERRUPT=0"; do
    log "ENV $e"; env $e $GAP --M 200 --reps 8 --rounds 2 $A 2>&1; done ;;
aql)    # AQL header scopes, barrier bit, doorbell, completion signals, barrier-AND packets; kernel footprints
  A=""; for acq in 2 1 0; do for rel in 2 1 0; do A="$A --cfg k_scratch:60:30:$acq:$rel:1:b"; done; done
  A="$A --cfg k_scratch:60:30:2:2:0:b --cfg k_scratch:60:30:0:0:0:b --cfg k_scratch:60:30:2:2:1:e --cfg k_scratch:60:30:2:2:1:b:a --cfg k_scratch:60:30:2:2:1:b:b --cfg k_scratch:60:30:1:1:1:b:b"
  run $AQL --M 200 --reps 10 --rounds 3 $A
  A=""; for k in k_lds k_vgpr k_scratch k_big k_pad3000; do for sc in "2:2" "1:1" "0:0"; do A="$A --cfg $k:60:30:$sc:1:b"; done; done
  run $AQL --M 200 --reps 10 --rounds 3 $A
  A=""; for w in 1 60 120 480; do for sc in "2:2" "1:1" "0:0"; do A="$A --cfg k_scratch:$w:30:$sc:1:b --cfg k_scratch:$w:0:$sc:1:b"; done; done
  run $AQL --M 200 --reps 10 --rounds 3 $A ;;
shim)   # AQL packets of HIP's own launches (module, cooperative, hipLaunchKernel, graph)
  for api in modk modcoop hipk graph graphcoop; do
    log "SHIM $api"; M718_SHIM_OUT=$O/pk_$api.bin LD_PRELOAD=$B/libm718shim.so $GAP --M 50 --reps 2 --rounds 1 --cfg $api:k_scratch:60:30 2>&1 | tail -2
    python3 -I scripts/study/m7_18_pkts.py $O/pk_$api.bin 4; done ;;
code)   # cold instruction cache: straight-line code footprint 16 KB .. 1 MB, AQL acquire scope system / agent / none, and HIP normal / cooperative
  A=""; for k in k_scratch k_code16k k_code64k k_code256k k_code1m; do for sc in "2:2" "1:1" "0:1" "0:0"; do A="$A --cfg $k:60:30:$sc:1:b"; done; done
  run $AQL --M 100 --reps 6 --rounds 2 $A
  A=""; for k in k_scratch k_code64k k_code1m; do A="$A --cfg modk:$k:60:30 --cfg modcoop:$k:60:30"; done
  run $GAP --M 100 --reps 6 --rounds 2 $A ;;
code2)  # code in the object but not executed; spin 0 and 30
  A=""; for k in k_scratch k_skip256k k_skip1m k_code64k; do for sc in "1:1" "0:0"; do A="$A --cfg $k:60:30:$sc:1:b"; done; done
  run $AQL --M 100 --reps 6 --rounds 2 $A
  A=""; for k in k_scratch k_skip1m k_code256k; do A="$A --cfg modk:$k:60:30 --cfg modcoop:$k:60:30"; done
  run $GAP --M 100 --reps 6 --rounds 2 $A ;;
gbar)   # software grid barrier (bounded wait) at 60 WGs: is every WG co-resident with a normal launch? durExtra >= 5000 us means no
  A=""; for k in k_gbar_t k_gbar_s; do A="$A --cfg modk:$k:60:30 --cfg modcoop:$k:60:30 --cfg modk:$k:60:0 --cfg modcoop:$k:60:0"; done
  run $GAP --M 100 --reps 6 --rounds 2 $A
  A=""; for k in k_gbar_t k_gbar_s; do for sc in "1:1" "0:1" "0:0"; do A="$A --cfg $k:60:30:$sc:1:b"; done; done
  run $AQL --M 100 --reps 6 --rounds 2 $A ;;
*) echo "unknown group $G"; exit 1 ;;
esac
log "end"
