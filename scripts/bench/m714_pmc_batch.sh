#!/usr/bin/env bash
# M7.14: all counter groups x N=1,3 over every phase_bench mode (cold, REPS repetitions). Hold the GPU lock for the whole call:
#   scripts/gpu_run.sh scripts/bench/m714_pmc_batch.sh <build dir> <outdir> [code object for phase_bench]
set -u
cd "$(dirname "$0")/../.."
B=$1; O=$2; CO=${3:-}
[ -n "$CO" ] && export MAAVO_CODE_phase_bench=$CO
REPS=${REPS:-100}
G[1]="SQ_WAVE_CYCLES SQ_BUSY_CYCLES SQ_WAIT_ANY SQ_WAIT_INST_ANY SQ_INSTS_VALU SQ_INSTS_SALU SQ_INSTS_LDS SQ_INSTS_SMEM"
G[2]="SQ_INSTS_FLAT SQ_INSTS_TEX_LOAD SQ_INSTS_TEX_STORE SQ_INST_CYCLES_VMEM SQ_WAIT_INST_LDS SQ_INST_LEVEL_LDS SQC_LDS_BANK_CONFLICT SQC_LDS_IDX_ACTIVE"
G[3]="GL2C_HIT_sum GL2C_MISS_sum GL2C_MC_RDREQ_sum GL2C_MC_WRREQ_sum"   # (larger GL2C/EA sets fail: error 38, exceeds the hardware)
G[4]="FETCH_SIZE"
G[5]="WRITE_SIZE"
G[6]="GRBM_GUI_ACTIVE TA_BUSY_avr SQ_WAVES"
for N in ${NS:-1 3}; do
  U=8; [ $N = 2 ] && U=13; [ $N = 3 ] && U=17; [ $N = 4 ] && U=20
  s=""; for m in ${MODES:-0 1 2 3 4 5 6 7 8 9 10 12 13}; do s+="$m,$REPS,0,$U,0;"; done
  for g in ${GROUPS_:-1 2 3 4 5 6}; do
    TMO=240 scripts/bench/m714_pmc.sh "$B" "$O" "g${g}_N$N" $N "${s%;}" "${G[$g]}"
    echo "N=$N group $g exit $? rows $(wc -l < "$O/g${g}_N$N/g${g}_N${N}_counter_collection.csv" 2>/dev/null)"
  done
done
