#!/usr/bin/env bash
# M7.14: counters (groups 1..6 of m714_pmc_batch.sh) and one thread trace of the real window kernel (maavo-run --bench-window N replay of chat_1,
# short context: the decode_window_nsN kernels), N = 1 and 3. Hold the GPU lock for the whole call:
#   scripts/gpu_run.sh scripts/bench/m714_real_batch.sh <build dir> <outdir>      (env NS="1 3", GROUPS_="1 2 3 4 5 6", ATT=1 for the traces, ATT_IT="[12]")
set -u
cd "$(dirname "$0")/../.."
B=$1; O=$2
G[1]="SQ_WAVE_CYCLES SQ_BUSY_CYCLES SQ_WAIT_ANY SQ_WAIT_INST_ANY SQ_INSTS_VALU SQ_INSTS_SALU SQ_INSTS_LDS SQ_INSTS_SMEM"
G[2]="SQ_INSTS_FLAT SQ_INSTS_TEX_LOAD SQ_INSTS_TEX_STORE SQ_INST_CYCLES_VMEM SQ_WAIT_INST_LDS SQ_INST_LEVEL_LDS SQC_LDS_BANK_CONFLICT SQC_LDS_IDX_ACTIVE"
G[3]="GL2C_HIT_sum GL2C_MISS_sum GL2C_MC_RDREQ_sum GL2C_MC_WRREQ_sum"
G[4]="FETCH_SIZE"
G[5]="WRITE_SIZE"
G[6]="GRBM_GUI_ACTIVE TA_BUSY_avr SQ_WAVES"
for N in ${NS:-1 3}; do
  RX="decode_window_ns$N"
  for g in ${GROUPS_:-1 2 3 4 5 6}; do
    TMO=240 scripts/bench/m714_pmc.sh "$B" "$O/pmc" "w${g}_N$N" $N "" "${G[$g]}" "$RX"
    echo "N=$N group $g exit $? rows $(wc -l < "$O/pmc/w${g}_N$N/w${g}_N${N}_counter_collection.csv" 2>/dev/null)"
  done
  if [ "${ATT:-1}" = 1 ]; then
    TMO=300 scripts/bench/m714_att.sh "$B" "$O/att" "win$N" $N "" "$RX" "${ATT_IT:-[12]}"
    rc=$?
    echo "att N=$N exit $rc $(ls $O/att/win$N/stats_*.csv 2>/dev/null | head -1)"
    [ "${ATT_KEEP:-0}" = 1 ] || find "$O/att/win$N" \( -name '*.att' -o -name 'se*_sm*_sl*_wv*.json' -o -name 'other_simd*.json' \) -delete 2>/dev/null
  fi
done
