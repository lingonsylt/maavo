#!/usr/bin/env bash
# M6.7: profile of the prefill GEMM kernels on the micro benchmarks (maavo_gpu_tests prefill_perf_dense / prefill_perf_moe, MAAVO_PF_PERF=1).
# Hold the GPU lock for the whole call:
#   scripts/gpu_run.sh scripts/bench/m67_prof.sh <build dir> <tag> <steps...>
#   steps: perf (timings only), pmc (counter groups 1, 2 on the GEMM kernels), att (thread trace of one dispatch per kernel in ATT_KERNELS)
# Env: MAAVO_CODE_prefill_gemm=<co> runs another code object of prefill_gemm; PMC_RX / ATT_KERNELS override the kernel selection.
# Writes bench/results/m6.7/prof/<tag>_*.
set -u
cd "$(dirname "$0")/../.."
B=$1; TAG=$2; shift 2
R=$HOME/.local/opt/rocm-sdk-7.13
O=bench/results/m6.7/prof
mkdir -p $O
export LD_LIBRARY_PATH=$PWD/bench/results/m7.14/libshim${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export MAAVO_PF_PERF=1
G1="SQ_WAVE_CYCLES SQ_BUSY_CYCLES SQ_WAIT_ANY SQ_WAIT_INST_ANY SQ_INSTS_VALU SQ_INSTS_SALU SQ_INSTS_LDS SQ_INSTS_SMEM"
G2="SQ_INSTS_FLAT SQ_INSTS_TEX_LOAD SQ_INSTS_TEX_STORE SQ_INST_CYCLES_VMEM SQ_WAIT_INST_LDS SQ_INST_LEVEL_LDS SQC_LDS_BANK_CONFLICT SQC_LDS_IDX_ACTIVE"
RX=${PMC_RX:-'^pf_(gemm|moe)_'}
log() { echo "# $TAG $* $(date +%T) load $(cut -d' ' -f1-3 /proc/loadavg) MemAvailable $(awk '/MemAvailable/{print $2}' /proc/meminfo) kB code ${MAAVO_CODE_prefill_gemm:-embedded}" >> $O/runs.log; }
for s in "$@"; do
  case $s in
    perf)
      log "perf start"
      { echo "start $(cat /proc/loadavg)"; for t in ${PERF_TESTS:-prefill_perf_dense prefill_perf_moe}; do $B/maavo_gpu_tests $t; done; echo "end $(cat /proc/loadavg)"; } > $O/${TAG}_perf.log 2>&1
      log "perf exit $?";;
    pmc)
      for g in 1 2; do
        eval "P=\$G$g"
        log "pmc g$g start"
        for t in prefill_perf_dense prefill_perf_moe; do
          timeout -k 5 300 $R/bin/rocprofv3 --pmc $P --kernel-include-regex "$RX" -d $O/${TAG}_pmc_g${g}_$t -o pmc --output-format csv -- $B/maavo_gpu_tests $t > $O/${TAG}_pmc_g${g}_$t.stdout 2>&1
        done
        log "pmc g$g exit $?"
      done;;
    att)
      for k in ${ATT_KERNELS:-pf_gemm_q5_k pf_moe_gu_iq4_xsd pf_gemm_q8_0}; do
        t=prefill_perf_dense; [[ $k == pf_moe_* ]] && t=prefill_perf_moe
        log "att $k start"
        timeout -k 5 300 $R/bin/rocprofv3 --att --att-library-path $PWD/bench/results/m7.14/libshim --att-target-cu ${ATT_CU:-1} --att-simd-select ${ATT_SIMD:-0} \
          --att-buffer-size ${ATT_BUF:-536870912} --kernel-include-regex "^$k\$" --kernel-iteration-range "[${ATT_IT:-3}]" -d $O/${TAG}_att_$k -o att --output-format csv -- \
          $B/maavo_gpu_tests $t > $O/${TAG}_att_$k.stdout 2>&1
        log "att $k exit $?"
      done;;
  esac
done
