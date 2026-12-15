#!/usr/bin/env bash
# full-target benchmark on UD-IQ4_XS with the display off the dGPU (headless). One batch through the GPU lock:
#   systemd-run --user --unit=maavo-headless --collect --working-directory=$PWD scripts/gpu_run.sh scripts/bench/headless_full.sh <build dir> <tag>
# Output: bench/results/headless/<tag>/ (decode dirs in m41_run.sh format, prefill and depth logs, state.txt)
set -u
cd "$(dirname "$0")/../.."
B=${1:-build_m72}; TAG=${2:-run1}
OUT=bench/results/headless/$TAG
mkdir -p "$OUT"
# M7.11: MemAvailable and swap use at the start, with a warning when too little memory is available for an engine open (never refuses; scripts/memcheck.sh)
source scripts/memcheck.sh; maavo_memcheck "headless_full.sh start" 2>&1 | tee "$OUT/memcheck.txt"
MTP=$HOME/ai/models/gguf/unsloth-qwen4/MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf
IQ4=$(ls $HOME/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf)
PROFILE=bench/results/m2.3/expert_profile_iq4xs.bin
state() {
  { echo "== $1 $(date +%T)"
    for c in /sys/class/drm/card1-*; do echo "$(basename $c) $(cat $c/status)"; done
    echo "dGPU vram used $(cat /sys/class/drm/card1/device/mem_info_vram_used) bytes, busy $(cat /sys/class/drm/card1/device/gpu_busy_percent)%"
    uptime; free -m | sed -n 2p; } >> "$OUT/state.txt"
}
state start
# 1) plain + speculative decode, 12 prompts x 3 runs: default ctx 4096, then the single 128K-capable config
MAAVO_RUN=$B/maavo-run MTP_FILE=$MTP scripts/bench/m41_run.sh iq4xs "headless_$TAG" ; echo "decode ctx4096 exit $?"
mv bench/results/m4.1/headless_$TAG "$OUT/decode_ctx4096"
state after-decode-4096
MAAVO_RUN=$B/maavo-run MTP_FILE=$MTP scripts/bench/m41_run.sh iq4xs "headless_${TAG}_c128k" --ctx 131344 ; echo "decode ctx131344 exit $?"
mv bench/results/m4.1/headless_${TAG}_c128k "$OUT/decode_ctx131344"
state after-decode-128k
# 2) batched prefill 4K/16K/32K, 3 runs each
$B/maavo-run --model "$IQ4" --exec window --experts cache --cache-profile $PROFILE --prefill batched --prefill-prof \
  --prefill-bench 4096,16384,32768 --runs 3 > "$OUT/prefill.log" 2>&1; echo "prefill exit $?"
state after-prefill
# 3) decode at depth 32K (and 4K), single 128K config: auto (int8 above 64K) and forced F16
for kv in auto f16; do
  extra=(); [ $kv = f16 ] && extra=(--kv-int8 0)
  $B/maavo-long --model "$IQ4" --mode depth --lens 4096,32768 --ctx 131344 --n 256 --runs 3 --cache-profile $PROFILE \
    --mtp-file "$MTP" --vram-file /sys/class/drm/card1/device/mem_info_vram_used "${extra[@]}" > "$OUT/depth_$kv.log" 2>&1
  echo "depth $kv exit $?"
done
state end
echo done
