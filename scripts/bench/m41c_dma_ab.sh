#!/usr/bin/env bash
# M4.1c DMA A/B: runs `maavo_gpu_tests cache_spec_exact` N times with the DMA refill path, with table writes quiesced (no pass in flight) or not.
#   scripts/bench/m41c_dma_ab.sh <quiesce|free> <runs> <outdir>
# Stops at once (and says so) if the GPU shows a hang: gpu_busy_percent stuck at 100 or "MES failed" in the kernel log.
set -u
cd "$(dirname "$0")/../.."
mode=${1:?quiesce|free}; n=${2:?runs}; out=${3:?outdir}
mkdir -p "$out"
case "$mode" in
  quiesce) export MAAVO_CACHE_DMA=1 MAAVO_CACHE_DMA_QUIESCE=1 ;;
  free)    export MAAVO_CACHE_DMA=1 ;;
  *) echo "mode?"; exit 2 ;;
esac
t0=$(date +%s)
health() {
  local b
  b=$(cat /sys/class/drm/card1/device/gpu_busy_percent)
  if journalctl -k --since "@$t0" --no-pager 2>/dev/null | grep -qE "MES failed|\[gfxhub\] page fault|ring .* timeout"; then echo "HANG-SIGNS in the kernel log"; return 1; fi
  if [ "$b" -ge 100 ]; then sleep 3; b=$(cat /sys/class/drm/card1/device/gpu_busy_percent); [ "$b" -ge 100 ] && { echo "gpu_busy_percent stuck at $b"; return 1; }; fi
  return 0
}
pass=0; fail=0
for i in $(seq 1 "$n"); do
  health || { echo "STOPPED before run $i: $(health)"; break; }
  timeout 900 build_gpu/maavo_gpu_tests cache_spec_exact > "$out/run_$i.txt" 2>&1
  rc=$?
  if [ $rc -eq 0 ] && grep -q "0 failed" "$out/run_$i.txt"; then pass=$((pass+1)); echo "run $i: pass"; else fail=$((fail+1)); echo "run $i: FAIL rc=$rc"; fi
  sleep 2
done
echo "mode $mode: $pass passed, $fail failed of $n"
health && echo "gpu healthy after" || echo "gpu NOT healthy after"
