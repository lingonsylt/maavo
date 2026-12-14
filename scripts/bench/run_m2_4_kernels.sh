#!/usr/bin/env bash
# M2.4: kernel timing, single-term (terms=1) vs two-term (terms=2) activations, same session, same binaries.
# Needs an idle GPU (Strata stopped). usage: scripts/bench/run_m2_4_kernels.sh [build-dir]
set -u
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"
B="${1:-$REPO_ROOT/build_gpu}"; OUT="$REPO_ROOT/bench/results/m2.4"; mkdir -p "$OUT"
require_idle_gpu
{ echo "commit=$(git -C "$REPO_ROOT" rev-parse HEAD) dirty_files=$(git -C "$REPO_ROOT" status --porcelain | wc -l)"
  echo "hipcc=$($HOME/.local/opt/rocm-sdk-7.13/bin/hipcc --version | head -1)"
  echo "power_cap_uW=$(cat /sys/class/drm/card*/device/hwmon/hwmon*/power1_cap 2>/dev/null | tr '\n' ' ')"
  echo "perf_level=$(cat /sys/class/drm/card*/device/power_dpm_force_performance_level 2>/dev/null | tr '\n' ' ')"; } > "$OUT/environment.txt"
for T in 1 2; do
  for ROUND in a b; do   # two rounds, alternating, to expose run-to-run variance
    D="$OUT/terms${T}_${ROUND}"; mkdir -p "$D"
    note "terms=$T round $ROUND: dense GEMV bench"; "$B/bench/kernels/gemv_bench" --terms $T --out "$D" > "$D/gemv_bench.log" 2>&1
    note "terms=$T round $ROUND: MoE bench";        "$B/bench/kernels/moe_bench" --terms $T --out "$D" > "$D/moe_bench.log" 2>&1
    python3 -I "$BENCH_DIR/m3_1_summary.py" "$D/gemv_results.json" "$D/moe_results.json" > "$D/per_token_estimate.md"
  done
done
note "done"
