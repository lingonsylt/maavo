#!/usr/bin/env bash
# M3.1 measurement session: GPU tests, dense GEMV bench, MoE bench, llama.cpp test-backend-ops baseline.
# Requires an idle GPU (Strata stopped). usage: scripts/bench/run_m3_1.sh [build-dir]
set -u
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"
B="${1:-$REPO_ROOT/build_gpu}"; OUT="$REPO_ROOT/bench/results/m3.1"; mkdir -p "$OUT"
require_idle_gpu
resolve_backend hip
capture_env "$OUT/environment.txt" hip "$BIN_DIR"
{ echo "commit=$(git -C "$REPO_ROOT" rev-parse HEAD) dirty_files=$(git -C "$REPO_ROOT" status --porcelain | wc -l)"
  echo "hipcc=$($HOME/.local/opt/rocm-sdk-7.13/bin/hipcc --version | head -1)"; } >> "$OUT/environment.txt"
note "ctest-equivalent: GPU tests";  "$B/maavo_gpu_tests" 2>&1 | tee "$OUT/gpu_tests.log" | tail -3
note "dense GEMV bench";             "$B/bench/kernels/gemv_bench" --out "$OUT" 2>&1 | tee "$OUT/gemv_bench.log" | tail -3
note "MoE bench";                    "$B/bench/kernels/moe_bench" --out "$OUT" 2>&1 | tee "$OUT/moe_bench.log" | tail -3
note "llama.cpp test-backend-ops perf (MUL_MAT / MUL_MAT_ID, patched case list: scripts/bench/ref_test_backend_ops_m31.patch)"
env "${BACKEND_ENV[@]}" GGML_TEST_MAAVO_M31=1 "$BIN_DIR/test-backend-ops" perf -b ROCm0 -o MUL_MAT,MUL_MAT_ID 2>&1 | tee "$OUT/llamacpp_test_backend_ops.log" | tail -3
python3 -I "$BENCH_DIR/m3_1_summary.py" "$OUT/gemv_results.json" "$OUT/moe_results.json" | tee "$OUT/per_token_estimate.md"
