#!/usr/bin/env bash
# M7.15: run a study script with a numpy that links OpenBLAS. The system numpy on this machine links the reference
# netlib BLAS (measured 3.5 GFLOP/s for an F32 GEMM vs about 450 with OpenBLAS), so this uses the uv-managed
# CPython 3.12 with the numpy 2.5.5 and pyyaml wheels already unpacked in the uv cache (user level, nothing installed).
# 4 BLAS threads, idle priority.
PY=$HOME/.local/share/uv/python/cpython-3.12-linux-x86_64-gnu/bin/python3.12
export PYTHONPATH=$HOME/.cache/uv/archive-v0/UzyhYe1j4VazdO_w:$HOME/.cache/uv/archive-v0/xCHUhdYCDQzvhC9v
export OPENBLAS_NUM_THREADS=4
exec nice -n 19 ionice -c 3 "$PY" "$@"
