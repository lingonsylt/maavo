#!/usr/bin/env bash
# M9.6 batch C (one lock hold): where the 64..256-token prefill chunk time goes (--prefill-prof) with the production staging, and the same chunks with staging off
# (--prefill-stage 0: every non-resident expert is read zero-copy by the GEMM kernels, i.e. only the experts the chunk routes to are fetched). Existing tool, no code change.
#   scripts/gpu_run.sh scripts/study/m9_6_measure_c.sh <build dir with maavo-run>
set -u
B=${1:?build dir}
cd "$(dirname "$0")/../.."
R=bench/results
export M65_OUT=$R/m9.6/gpuprof
CORPUS=$R/m10.1/m10_corpus.txt
scripts/bench/m65_run.sh $B staged --prefill-bench 64,128,256 --bench-text $CORPUS --ctx 131344 --runs 3 --prefill-prof
scripts/bench/m65_run.sh $B zerocopy --prefill-bench 64,128,256 --bench-text $CORPUS --ctx 131344 --runs 3 --prefill-prof --prefill-stage 0
