#!/usr/bin/env bash
# M7.3: copy the executables of a build dir (kernels are embedded) into a frozen dir, so queued GPU jobs keep using a fixed binary while the source changes.
#   scripts/bench/m73_freeze.sh build_m73 build_m73_v2
set -eu
mkdir -p $2
for x in maavo-long maavo-run maavo-server maavo_gpu_tests; do [ -f $1/$x ] && cp -p $1/$x $2/; done
ls $2
