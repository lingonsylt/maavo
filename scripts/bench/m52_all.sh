#!/usr/bin/env bash
cd "$(dirname "$0")/../.."
scripts/bench/m52_study.sh v8192 --mtp-vocab 8192
scripts/bench/m52_study.sh full --mtp-vocab 0
scripts/bench/m52_spec.sh v8192
scripts/bench/m52_spec.sh full --mtp-vocab 0
