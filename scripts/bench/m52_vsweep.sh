#!/usr/bin/env bash
cd "$(dirname "$0")/../.."
scripts/bench/m52_spec.sh v16384 --mtp-vocab 16384
scripts/bench/m52_spec.sh v32768 --mtp-vocab 32768
