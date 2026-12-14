#!/usr/bin/env bash
for L in "$@"; do scripts/bench/m71_parity.sh build_m71_p $L; done
