#!/usr/bin/env bash
# M5.1: everything for one model: tf, ablation on tf, gen, ablation on gen. usage: m5_1_all.sh <tag> <model.gguf shard1>
set -u
scripts/bench/m5_1_run.sh "$1" "$2" tf
scripts/bench/m5_1_run.sh "$1" "$2" ablate
scripts/bench/m5_1_run.sh "$1" "$2" gen
scripts/bench/m5_1_run.sh "$1" "$2" ablate
