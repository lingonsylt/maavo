#!/usr/bin/env bash
# M8.1: DFlash2 acceptance study, CPU only, 4 threads. usage: m8_1_run.sh <tag ud-iq2_xxs|ud-iq4_xs> <model shard1> <names...>
# Reuses the M5.1 trunk caches (token ids + trunk argmax) in bench/results/m5.1/<tag>/cache.
set -u
TAG=$1; MODEL=$2; shift 2
DF=$HOME/ai/models/gguf/unsloth-qwen4/MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf
OUT=bench/results/m8.1/$TAG; mkdir -p $OUT/cache
for n in "$@"; do
  [ -f $OUT/gen_$n.json ] && continue
  build_m81/maavo-ref --model "$MODEL" --threads 4 --dflash $DF --dflash-study gen \
    --study-import bench/results/m5.1/$TAG/cache/gen_$n --study-cache $OUT/cache/gen_$n \
    --study-rank bench/results/m5.1/rank_corpus.i32 --study-v 4096,8192,16384,32768 \
    --study-tsv $OUT/gen_$n.tsv --report $OUT/gen_$n.json > $OUT/gen_$n.log 2>&1
done
echo done > $OUT/DONE_$1
