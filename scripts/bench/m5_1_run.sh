#!/usr/bin/env bash
# M5.1 MTP acceptance study driver (CPU only). Idempotent: a job whose report exists is skipped.
# usage: m5_1_run.sh <tag> <model.gguf shard1> <stage: tf|gen|ablate|rerank> [rank_file] [suffix]
#   tf     teacher-forced over bench/results/m5.1/tokens/tf_*.ids (2100 tokens of every bench/corpus file)
#   gen    greedy generation of N tokens from every gen_*.ids prompt (N = $GEN_N, default 720)
#   ablate h-pairing convention ablation on the cached tf_prose_en and gen_chat_1 sequences
# Output: bench/results/m5.1/<tag>/<job><suffix>.{json,log,tsv}; trunk caches in bench/results/m5.1/<tag>/cache/
set -u
TAG=$1; M=$2; STAGE=$3; RANK=${4:-bench/results/m5.1/rank_corpus.i32}; SUF=${5:-}
THREADS=${THREADS:-6}; GEN_N=${GEN_N:-720}; BIN=${BIN:-build_m51/maavo-ref}
T=bench/results/m5.1/tokens; O=bench/results/m5.1/$TAG; C=$O/cache
mkdir -p "$O" "$C"
VS=4096,8192,16384,32768
case $STAGE in
  tf)
    for f in prose_en code_cpp code_py text_de text_zh text_sv; do
      j=tf_$f
      [ -f "$O/$j$SUF.json" ] && continue
      "$BIN" --model "$M" --threads $THREADS --tokens "$T/$j.ids" --mtp-study tf --study-skip 32 --study-v $VS \
        --study-rank "$RANK" --study-cache "$C/$j" --study-tsv "$O/$j$SUF.tsv" --report "$O/$j$SUF.json" > "$O/$j$SUF.log" 2>&1
    done ;;
  gen)
    for p in "$T"/${FILTER:-gen_*}.ids; do
      j=$(basename "$p" .ids)
      [ -f "$O/$j$SUF.json" ] && continue
      "$BIN" --model "$M" --threads $THREADS --tokens "$p" --mtp-study gen --study-n $GEN_N --study-v $VS \
        --study-rank "$RANK" --study-cache "$C/$j" --study-tsv "$O/$j$SUF.tsv" --report "$O/$j$SUF.json" > "$O/$j$SUF.log" 2>&1
    done ;;
  ablate)
    # tf sequences, then every cached gen sequence (a gen cache exists only after the gen stage: it needs --study-n)
    for j in tf_prose_en tf_code_cpp tf_text_de tf_text_zh; do
      [ -f "$O/ablate_$j.json" ] && continue
      "$BIN" --model "$M" --threads $THREADS --tokens "$T/$j.ids" --mtp-study tf --study-skip 32 --study-cache "$C/$j" \
        --study-ablate ${ABLATE_N:-300} --report "$O/ablate_$j.json" > "$O/ablate_$j.log" 2>&1
    done
    for p in "$C"/gen_*.ids; do
      [ -e "$p" ] || continue
      j=$(basename "$p" .ids)
      [ -f "$O/ablate_$j.json" ] && continue
      "$BIN" --model "$M" --threads $THREADS --tokens "$T/$j.ids" --mtp-study gen --study-cache "$C/$j" \
        --study-ablate ${ABLATE_N:-300} --report "$O/ablate_$j.json" > "$O/ablate_$j.log" 2>&1
    done ;;
  rerank)  # phase B only, from the caches, with another ranking (suffix names the output); MTP_FILE=<gguf> (M5.4): MTP block from that file instead of the model
    for p in "$C"/${FILTER:-*}.ids; do
      j=$(basename "$p" .ids)
      mode=tf; [ "${j#gen_}" != "$j" ] && mode=gen
      [ -f "$O/$j$SUF.json" ] && continue
      "$BIN" --model "$M" --threads $THREADS --tokens "$T/$j.ids" --mtp-study $mode --study-skip 32 --study-v $VS ${MTP_FILE:+--mtp-file "$MTP_FILE"} \
        --study-rank "$RANK" --study-cache "$C/$j" --report "$O/$j$SUF.json" > "$O/$j$SUF.log" 2>&1
    done ;;
esac
echo "stage $STAGE done $(date -Is)" > "$O/DONE_$STAGE$SUF"
