#!/usr/bin/env bash
# M7.12: build several window code-object variants in parallel (at most 3 at a time).  usage: m712_build.sh "name:-DFLAG=1 -DX=2" "name2:..."   -> bench/results/m7.12/co/<name>.co, log/<name>.txt
cd "$(dirname "$0")/../.."
export OUTDIR=${OUTDIR:-bench/results/m7.12/co}; mkdir -p $OUTDIR/log
i=0
for v in "$@"; do
  n=${v%%:*}; f=${v#*:}
  scripts/bench/m3_6_build.sh $n $f > $OUTDIR/log/$n.txt 2>&1 &
  i=$((i+1)); if [ $((i%3)) = 0 ]; then wait; fi
done
wait
for v in "$@"; do n=${v%%:*}; echo "$n: $(grep -o 'ScratchSize \[bytes/lane\]: [0-9]*' $OUTDIR/log/$n.txt | awk '{printf "%s ", $3}') $(grep -c error $OUTDIR/log/$n.txt) errors"; done
