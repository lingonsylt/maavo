#!/usr/bin/env bash
# M7.4c short decode check: 3 prompts (chat_1, code_1, math_1), plain + spec adaptive, 256 tokens, 3 runs, default ctx 4096, same options as m41_run.sh / headless_full.sh.
#   MAAVO_RUN=<build>/maavo-run scripts/gpu_run.sh scripts/bench/m74c_decode.sh [tag]   -> bench/results/m7.4c/decode_<tag>/
set -u
cd "$(dirname "$0")/../.."
BIN=${MAAVO_RUN:-build_m74c/maavo-run}; TAG=${1:-new}
MTP=${MTP_FILE:-$HOME/ai/models/gguf/unsloth-qwen4/MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf}
IQ4=$(ls ~/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-IQ4_XS/*00001-of-00002.gguf | head -1)
out=bench/results/m7.4c/decode_$TAG; mkdir -p $out
for name in chat_1 code_1 math_1; do
  echo "== $name"
  scripts/bench/m73_wait_vram.sh $BIN --model "$IQ4" --prompt "$(cat bench/prompts/$name.txt)" --exec window --coop --experts cache --cache-profile bench/results/m2.3/expert_profile_iq4xs.bin --spec a --n 256 --runs 3 --quiet --mtp-file "$MTP" ${EXTRA_ARGS:-} > $out/$name.txt 2> $out/$name.err || echo "FAILED $name"
done
python3 - "$out" <<'PY'
import re,sys,statistics,os
def vals(path):
    t=open(path).read()
    plain=re.search(r'plain\s*:.*decode tok/s median ([\d.]+)',t)
    spec=re.search(r'spec a\s*:.*decode tok/s median ([\d.]+).*tokens/round ([\d.]+)',t)
    slots=re.search(r'(\d+) slots per layer',t)
    return (float(plain.group(1)) if plain else None, float(spec.group(1)) if spec else None, float(spec.group(2)) if spec else None, slots.group(1) if slots else None)
base='bench/results/headless/run1/decode_ctx4096'
new=sys.argv[1]
print("prompt  | plain base / new | spec-a base / new | tokens/round base / new | slots base / new")
for n in ['chat_1','code_1','math_1']:
    b=vals(f'{base}/{n}.txt'); a=vals(f'{new}/{n}.txt')
    print(n,'|',b[0],'/',a[0],'|',b[1],'/',a[1],'|',b[2],'/',a[2],'|',b[3],'/',a[3])
PY
