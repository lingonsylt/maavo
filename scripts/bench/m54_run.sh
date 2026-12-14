#!/usr/bin/env bash
# M5.4: UD-IQ4_XS with the updated MTP block from a standalone GGUF. One call through the GPU lock:
#   scripts/gpu_run.sh scripts/bench/m54_run.sh [mtp gguf] [bindir (default build_m54)]
# Output: bench/results/m4.1/m54_iq4xs/ (T = 0, m41_run.sh format), bench/results/m5.4/t07_<prompt>.txt (T = 0.7 / top_p 0.95, as M5.3)
set -u
cd "$(dirname "$0")/../.."
MTPF=${1:-$HOME/ai/models/gguf/unsloth-qwen4/MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf}
bin=${2:-build_m54}
export MTP_FILE=$MTPF MAAVO_RUN=$bin/maavo-run
MODEL=$(ls ~/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-IQ4_XS/*00001-of-00002.gguf | head -1)
PROFILE=bench/results/m2.3/expert_profile_iq4xs.bin
scripts/bench/m41_run.sh iq4xs m54_iq4xs
out=bench/results/m5.4
mkdir -p "$out"
echo "mtp file $MTPF" | tee "$out/info.txt"
common=(--model "$MODEL" --exec window --coop --experts cache --cache-profile "$PROFILE" --n 256 --runs 3 --quiet --mtp-file "$MTPF")
for f in bench/prompts/{chat,code,math}_{1,2,3}.txt bench/mtp_study/prompts/ml_{de,zh,sv}.txt; do
    name=$(basename "$f" .txt)
    echo "== T=0.7 $name"
    "$bin/maavo-run" --prompt "$(cat "$f")" "${common[@]}" --spec 2,3,a --temp 0.7 --top-p 0.95 --seed 1 > "$out/t07_$name.txt" 2> "$out/t07_$name.err" || echo "FAILED t07 $name"
done
free -m | tee -a "$out/info.txt"
echo done
