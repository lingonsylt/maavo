#!/usr/bin/env bash
# M2.4: tok/s (3 runs each) and 10-chunk KL parity for UD-IQ4_XS (host-pinned experts) and UD-IQ2_XXS (VRAM experts).
# Needs an idle GPU. usage: scripts/bench/run_m2_4_parity.sh [build-dir]
set -u
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"
B="${1:-$REPO_ROOT/build_gpu}"; OUT="$REPO_ROOT/bench/results/m2.4"; mkdir -p "$OUT"
require_idle_gpu
IQ4=$(ls $HOME/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf | head -n 1)
IQ2=$HOME/ai/models/gguf/unsloth-qwen4/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf
echo "iq4=$IQ4 iq2=$IQ2 commit=$(git -C "$REPO_ROOT" rev-parse HEAD) dirty_files=$(git -C "$REPO_ROOT" status --porcelain | wc -l)" > "$OUT/parity_environment.txt"
cd "$REPO_ROOT"
for r in 1 2 3; do
  note "speed IQ4_XS run $r"; "$B/maavo-run" --model "$IQ4" --prompt "$(cat bench/prompts/chat_1.txt)" --n 128 --quiet --report "$OUT/speed_iq4_$r.json" > "$OUT/speed_iq4_$r.log" 2>&1
  note "speed IQ2_XXS run $r"; "$B/maavo-run" --model "$IQ2" --prompt "$(cat bench/prompts/chat_1.txt)" --n 128 --quiet --report "$OUT/speed_iq2_$r.json" > "$OUT/speed_iq2_$r.log" 2>&1
done
note "KL UD-IQ2_XXS (10 chunks)"
"$B/maavo-run" --model "$IQ2" --kl-base bench/results/m2.2/oracle_iq2xxs_10chunks.kld --report "$OUT/kl_iq2xxs_10chunks.json" --kld-out "$OUT/kld_iq2xxs_10chunks.tsv" > "$OUT/kl_iq2xxs_10chunks.log" 2>&1
note "KL UD-IQ4_XS (10 chunks)"
"$B/maavo-run" --model "$IQ4" --kl-base bench/results/m2.3/ref-f32/base.kld --report "$OUT/kl_iq4xs_10chunks.json" --kld-out "$OUT/kld_iq4xs_10chunks.tsv" > "$OUT/kl_iq4xs_10chunks.log" 2>&1
note done
