#!/usr/bin/env bash
# M0.1 baseline session chain. Run only with the Strata server stopped.
# Usage: scripts/bench/m0_session.sh [stage ...]   stages: hip vulkan ref refcpu (default: all)
# Launch outside the agent's process group so a session restart cannot kill it:
#   systemd-run --user --unit=maavo-m0 --collect --working-directory=$PWD scripts/bench/m0_session.sh vulkan ref refcpu
set -u
cd "$(dirname "$0")/../.."
M=$(ls ~/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-IQ4_XS/*00001-of-00002.gguf)
R=bench/results/m0.1/ud-iq4_xs
S=$R/session_status.txt
mkdir -p "$R"
STAGES=("$@"); [ ${#STAGES[@]} -eq 0 ] && STAGES=(hip vulkan ref refcpu)
echo "start ${STAGES[*]} $(date -Is)" >> "$S"
for st in "${STAGES[@]}"; do
  case $st in
    hip|vulkan)
      rm -rf "$R/llamacpp-$st"
      scripts/bench/llamacpp_baseline.sh "$M" "$st" "$R/llamacpp-$st" > "$R/llamacpp-$st.log" 2>&1 ;;
    ref)
      rm -rf "$R/ref"
      scripts/bench/ref_logits.sh "$M" "$R/ref" --config "$R/llamacpp-hip/best_config.env" > "$R/ref.log" 2>&1 ;;
    refcpu)
      # Primary parity reference (plan section 11): llama.cpp CPU backend only, all chunks of 4096.
      mkdir -p "$R/ref-cpu"
      B=ref/llama.cpp/build-vulkan/bin
      LD_LIBRARY_PATH=$B "$B/llama-perplexity" -m "$M" -f bench/corpus/parity_all.txt \
        --kl-divergence-base "$R/ref-cpu/base.kld" -c 4096 -ngl 0 -dev none -t 12 -s 1 \
        > "$R/ref-cpu/perplexity.log" 2>&1 ;;
    *) echo "unknown stage $st" >> "$S"; continue ;;
  esac
  echo "$st exit=$? $(date -Is)" >> "$S"
done
echo "done $(date -Is)" >> "$S"
