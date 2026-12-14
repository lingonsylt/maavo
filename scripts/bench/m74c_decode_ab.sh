#!/usr/bin/env bash
# M7.4c decode A/B in one lock hold: the pre-change binaries (build_m74c_ref) then the new engine; prints both against the M7.2-era headless baseline.
cd "$(dirname "$0")/../.."
export MTP_FILE=$HOME/ai/models/gguf/unsloth-qwen4/MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf
MAAVO_RUN=build_m74c_ref/maavo-run scripts/bench/m74c_decode.sh ref > bench/results/m7.4c/decode_ref_summary.txt 2>&1
MAAVO_RUN=build_m74c/maavo-run scripts/bench/m74c_decode.sh new > bench/results/m7.4c/decode_new_summary.txt 2>&1
echo done
