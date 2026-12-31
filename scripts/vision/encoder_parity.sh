#!/usr/bin/env bash
# Vision parity between maavo-vision and llama.cpp's CPU encoder on the synthetic images.
#   scripts/vision/encoder_parity.sh MMPROJ.gguf [BUILD_DIR] [IMAGE_NAME...]     default build dir: build/cpu; default images: all of `maavo-vision gen`
# Needs scripts/vision/build_llama_encoder.sh first. Results: bench/results/vision/parity.txt (or $LOG). Pairings per image:
#   A  reference (F32)                       against llama.cpp as it runs by default (BF16 weights, flash attention)
#   B  reference with llama.cpp's roundings  against the same
#   C  reference (F32)                       against llama.cpp with the weights widened to F32, flash attention off
#   D  reference with the two roundings left there (F16 pixels, F16 GELU table)  against the same: the check of the implementation
#   E  reference with the erf GELU in the merger against the reference with tanh
#   F  llama.cpp without against llama.cpp with flash attention: its own spread
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
model=${1:?usage: encoder_parity.sh MMPROJ.gguf [BUILD_DIR] [IMAGE_NAME...]}
build=${2:-$root/build/cpu}
shift $(( $# > 2 ? 2 : $# ))
dump=$root/build/llama_encoder/out/mtmd_dump
wide=$root/build/llama_encoder/mmproj-F32.gguf
vis=$build/maavo-vision
out=$root/bench/results/vision
threads=${THREADS:-4}
for f in "$model" "$dump" "$vis"; do [ -e "$f" ] || { echo "SKIPPED: $f missing" >&2; exit 1; }; done
[ -e "$wide" ] || python3 "$root/scripts/vision/widen_to_f32.py" "$model" "$wide"
mkdir -p "$out/images" "$out/dump"
"$vis" gen "$out/images" >/dev/null
names=("$@")
if [ ${#names[@]} -eq 0 ]; then for f in "$out"/images/*.ppm; do names+=("$(basename "$f" .ppm)"); done; fi
log=${LOG:-$out/parity.txt}
{ echo "# $(date -Is) model $(basename "$model") threads $threads"; uptime; grep MemAvailable /proc/meminfo; } | tee "$log"
for n in "${names[@]}"; do
    img=$out/images/$n.ppm
    d=$out/dump/$n
    enc() { local m=$1; shift; "$vis" encode -m "$m" -i "$img" -t "$threads" "$@"; }
    say() { sed "s/^/$1 /" | tee -a "$log"; }
    echo "== $n" | tee -a "$log"
    "$dump" "$model" "$img" "$d.auto" --threads "$threads" --flash auto 2>"$d.auto.log" | say "-"
    "$dump" "$model" "$img" "$d.off" --threads "$threads" --flash off 2>"$d.off.log" | say "-"
    "$dump" "$wide" "$img" "$d.w32" --threads "$threads" --flash off 2>"$d.w32.log" | say "-"
    enc "$model" --ref-pre "$d.auto.pixels.bin" --ref "$d.auto.tokens.bin" -o "$d.f32.bin" | say A
    enc "$model" --numerics ggml --ref "$d.auto.tokens.bin" | grep ^tokens | say B
    "$vis" compare "$d.f32.bin" "$d.w32.tokens.bin" | say C
    enc "$wide" --numerics ggml --no-kv-f16 --ref "$d.w32.tokens.bin" | grep ^tokens | say D
    enc "$model" --merger-gelu erf --ref "$d.f32.bin" | grep ^tokens | say E
    "$vis" compare "$d.off.tokens.bin" "$d.auto.tokens.bin" | say F
done
uptime | tee -a "$log"
echo "written: $log"
