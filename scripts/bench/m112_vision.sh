#!/usr/bin/env bash
# M11.2: accuracy, memory and time of the GPU vision encoder on the nine images of `maavo-vision gen`. Call through scripts/gpu_run.sh.
#   scripts/gpu_run.sh scripts/bench/m112_vision.sh accuracy|time|cold|memory MMPROJ.gguf [BUILD_DIR]
# accuracy: against the F32 CPU reference, with the tanh merger (the numbers to compare with pairing A of docs/reports/task_m11.1_report.md) and with the erf
#           merger (the product). The reference arrays <image>.f32.bin (tanh) and <image>.erf.bin are read from $REF (default bench/results/m11.2/ref);
#           make them first with `m112_vision.sh ref MMPROJ.gguf` (CPU only, a few minutes).
# time:     7 runs per image after an untimed one for 256, 576 and 2072 tokens, then one profiled run each. Refuses above a load average of 3.
# cold:     first image of a process (512 x 512) with the model file dropped from the page cache (dd nocache; no root needed) and with it in the cache, 5 times each.
# memory:   used VRAM from sysfs for 256 and 2116 tokens, one process each.
set -euo pipefail
cd "$(dirname "$0")/../.."
mode=${1:?accuracy, time, cold, memory or ref}; model=${2:?MMPROJ.gguf}; build=${3:-build/gpu}
out=bench/results/m11.2; ref=${REF:-$out/ref}; img=$out/images
vis=$build/maavo-vision; gpu=$build/maavo-vision-gpu
names=(tiny_40x30 strip_1000x50 noise_333x517 text_250x900 text_800x300 gradient_512x512 gradient_640x427 grid48_768x768 large_2400x1600)
mkdir -p "$img" "$ref"
[ -e "$img/tiny_40x30.ppm" ] || "$vis" gen "$img" >/dev/null
# the used-VRAM file of the card with the most VRAM (the dGPU)
vram=$(for f in /sys/class/drm/card*/device/mem_info_vram_total; do echo "$(cat "$f") ${f%total}used"; done | sort -n | tail -1 | cut -d' ' -f2)
state() { uptime; grep MemAvailable /proc/meminfo; }
case $mode in
ref)
    for n in "${names[@]}"; do for g in tanh erf; do
        o=$ref/$n.$([ $g = tanh ] && echo f32 || echo erf).bin
        [ -e "$o" ] || nice -n 19 "$vis" encode -m "$model" -i "$img/$n.ppm" --merger-gelu $g -t 4 -o "$o"
    done; done ;;
accuracy)
    for g in tanh erf; do
        args=(); for n in "${names[@]}"; do args+=(-i "$img/$n.ppm" --ref "$ref/$n.$([ $g = tanh ] && echo f32 || echo erf).bin"); done
        echo "# merger $g"; "$gpu" encode-gpu -m "$model" --merger-gelu $g --min-tokens 8 "${args[@]}"
    done | tee "$out/accuracy.txt" ;;
time)
    for f in gradient_512x512 grid48_768x768 large_2400x1600; do
        awk '{ if ($1 > 3) { print "SKIPPED: load average " $1 " above 3"; exit 1 } }' /proc/loadavg
        state; "$gpu" encode-gpu -m "$model" -i "$img/$f.ppm" --runs 7; "$gpu" encode-gpu -m "$model" -i "$img/$f.ppm" --runs 2 --profile | grep phase; state
    done | tee "$out/time.txt" ;;
cold)
    { state
    for r in 1 2 3 4 5; do for c in cold warm; do
        [ $c = warm ] || dd if="$model" iflag=nocache count=0 status=none
        echo "$c, cached before: $(fincore -b -n -o RES "$model") B: $("$gpu" encode-gpu -m "$model" -i "$img/gradient_512x512.ppm" | grep ^first)"
    done; done; state; } | tee "$out/cold.txt" ;;
memory)
    # 2116 tokens: 46 x 46, any content; 256 tokens: the 512 x 512 gradient
    python3 -c "import sys; w=h=1472; sys.stdout.buffer.write(b'P6\n%d %d\n255\n' % (w,h) + bytes((x*y+x)&255 for y in range(h) for x in range(w*3)))" > "$img/max_1472x1472.ppm"
    for f in gradient_512x512 max_1472x1472; do "$gpu" encode-gpu -m "$model" -i "$img/$f.ppm" --runs 5 --vram-file "$vram"; done | tee "$out/memory.txt" ;;
*) echo "unknown mode $mode" >&2; exit 2 ;;
esac
