#!/usr/bin/env bash
# M7.3: run inside the GPU lock; waits (up to 120 s) until the dGPU VRAM use drops below 1 GiB and host RAM is available (a previous lock holder's process may still be
# releasing memory), then execs the command. Reports and fails if VRAM stays in use.
#   scripts/gpu_run.sh scripts/bench/m73_wait_vram.sh <cmd...>
F=/sys/class/drm/card1/device/mem_info_vram_used
for i in $(seq 1 240); do
    u=$(cat $F 2>/dev/null || echo 0)
    m=$(awk '/MemAvailable/ {print $2}' /proc/meminfo)
    [ "$u" -lt 1073741824 ] && [ "$m" -gt 21495808 ] && exec "$@"   # also MemAvailable > 20.5 GiB: the engine pins about 16.3 GiB of experts and keeps 4 GiB free
    sleep 0.5
done
echo "unavailable: dGPU VRAM $(( $(cat $F) >> 20 )) MiB in use / MemAvailable $(awk '/MemAvailable/ {print $2}' /proc/meminfo) kB after 120 s" >&2
exit 3
