#!/usr/bin/env bash
# M7.3: run inside the GPU lock; waits (up to 120 s) until the dGPU VRAM use drops below 1 GiB and host RAM is available (a previous lock holder's process may still be
# releasing memory), then execs the command. Reports and fails if VRAM stays in use.
#   scripts/gpu_run.sh scripts/bench/m73_wait_vram.sh <cmd...>
F=/sys/class/drm/card1/device/mem_info_vram_used
for i in $(seq 1 240); do
    u=$(cat "$F") || { echo "unavailable: cannot read $F" >&2; exit 3; }
    m=$(awk '/MemAvailable/ {print $2}' /proc/meminfo)
    if ! [[ $u =~ ^[0-9]+$ && $m =~ ^[0-9]+$ ]]; then
        echo "unavailable: invalid VRAM or MemAvailable reading" >&2
        exit 3
    fi
    if [ "$u" -lt 1073741824 ] && [ "$m" -gt 21495808 ]; then
        # Preserve artifact identity in the arm log even for older drivers using this launcher.
        case "${1##*/}" in
            maavo-run|maavo-long|maavo-server)
                python3 "$(dirname "$0")/arm_hashes.py" "$1" >&2 || exit 1 ;;
        esac
        exec "$@"
    fi
    sleep 0.5
done
echo "unavailable: dGPU VRAM $(( u >> 20 )) MiB in use / MemAvailable $m kB after 120 s" >&2
exit 3
