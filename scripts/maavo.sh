#!/usr/bin/env bash
# Start, stop and inspect the production maavo-server with the settings measured for this PC (Linux target only).
#   maavo start              pick the mode from the monitors plugged into the RX 7800 XT
#   maavo start monitors     desktop in use: 52 workgroups. The expert cache keeps 3072 MiB of VRAM free at all times, whatever other programs do
#   maavo start headless     no monitors: 60 workgroups, 512 MiB reserve or more. Refused while a monitor is connected, unless --force
#   maavo start --model NAME another tested model file (config/setups.tsv; 'maavo models' lists them); with or without a mode
#   maavo restart [mode]     stop, then start again with the same mode and model (or the given ones)
#   maavo stop | status | logs | models | state      (state: one line of JSON for maavo-dashboard; models --all: also those whose engine is not optimised yet)
# --dry-run prints the choice and changes nothing. Install: ln -s "$PWD/scripts/maavo.sh" ~/.local/bin/maavo
# Without --vram-room (headless mode, or a driver without the counter) the engine sizes its cache once, from hipMemGetInfo, which does not see VRAM held by other
# programs (measured 2026-12-21). So the VRAM others hold is read from sysfs here, with our server stopped, and added to the reserve.
set -euo pipefail
root=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)
unit=maavo-server
health=http://127.0.0.1:8081/health
drm=${MAAVO_DRM_ROOT:-/sys/class/drm}   # override for tests
setups=${MAAVO_SETUPS:-$root/config/setups.tsv}

die() { echo "maavo: $*" >&2; exit 1; }

find_gpu() {   # the DRM card with the most VRAM (the iGPU also reports some)
    local c v best=0
    card=
    for c in "$drm"/card*; do
        [[ $(basename "$c") =~ ^card[0-9]+$ && -r $c/device/mem_info_vram_total ]] || continue
        v=$(<"$c/device/mem_info_vram_total")
        if (( v > best )); then best=$v card=$c; fi
    done
    [[ $card ]] || die "unavailable: no amdgpu VRAM information in $drm"
}
monitors() {   # connected outputs of that card
    local s
    for s in "$card"-*/status; do
        [[ -r $s && $(<"$s") == connected ]] && basename "$(dirname "$s")" | sed 's/^card[0-9]*-//'
    done
    return 0
}
vram_used() { echo $(( $(<"$card/device/mem_info_vram_used") >> 20 )); }
vram_total() { echo $(( $(<"$card/device/mem_info_vram_total") >> 20 )); }
running() { case $(systemctl --user show "$unit" -p ActiveState --value) in active|activating|deactivating|reloading) return 0 ;; esac; return 1; }
healthy() { curl -sf -m 2 "$health" >/dev/null; }
running_mode() {
    local cmd; cmd=$(systemctl --user show "$unit" -p ExecStart --value)
    if [[ $cmd =~ --profile[[:space:]]+(monitors|headless)[[:space:]] ]]; then echo "${BASH_REMATCH[1]}"; else echo custom; fi
}
models() {   # the setups whose file is on the disk: name, label, model id, file, vision file ("-": none, "missing:<pattern>": not on the disk), engine, "hidden" or "-"
    local name label id file vision engine hidden f v
    while IFS=$'\t' read -r name label id file vision engine hidden; do
        [[ $name && $name != \#* ]] || continue
        v=${vision:--}
        if [[ $v != - ]]; then
            v=missing:$vision
            for f in ${vision/#\~/$HOME}; do [[ -r $f ]] && { v=$f; break; }; done
        fi
        for f in ${file/#\~/$HOME}; do [[ -r $f ]] && { printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$name" "$label" "$id" "$f" "$v" "${engine:-qwen4}" "${hidden:--}"; break; }; done
    done < "$setups"
}
offered() { models | awk -F'\t' -v also="${1:-}" '$7 != "hidden" || $1 == also'; }   # without the engines that are not finished; `also`: the running model is always named
running_model() {   # name of the setup whose model id the running unit has
    local cmd; cmd=$(systemctl --user show "$unit" -p ExecStart --value)
    [[ $cmd =~ --model-id[[:space:]]+([^[:space:]]+) ]] || { echo custom; return; }
    models | awk -F'\t' -v id="${BASH_REMATCH[1]}" '$3 == id && !f { f = $1 } END { print f ? f : "custom" }'
}
settle_vram() {   # wait until the stopped server's VRAM is returned
    local a b i
    a=$(vram_used)
    for i in {1..20}; do sleep 0.5; b=$(vram_used); (( a - b < 16 )) && (( i > 2 )) && return; a=$b; done
}

start() {
    local mode=auto force=0 dry=0 again=0 a mons model= setup
    while (( $# )); do
        a=$1; shift
        case $a in
            --model) [[ $# -gt 0 ]] || die "--model needs a name (see: maavo models)"; model=$1; shift ;;
            auto|monitors|headless) mode=$a ;;
            --force) force=1 ;;
            --again) again=1 ;;   # restart: even when it already runs in this mode
            --dry-run) dry=1 ;;
            *) die "unknown option '$a' (use: maavo start [monitors|headless] [--model NAME] [--force] [--dry-run])" ;;
        esac
    done
    setup=$(models | awk -F'\t' -v n="$model" '!f && (n == "" ? $7 != "hidden" : $1 == n) { f = 1; print }')
    [[ $setup ]] || die "unavailable: model '${model:-default}' is not in config/setups.tsv or its file is missing (see: maavo models)"
    local label id file vision engine hidden images
    IFS=$'\t' read -r model label id file vision engine hidden <<< "$setup"
    local program=$root/build_release/maavo-server-$engine   # Qwen4: maavo-server, checked by the start itself
    [[ ! -x $root/maavo-server ]] || program=$root/maavo-server-$engine
    [[ $engine == qwen4 || -x $program ]] || die "unavailable: the program of the $engine engine is not built: $program"
    case $vision in
        -) vision= images="unavailable: no vision file for this model in config/setups.tsv" ;;
        missing:*) images="unavailable: no such file: ${vision#missing:}"; vision= ;;
        *) images=yes ;;
    esac
    find_gpu
    mons=$(monitors | paste -sd' ')
    [[ $mode != auto ]] || { [[ $mons ]] && mode=monitors || mode=headless; }
    if [[ $mode == headless && $mons && $force == 0 ]]; then
        die "$mons is connected to the graphics card. Headless mode leaves almost no VRAM for a desktop. Unplug it, use 'maavo start monitors', or add --force."
    fi
    echo "Monitors on the graphics card: ${mons:-none}. Mode: $mode. Model: $label. Images: $images."
    [[ $hidden != hidden ]] || echo "Note: the $engine engine is not optimised yet (docs/STATUS.md)."

    # NAME=value maavo start: one run with another value than the server's own. Checked before a running service is stopped
    local key
    local -a overrides=() environment=() options=()
    for key in MAAVO_IMAGE_REUSE MAAVO_SPEC_GATE:--spec-gate MAAVO_SPEC_COPY:--spec-copy MAAVO_MISS_LANES:--miss-lanes MAAVO_HEAD:--head; do
        local name=${key%%:*}
        [[ -v $name ]] || continue
        overrides+=("$name=${!name}")
        if [[ $name == "$key" ]]; then
            [[ ${!name} == [01] ]] || die "$name must be 0 or 1"
            environment+=("--setenv=$name=${!name}")   # the service does not inherit the environment of this shell
        else
            options+=("${key#*:}" "${!name}")
        fi
        if [[ $dry == 1 ]]; then echo "$name=${!name}"; fi
    done
    [[ $engine == qwen4 || ${#overrides[@]} == 0 ]] || die "${overrides[*]} only works with the qwen4 engine"
    local wgs floor room park
    if [[ $mode == monitors ]]; then wgs=52 floor=5120 room=3072 park=2048; else wgs=60 floor=512 room=320 park=4096; fi

    if running; then
        if [[ $again == 0 && $(running_mode) == "$mode" && $(running_model) == "$model" ]] && healthy; then
            [[ ${#overrides[@]} == 0 ]] || die "already running, so ${overrides[*]} was not applied. Use 'maavo restart' with the same variables."
            echo "Already running in $mode mode: ${health%/health}/v1"; return
        fi
        if [[ $dry == 1 ]]; then echo "Dry run: would restart the server that is running in $(running_mode) mode."; return; fi
        echo "Stopping the server running in $(running_mode) mode..."
        systemctl --user stop "$unit"
        settle_vram
    fi
    local others reserve
    others=$(vram_used)
    local -a serve tuning
    if [[ $engine == qwen4 ]]; then
        reserve=$(( others + room > floor ? others + room : floor ))
        tuning=(--cache-reserve "$reserve" --wgs "$wgs" --park-mib "$park" ${vision:+--mmproj "$vision"})
        if [[ $mode == monitors ]]; then
            tuning+=(--vram-room "$room")
            echo "Other programs hold $others MiB of VRAM. Workgroups $wgs. The expert cache leaves $room MiB free and gives memory back when other programs need it."
        else
            echo "Other programs hold $others MiB of VRAM. Workgroups $wgs, reserve $reserve MiB."
        fi
    else
        reserve=$(( others + room ))
        tuning=(--vram-reserve "$reserve")
        echo "Other programs hold $others MiB of VRAM. Reserve $reserve MiB."
    fi
    [[ $dry == 0 ]] || { echo "Dry run: nothing started."; return; }

    systemctl --user reset-failed "$unit" 2>/dev/null || true
    serve=("$root/scripts/serve.sh" build_release --model "$file")
    [[ ! -x $root/maavo-server ]] || serve=("$root/serve.sh" "$file")   # an installed release (install.sh): the programs are in $root
    [[ $engine == qwen4 ]] || serve=("$root/scripts/engines/$engine.sh" "$program" --model "$file")
    # MemorySwapMax=0: the GPU reads the experts from host memory that the driver does not lock. When the kernel swaps out one of those pages, the driver
    # stops all queues of the process until it is back: replies stalled for seconds while other programs needed memory (measured 2026-12-27).
    systemd-run --user --quiet --unit="$unit" --collect --property=MemorySwapMax=0 --working-directory="$root" "${environment[@]}" \
        "${serve[@]}" --model-id "$id" --profile "$mode" "${tuning[@]}" "${options[@]}"
    local i
    for i in {1..120}; do
        if healthy; then
            echo "Ready: ${health%/health}/v1  ($(( $(vram_total) - $(vram_used) )) MiB of VRAM free)"
            return
        fi
        running || { journalctl --user -u "$unit" -n 15 --no-pager -o cat >&2; die "the server stopped while starting (log above)"; }
        sleep 0.5
    done
    die "not ready after 60 s, still starting or waiting for another GPU job. See: maavo logs"
}

status() {
    find_gpu
    local mons mode
    mons=$(monitors | paste -sd' ')
    echo "Monitors on the graphics card: ${mons:-none}"
    echo "VRAM free: $(( $(vram_total) - $(vram_used) )) of $(vram_total) MiB"
    if ! running; then echo "Server: stopped"; return; fi
    mode=$(running_mode)
    if healthy; then echo "Server: running in $mode mode with the model $(running_model), ${health%/health}/v1"; else echo "Server: $mode mode, not answering (starting?)"; fi
    if [[ $mode == headless && $mons ]]; then echo "WARNING: a monitor is connected but the server runs in headless mode. Run: maavo start"; fi
    if [[ $mode == monitors && ! $mons ]]; then echo "No monitors connected: 'maavo start' would switch to the faster headless mode."; fi
}

restart() {   # start does the checks before it stops anything
    local mode=auto model=
    if running; then
        mode=$(running_mode); [[ $mode == monitors || $mode == headless ]] || mode=auto
        model=$(running_model); [[ $model != custom ]] || model=
    fi
    start "$mode" --again ${model:+--model "$model"} "$@"
}
state() {   # unit: stopped | stopping | waiting (for the GPU lock) | running (loaded or loading: the caller asks /health or /metrics)
    find_gpu
    local mons s=stopped mode= pid model= list
    mons=$(monitors | paste -sd' ')
    if running; then
        s=running mode=$(running_mode) model=$(running_model) pid=$(systemctl --user show "$unit" -p MainPID --value)
        [[ $(systemctl --user show "$unit" -p ActiveState --value) != deactivating ]] || s=stopping
        # serve.sh became "flock <lock> <server>": without a child process flock is still waiting
        [[ $s == running && $(cat "/proc/$pid/comm" 2>/dev/null) == flock && ! $(cat "/proc/$pid/task/$pid/children" 2>/dev/null) ]] && s=waiting
    fi
    list=$(offered "$model" | awk -F'\t' '{ n = split($4, p, "/"); printf "%s{\"name\":\"%s\",\"label\":\"%s\",\"id\":\"%s\",\"file\":\"%s\"}", (NR > 1 ? "," : ""), $1, $2, $3, p[n] }')
    printf '{"unit":"%s","mode":"%s","monitors":"%s","model":"%s","models":[%s]}\n' "$s" "$mode" "$mons" "$model" "$list"
}

cmd=${1:-}; shift || true
case $cmd in
    start) start "$@" ;;
    restart) restart "$@" ;;
    state) state ;;
    models) [[ ${1:-} == --all ]] && list=models || list=offered
        "$list" | awk -F'\t' '{ printf "%-12s %s (%s), engine: %s, images: %s\n", $1, $2, $4, $6 ($7 == "hidden" ? " (not optimised)" : ""), $5 == "-" ? "no vision file" : $5 }' ;;
    stop) if running; then systemctl --user stop "$unit"; echo "Stopped."; else echo "Not running."; fi ;;
    status) status ;;
    logs) exec journalctl --user -u "$unit" -f -n 40 -o cat ;;
    *) sed -n '2,9p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; [[ $cmd == "" || $cmd == help || $cmd == --help ]] || exit 2 ;;
esac
