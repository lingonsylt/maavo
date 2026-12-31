#!/usr/bin/env bash
# Shared helpers for the llama.cpp baseline scripts (sourced, not executed).
# Linux-only tooling (it reads sysfs); lives under scripts/bench, outside the engine's shared code.

BENCH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$BENCH_DIR/../.." && pwd)"
LLAMA_SRC="${LLAMA_SRC:-$REPO_ROOT/ref/llama.cpp}"
DEPS_DIR="$REPO_ROOT/ref/deps"
UNSLOTH_LLAMA="${UNSLOTH_LLAMA:-$HOME/.unsloth/llama.cpp}"
DRY_RUN="${DRY_RUN:-0}"

die()  { echo "ERROR: $*" >&2; exit 1; }
note() { echo "[$(date +%H:%M:%S)] $*" >&2; }

# run: print the command, execute it unless --dry-run.  Use for every command with side effects.
run() {
  if [ "$DRY_RUN" = 1 ]; then printf '+ '; printf '%q ' "$@"; printf '\n'; return 0; fi
  "$@"
}

# ---- GPU sysfs --------------------------------------------------------------------------------
# DRM_CARD (e.g. card1) may be given; otherwise the card with the largest vram_total is used.
find_card() {
  if [ -n "${DRM_CARD:-}" ]; then echo "$DRM_CARD"; return; fi
  local best="" bestv=0 c v
  for c in /sys/class/drm/card[0-9]*; do
    [ -r "$c/device/mem_info_vram_total" ] || continue
    v=$(cat "$c/device/mem_info_vram_total")
    if [ "$v" -gt "$bestv" ]; then bestv=$v; best=$(basename "$c"); fi
  done
  [ -n "$best" ] || { echo "unavailable: no DRM card exposes mem_info_vram_total" >&2; return 1; }
  echo "$best"
}
CARD_DEV=""
init_card() { local c; c=$(find_card) || return 1; CARD_DEV="/sys/class/drm/$c/device"; CARD_NAME="$c"; }
vram_used_bytes()  { cat "$CARD_DEV/mem_info_vram_used"; }
vram_total_bytes() { cat "$CARD_DEV/mem_info_vram_total"; }

# Abort if more than 1 GiB of VRAM is in use (Strata or any other process holds the GPU).
require_idle_gpu() {
  init_card || die "cannot read VRAM from sysfs"
  local used; used=$(vram_used_bytes)
  if [ "$used" -gt $((1024*1024*1024)) ]; then
    die "$CARD_NAME holds $((used/1024/1024)) MiB of VRAM (> 1024 MiB). Stop Strata ('strata launch --stop') or whatever uses the GPU, then rerun. Nothing was started."
  fi
  note "GPU idle check ok: $CARD_NAME vram_used=$((used/1024/1024)) MiB of $(( $(vram_total_bytes)/1024/1024 )) MiB"
}

# Sample vram_used every 0.25 s into a file until killed.  Echo the sampler PID.
start_vram_sampler() {  # $1 = output file
  ( while :; do cat "$CARD_DEV/mem_info_vram_used" >> "$1" 2>/dev/null; sleep 0.25; done ) >/dev/null 2>&1 &   # detach stdout, or $(start_vram_sampler) never returns
  echo $!
}
peak_mib() { [ -s "$1" ] && sort -n "$1" | tail -1 | awk '{printf "%d", $1/1048576}' || echo "NA"; }

# ---- environment capture ----------------------------------------------------------------------
capture_env() {  # $1 = output file, $2 = backend, $3 = bin dir
  {
    echo "date_utc=$(date -u +%FT%TZ)"
    echo "host=$(hostname)"
    echo "kernel=$(uname -srvm)"
    echo "cpu=$(awk -F: '/model name/{print $2; exit}' /proc/cpuinfo | sed 's/^ //')"
    echo "cpu_governor=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo unavailable)"
    echo "mem_total_kib=$(awk '/MemTotal/{print $2}' /proc/meminfo)"
    echo "mem_available_kib=$(awk '/MemAvailable/{print $2}' /proc/meminfo)"
    echo "backend=$2"
    echo "bin_dir=$3"
    echo "llama_source=$LLAMA_SRC"
    if [ -f "$LLAMA_SRC/UNSLOTH_PREBUILT_INFO.json" ]; then
      echo "llama_source_info=$(python3 -I -c "import json,sys;d=json.load(open(sys.argv[1]));print('tag',d.get('tag'),'commit',d.get('source_commit'))" "$LLAMA_SRC/UNSLOTH_PREBUILT_INFO.json")"
    fi
    if [ -n "${CARD_DEV:-}" ]; then
      echo "gpu_card=$CARD_NAME"
      echo "gpu_vram_total_bytes=$(vram_total_bytes)"
      echo "gpu_vram_used_bytes_at_start=$(vram_used_bytes)"
      for f in "$CARD_DEV"/hwmon/hwmon*/power1_cap "$CARD_DEV"/hwmon/hwmon*/power1_cap_max "$CARD_DEV"/hwmon/hwmon*/power1_average; do
        [ -r "$f" ] && echo "$(basename "$(dirname "$f")")/$(basename "$f")=$(cat "$f")"
      done
      echo "power_dpm_force_performance_level=$(cat "$CARD_DEV/power_dpm_force_performance_level" 2>/dev/null || echo unavailable)"
      echo "pp_dpm_sclk<<"; cat "$CARD_DEV/pp_dpm_sclk" 2>/dev/null || echo unavailable; echo ">>"
      echo "pp_dpm_mclk<<"; cat "$CARD_DEV/pp_dpm_mclk" 2>/dev/null || echo unavailable; echo ">>"
      echo "pp_dpm_pcie<<"; cat "$CARD_DEV/pp_dpm_pcie" 2>/dev/null || echo unavailable; echo ">>"
    fi
    echo "vulkan_driver<<"; (vulkaninfo --summary 2>/dev/null | grep -E "deviceName|driverInfo|apiVersion" | head -6) || echo unavailable; echo ">>"
    case "$2" in
      hip)          echo "hip_runtime=$(ls "$DEPS_DIR"/rocm-root/lib/libamdhip64.so.7.* 2>/dev/null | head -1 | xargs -r basename || echo unavailable)";;
      unsloth-hip)  echo "hip_runtime=$(ls "$3"/libamdhip64.so.7.* 2>/dev/null | head -1 | xargs -r basename || echo unavailable)";;
    esac
    echo "other_gpu_processes<<"; (ps -eo pid,comm,args --no-headers | grep -E "strata|llama-|ollama|vllm" | grep -v grep | cut -c1-120) || true; echo ">>"
  } > "$1" 2>&1
}

# ---- backend resolution -----------------------------------------------------------------------
# Sets BIN_DIR, BACKEND_ENV (array of VAR=value), DEV_HINT.
resolve_backend() {  # $1 = hip|vulkan|unsloth-hip
  BACKEND_ENV=()
  local core libs
  core=$(ls -d "$HOME"/.cache/uv/archive-v0/*/_rocm_sdk_core 2>/dev/null | head -1)
  libs=$(ls -d "$HOME"/.cache/uv/archive-v0/*/_rocm_sdk_libraries_gfx110X_all 2>/dev/null | head -1)
  case "$1" in
    hip)
      BIN_DIR="$LLAMA_SRC/build-hip/bin"
      BACKEND_ENV=("LD_LIBRARY_PATH=$BIN_DIR${core:+:$core/lib}${libs:+:$libs/lib}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}")
      DEV_PAT='gfx1101|7800 XT';;
    vulkan)
      BIN_DIR="$LLAMA_SRC/build-vulkan/bin"
      DEV_PAT='7800 XT';;
    unsloth-hip)
      BIN_DIR="$UNSLOTH_LLAMA/build/bin"
      BACKEND_ENV=("LD_LIBRARY_PATH=$BIN_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}")
      DEV_PAT='gfx1101|7800 XT';;
    *) die "backend must be hip, vulkan or unsloth-hip (got '$1')";;
  esac
}
