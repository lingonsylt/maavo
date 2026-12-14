#!/usr/bin/env bash
# M0.2 run script. Run from anywhere; writes JSON + markdown to bench/results/m0.2/.
# Preconditions (checked): the Strata server is not running, no CPU reference job is
# running, VRAM use is idle. Get permission before stopping Strata.
#   usage: run.sh [--sections 1,2,3,4,5,6,7] [--out DIR] [--label NAME]
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
export MAAVO_ROCM="${MAAVO_ROCM:-$HOME/.local/opt/rocm-sdk-7.13}"
SECTIONS="1,2,3,4,5,6,7"
LABEL="main"
OUT="$ROOT/bench/results/m0.2"
while [ $# -gt 0 ]; do
  case "$1" in
    --sections) SECTIONS="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --label) LABEL="$2"; shift 2 ;;
    *) echo "unknown arg $1" >&2; exit 1 ;;
  esac
done
mkdir -p "$OUT"
BIN="$HERE/build/m02_spike"
[ -x "$BIN" ] || { echo "run build.sh first" >&2; exit 1; }

CARD=/sys/class/drm/card1/device
# --- preconditions: no silent measurements on a busy machine
if systemctl --user is-active --quiet maavo-refcpu; then echo "maavo-refcpu still active; wait for it" >&2; exit 1; fi
if pgrep -f 'strata|llama-server' >/dev/null 2>&1; then echo "a model server process is running; abort" >&2; pgrep -af 'strata|llama-server' >&2; exit 1; fi
VU=$(cat $CARD/mem_info_vram_used)
if [ "$VU" -gt $((1024*1024*1024)) ]; then echo "VRAM used is $VU B (> 1 GiB): GPU not idle; abort" >&2; exit 1; fi

export MAAVO_PROFILE_ID=${MAAVO_PROFILE_ID:-unavailable}
export MAAVO_GIT_COMMIT="$(git -C "$ROOT" rev-parse --short HEAD)$(git -C "$ROOT" diff --quiet -- bench/spikes/m0.2 || echo '+dirty')"
export MAAVO_HIPCC_VERSION="$("$MAAVO_ROCM/bin/hipcc" --version | sed -n '1p;2p' | tr '\n' ' ')"

# --- environment record (before)
{
  echo "date_utc: $(date -u +%FT%TZ)"
  echo "kernel: $(uname -r)"
  echo "doctor_profile_id: $MAAVO_PROFILE_ID"
  echo "git: $MAAVO_GIT_COMMIT"
  echo "hipcc: $MAAVO_HIPCC_VERSION"
  echo "maavo-dl (model download, network/disk only): $(systemctl --user is-active maavo-dl || true)"
  echo "maavo-refcpu: $(systemctl --user is-active maavo-refcpu || true)"
  echo "loadavg: $(cat /proc/loadavg)"
  echo "card1 power_dpm_force_performance_level: $(cat $CARD/power_dpm_force_performance_level)"
  for h in $CARD/hwmon/hwmon*; do
    for f in power1_cap power1_cap_default power1_cap_max power1_cap_min power1_average freq1_input freq2_input temp1_input; do
      [ -r "$h/$f" ] && echo "card1 hwmon $f: $(cat $h/$f)"
    done
  done
  echo "card1 pp_dpm_sclk:"; cat $CARD/pp_dpm_sclk
  echo "card1 pp_dpm_mclk:"; cat $CARD/pp_dpm_mclk
  echo "card1 mem_info_vram_used: $VU"
  echo "card1 pcie link: $(cat $CARD/current_link_speed 2>/dev/null) x$(cat $CARD/current_link_width 2>/dev/null)"
  echo "cpu governor cpu3: $(cat /sys/devices/system/cpu/cpu3/cpufreq/scaling_governor 2>/dev/null)"
} > "$OUT/environment_before_$LABEL.txt"

CMD="$BIN --sections $SECTIONS --co $HERE/build/kernels.co --hsa-co $HERE/build/hsa_kernels.co --out $OUT --label $LABEL"
export MAAVO_CMDLINE="$CMD"
echo "+ $CMD"
timeout 5400 $CMD 2>&1 | tee "$OUT/run_$LABEL.log"

# Copy/compute overlap and H2D again with SDMA disabled (copies then run as blit kernels): variant.
case "$LABEL:,$SECTIONS," in main:*,6,*|main:*,5,*)
  VSEC=""
  case ",$SECTIONS," in *,5,*) VSEC="5"; esac
  case ",$SECTIONS," in *,6,*) VSEC="${VSEC:+$VSEC,}6"; esac
  CMD2="$BIN --sections $VSEC --co $HERE/build/kernels.co --out $OUT --label sdma0"
  export MAAVO_CMDLINE="HSA_ENABLE_SDMA=0 $CMD2"
  echo "+ HSA_ENABLE_SDMA=0 $CMD2"
  HSA_ENABLE_SDMA=0 timeout 3600 $CMD2 2>&1 | tee "$OUT/run_sdma0.log"
;; esac

{
  echo "--- after ---"
  echo "date_utc: $(date -u +%FT%TZ)"
  echo "loadavg: $(cat /proc/loadavg)"
  echo "card1 pp_dpm_sclk:"; cat $CARD/pp_dpm_sclk
  echo "card1 pp_dpm_mclk:"; cat $CARD/pp_dpm_mclk
  for h in $CARD/hwmon/hwmon*; do echo "power1_average: $(cat $h/power1_average) temp1_input: $(cat $h/temp1_input)"; done
} > "$OUT/environment_after_$LABEL.txt"

python3 -I "$HERE/report_md.py" "$OUT"
