#!/usr/bin/env bash
# One-command doctor wrapper for Linux.
# Idle checking is done by doctor itself: --require-clean makes doctor run
# its contention probes first and abort (exit code 2) when the machine is
# not clean. This wrapper then zips the JSON + readable summary + raw
# captures into one file named with the machine profile id.
#
# NOTE: written on the development system, never executed anywhere. [UNVERIFIED]
set -u

REPO="$(cd "$(dirname "$0")/.." && pwd)"
DOCTOR=""
for cand in "$REPO/build/linux-release/doctor" "$REPO/build-native/doctor" "$REPO/build/doctor"; do
    if [ -x "$cand" ]; then DOCTOR="$cand"; break; fi
done
if [ -z "$DOCTOR" ]; then
    echo "doctor not found. Build it first (see docs/RUNBOOK_doctor.md):" >&2
    echo "  cmake -S . -B build-native -DCMAKE_BUILD_TYPE=Release" >&2
    echo "  cmake --build build-native" >&2
    exit 1
fi

OUT="$REPO/doctor_out"
mkdir -p "$OUT"
STAMP="$(date +%Y%m%d_%H%M%S)"
JSON="$OUT/run_$STAMP.json"
RAW="$OUT/run_${STAMP}_raw"

ARGS=(--require-clean --json "$JSON" --save-raw "$RAW")
if [ $# -ge 1 ] && [ -n "${1:-}" ]; then ARGS+=(--scratch-dir "$1"); fi

echo "Running: $DOCTOR ${ARGS[*]}"
OUTPUT="$("$DOCTOR" "${ARGS[@]}")"
EXIT=$?
echo "$OUTPUT"
if [ $EXIT -ne 0 ]; then
    echo ""
    echo "doctor exited with code $EXIT."
    if [ $EXIT -eq 2 ]; then
        echo "The machine was not CLEAN (contaminated or unknown)."
        echo "Stop whatever is using the GPU/CPU (see the reasons above), then run this script again."
    fi
    exit $EXIT
fi

# Machine profile id from doctor's line: "doctor: profile id <id>, target tags: ..."
ID="unknown_id"
ID="$(echo "$OUTPUT" | sed -n 's/.*profile id \([0-9a-f]\{16\}\).*/\1/p' | head -n1)"
if [ -z "$ID" ]; then ID="unknown_id"; fi

BASE="$(basename "$JSON" .json)"
SUMMARY="$OUT/$BASE.txt"
ZIP="$OUT/maavo_profile_$ID.zip"
rm -f "$ZIP"

if ! command -v zip >/dev/null 2>&1; then
    echo "zip is not installed; cannot create the result archive." >&2
    echo "Install it (e.g. 'sudo pacman -S zip') or copy these files by hand:" >&2
    echo "  $JSON" >&2
    echo "  $SUMMARY" >&2
    echo "  $RAW/" >&2
    exit 1
fi

ITEMS=("$JSON")
[ -f "$SUMMARY" ] && ITEMS+=("$SUMMARY") || echo "warning: summary file not found: $SUMMARY" >&2
[ -d "$RAW" ] && ITEMS+=("$RAW") || echo "warning: raw dir not found: $RAW" >&2

(cd "$OUT" && zip -q -r "maavo_profile_$ID.zip" "${ITEMS[@]/#"$OUT"/}")
echo ""
echo "RESULT ZIP: $ZIP"
echo "Review the archive for private data before sharing."