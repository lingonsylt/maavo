#!/usr/bin/env bash
# One-command doctor wrapper for Linux.
#
# Modes:
#   (default)   real run, with --require-clean. Refuses (exit 2) unless the
#               machine is idle. FORBIDDEN while the LLM server is running.
#   --dry-run   passed through to doctor (no measurements). --require-clean
#               is kept, so on a busy machine this exits 2 with the refusal.
#   --test      dry run WITHOUT --require-clean: proves the whole plumbing
#               (JSON, summary, raw dir, zip) on any machine state. Safe
#               while the model server runs; takes no measurements.
#
# Usage: run_doctor.sh [--dry-run|--test] [--hip-lib <path>] [--gpu <cardN|BDF>] <scratch-dir>
#
# <scratch-dir> (one positional argument) is REQUIRED for a real run: it is
# passed to doctor as --scratch-dir and must be a directory on the NVMe
# drive (tmpfs/ramfs are refused, /tmp is usually tmpfs). Optional for
# --dry-run and --test, which do no I/O. --hip-lib and --gpu are passed
# through to doctor unchanged.
#
# The wrapper takes every output path from doctor's machine-readable
# RESULT_JSON= / RESULT_SUMMARY= / RESULT_RAW= lines, checks each path
# exists, and prints RESULT ZIP only after the archive exists, is
# non-empty, and its contents have been listed. Any failure exits
# non-zero with a clear message.
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$REPO/doctor_out"

MODE="real"
EXTRA=()
PASS=()
while [ $# -gt 0 ]; do
    case "$1" in
        --dry-run) MODE="dry" ;;
        --test)    MODE="test" ;;
        --hip-lib|--gpu)
            if [ $# -lt 2 ]; then echo "error: $1 requires a value" >&2; exit 1; fi
            PASS+=("$1" "$2")
            shift ;;
        -*) echo "error: unknown option '$1'" >&2; exit 1 ;;
        *)  EXTRA+=("$1") ;;
    esac
    shift
done

if [ "$MODE" = "real" ] && [ ${#EXTRA[@]} -eq 0 ]; then
    echo "error: a scratch directory is required for a real run (the I/O test must not run on tmpfs)." >&2
    echo "usage: $0 [--hip-lib <path>] [--gpu <cardN|BDF>] <scratch-dir-on-the-NVMe>" >&2
    echo "example: $0 --hip-lib ~/.unsloth/llama.cpp/build/bin/libamdhip64.so \$HOME/maavo_scratch" >&2
    exit 1
fi

DOCTOR=""
for cand in "$REPO/build/linux-release/doctor" "$REPO/build-native/doctor" "$REPO/build/doctor"; do
    if [ -x "$cand" ]; then DOCTOR="$cand"; break; fi
done
if [ -z "$DOCTOR" ]; then
    echo "error: no doctor binary found. Build it first (docs/RUNBOOK_doctor.md):" >&2
    echo "  cmake --preset linux-release && cmake --build --preset linux-release" >&2
    exit 1
fi

mkdir -p "$OUT"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
ARGS=()
if [ "$MODE" != "test" ]; then ARGS+=(--require-clean); fi
if [ "$MODE" != "real" ]; then ARGS+=(--dry-run); fi
ARGS+=(--json "$OUT/doctor_${STAMP}.json" --save-raw "$OUT/doctor_${STAMP}_raw")
if [ ${#PASS[@]} -gt 0 ]; then ARGS+=("${PASS[@]}"); fi
if [ ${#EXTRA[@]} -gt 0 ]; then
    if [ ${#EXTRA[@]} -ne 1 ]; then
        echo "error: pass at most one positional argument (--scratch-dir), got ${#EXTRA[@]}" >&2
        exit 1
    fi
    ARGS+=(--scratch-dir "${EXTRA[0]}")
fi

echo "Running: $DOCTOR ${ARGS[*]}"
EXIT=0
OUTPUT="$("$DOCTOR" "${ARGS[@]}")" || EXIT=$?
printf '%s\n' "$OUTPUT"
if [ "$EXIT" -ne 0 ]; then
    echo "" >&2
    if [ "$EXIT" -eq 2 ]; then
        echo "error: doctor exited 2: the machine was not CLEAN (contaminated or unknown)." >&2
        echo "Stop whatever is using the GPU/CPU (see the reasons above), then run again." >&2
    else
        echo "error: doctor exited with code $EXIT." >&2
    fi
    exit "$EXIT"
fi

pick_result() {
    printf '%s\n' "$OUTPUT" | sed -n "s/^$1=//p" | tail -n1
}
JSON="$(pick_result RESULT_JSON)"
SUMMARY="$(pick_result RESULT_SUMMARY)"
RAW="$(pick_result RESULT_RAW)"

for pair in "RESULT_JSON:$JSON" "RESULT_SUMMARY:$SUMMARY" "RESULT_RAW:$RAW"; do
    if [ -z "${pair#*:}" ]; then
        echo "error: doctor printed no ${pair%%:*} line; cannot continue." >&2
        exit 1
    fi
done
[ -f "$JSON" ]    || { echo "error: RESULT_JSON path is not a file: $JSON" >&2; exit 1; }
[ -f "$SUMMARY" ] || { echo "error: RESULT_SUMMARY path is not a file: $SUMMARY" >&2; exit 1; }
[ -d "$RAW" ]     || { echo "error: RESULT_RAW path is not a directory: $RAW" >&2; exit 1; }

ID="$(awk -F'"' '/"machine_profile_id"/ { print $4; exit }' "$JSON")"
if [ "${#ID}" -ne 16 ]; then
    echo "error: no 16-hex machine_profile_id in $JSON; cannot name the zip." >&2
    exit 1
fi
case "$ID" in
    *[!0-9a-f]*)
        echo "error: machine_profile_id '$ID' is not 16 lowercase hex chars." >&2
        exit 1
        ;;
esac

if ! command -v zip >/dev/null 2>&1 || ! command -v zipinfo >/dev/null 2>&1; then
    echo "error: zip/zipinfo are not installed; install with: sudo pacman -S zip" >&2
    echo "Files to copy by hand instead:" >&2
    echo "  $JSON" >&2
    echo "  $SUMMARY" >&2
    echo "  $RAW/" >&2
    exit 1
fi

ZIP_DIR="$(dirname "$JSON")"
ZIP_NAME="maavo_profile_$ID.zip"
ZIP="$ZIP_DIR/$ZIP_NAME"
if [ -e "$ZIP" ]; then
    echo "error: $ZIP already exists; remove it first (a run is not overwritten)." >&2
    exit 1
fi

ITEMS=()
for p in "$JSON" "$SUMMARY" "$RAW"; do
    rel="$(realpath --relative-to="$ZIP_DIR" "$p")"
    if [ ! -e "$ZIP_DIR/$rel" ]; then
        echo "error: zip item vanished before zipping: $p" >&2
        exit 1
    fi
    ITEMS+=("$rel")
done

cd "$ZIP_DIR"
if ! zip -q -r "$ZIP_NAME" "${ITEMS[@]}"; then
    echo "error: zip command failed for $ZIP_NAME." >&2
    exit 1
fi
if [ ! -s "$ZIP" ]; then
    echo "error: $ZIP is missing or empty; not reporting success." >&2
    exit 1
fi

echo ""
echo "ZIP contents:"
zipinfo -1 "$ZIP"
echo ""
echo "RESULT ZIP: $ZIP"
echo "Review the archive for private data before sharing."
