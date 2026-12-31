#!/usr/bin/env bash
# Run a program of a build directory with the emulated graphics card (tests/emu) instead of the real one:
#   scripts/emu_run.sh <build dir>/<program> [arguments]
# Needs `cmake --build <build dir> --target maavo_emu`. The kernels run on the processor, about 1 s per pass of one token through the model, so it checks results and not speed.
# It does not touch the card, but take the usual lock: scripts/build_run.sh, or scripts/gpu_run.sh when the program loads the model (more than 4 GB of RAM).
# MAAVO_EMU_VRAM_MIB (9000): size of the card, taken from the RAM as it is used. MAAVO_EMU_THREADS (4). MAAVO_EMU_STATS=1: calls, instructions and time per kernel at the end;
# 2: also the clocks and bytes that a workgroup needs on the card at least, 3: and the instructions with the most LDS conflicts. MAAVO_EMU_DUMP=1: all registers of the lane when a kernel leaves its memory.
set -eu
lib=$(cd "$(dirname "$1")" && pwd)/emu
export LD_LIBRARY_PATH="$lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" MAAVO_EMU_VRAM_MIB=${MAAVO_EMU_VRAM_MIB:-9000} MAAVO_TEST_RESERVE_MIB=${MAAVO_TEST_RESERVE_MIB:-0}
if ! ldd "$1" | grep -qF "$lib/libamdhip64.so.7"; then
    echo "emu_run: $1 would not use the emulator ($lib/libamdhip64.so.7): not started" >&2
    exit 1
fi
exec "$@"
