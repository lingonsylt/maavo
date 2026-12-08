# Checks that an object file produced by hipcc for gfx1101 embeds a
# gfx1101 offload entry (the clang offload bundle carries the target
# triple "hipv4-amdgcn-amd-amdhsa--gfx1101" as plain bytes).
# Usage: cmake -DINPUT=<object file> -P verify_gfx1101.cmake
# Exit code 0 = gfx1101 entry found, non-zero = not found.
if(NOT DEFINED INPUT)
    message(FATAL_ERROR "INPUT is not set")
endif()
file(READ "${INPUT}" RAW HEX)
# "gfx1101" as lowercase hex: 67 66 78 31 31 30 31
string(FIND "${RAW}" "67667831313031" POS)
if(POS LESS 0)
    message(FATAL_ERROR "no gfx1101 offload entry found in ${INPUT}")
endif()
message(STATUS "gfx1101 offload entry found in ${INPUT}")
