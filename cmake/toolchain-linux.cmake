# Cross compile-check toolchain for the Linux platform implementation.
# Requires a cross compiler. This toolchain only checks compilation.
set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR x86_64)

if(DEFINED ENV{MAAVO_LINUX_CXX})
    set(CMAKE_CXX_COMPILER "$ENV{MAAVO_LINUX_CXX}")
else()
    find_program(MAAVO_LINUX_GXX NAMES x86_64-linux-gnu-g++ g++-x86_64-linux-gnu)
    if(MAAVO_LINUX_GXX)
        set(CMAKE_CXX_COMPILER "${MAAVO_LINUX_GXX}")
    else()
        message(FATAL_ERROR
            "No Linux cross compiler found. Set MAAVO_LINUX_CXX to a compiler "
            "command (for example a portable zig c++ wrapper script). Without it "
            "the Linux code stays 'written, not compiled'.")
    endif()
endif()
