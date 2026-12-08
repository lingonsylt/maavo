cmake_minimum_required(VERSION 3.20)
project(maavo LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

add_library(maavo_core STATIC
    src/core/json.cpp
    src/core/stats.cpp
    src/core/parsers.cpp
    src/core/contention.cpp
    src/core/profile_id.cpp
    src/core/hip_runtime.cpp
)
target_include_directories(maavo_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_features(maavo_core PUBLIC cxx_std_20)

# Platform layer: exactly one implementation is compiled, selected here by OS.
# Shared code never contains #ifdef _WIN32 / __linux__ (plan D11).
if(WIN32)
    set(MAAVO_PLATFORM_SRC src/platform/windows/windows_platform.cpp)
else()
    set(MAAVO_PLATFORM_SRC src/platform/linux/linux_platform.cpp)
endif()

add_library(maavo_platform STATIC ${MAAVO_PLATFORM_SRC})
target_include_directories(maavo_platform PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(maavo_platform PUBLIC maavo_core)

if(WIN32)
    target_link_libraries(maavo_platform PUBLIC psapi advapi32 setupapi ntdll)
    add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
else()
    target_link_libraries(maavo_platform PUBLIC ${CMAKE_DL_LIBS})
endif()

add_executable(doctor
    src/tools/doctor/main.cpp
    src/tools/doctor/measure.cpp
    src/tools/doctor/report.cpp
)
target_link_libraries(doctor PRIVATE maavo_platform)

add_executable(maavo_tests
    tests/test_main.cpp
    tests/test_json.cpp
    tests/test_stats.cpp
    tests/test_parsers.cpp
    tests/test_contention.cpp
    tests/test_profile_id.cpp
    tests/test_output_name.cpp
    tests/test_hip_missing.cpp
    tests/test_schema.cpp
)
target_link_libraries(maavo_tests PRIVATE maavo_platform)
# Absolute path to the fixture directory, baked in for the unit tests.
string(REPLACE "\\" "/" MAAVO_FIXTURES_DIR_NATIVE
       "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures")
target_compile_definitions(maavo_tests PRIVATE
    MAAVO_FIXTURES_DIR="${MAAVO_FIXTURES_DIR_NATIVE}")

if(MSVC)
    foreach(tgt maavo_core maavo_platform doctor maavo_tests)
        target_compile_options(${tgt} PRIVATE /W4 /utf-8 /Zc:__cplusplus /EHsc)
    endforeach()
else()
    foreach(tgt maavo_core maavo_platform doctor maavo_tests)
        target_compile_options(${tgt} PRIVATE -Wall -Wextra -Wpedantic)
    endforeach()
endif()

enable_testing()
add_test(NAME unit_tests COMMAND maavo_tests
         WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
add_test(NAME schema_validation
         COMMAND maavo_tests --validate-schema-doctor $<TARGET_FILE:doctor>
                 ${CMAKE_CURRENT_SOURCE_DIR}/docs/machine_profile.schema.json
         WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})