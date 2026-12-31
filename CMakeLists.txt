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
    src/core/cpu_features.cpp
    src/core/gpu_info.cpp
    src/core/io_policy.cpp
    src/core/probe_logic.cpp
    src/core/sysfs.cpp
)
target_include_directories(maavo_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_features(maavo_core PUBLIC cxx_std_20)

# Platform layer: exactly one implementation is compiled, selected here by OS.
# Shared code never contains #ifdef _WIN32 / __linux__ (plan D11).
if(WIN32)
    set(MAAVO_PLATFORM_SRC src/platform/windows/windows_platform.cpp
                           src/platform/windows/windows_platform_ext.cpp
                           src/platform/windows/windows_platform_spill.cpp)
else()
    set(MAAVO_PLATFORM_SRC src/platform/linux/linux_platform.cpp
                           src/platform/linux/linux_platform_ext.cpp
                           src/platform/linux/linux_platform_spill.cpp)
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

# Model formats: quant type tables, GGUF reader, maavo pack (M1.1). Needs the
# platform layer for file mapping, so it sits above maavo_platform. Never links HIP.
add_library(maavo_formats STATIC
    src/core/quant/types.cpp
    src/core/quant/dequant.cpp
    src/core/quant/iq_tables.cpp
    src/core/gguf/gguf.cpp
    src/core/pack/classify.cpp
    src/core/pack/kv_codec.cpp
    src/core/pack/layout.cpp
    src/core/pack/writer.cpp
    src/core/pack/reader.cpp
    src/core/pack/verify.cpp
    src/core/model/config.cpp
)
target_include_directories(maavo_formats PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(maavo_formats PUBLIC maavo_platform)

# CPU reference forward pass (M2.1): F32 oracle, never linked into the engine proper.
add_library(maavo_ref STATIC
    src/cpu/ref/ops.cpp
    src/cpu/ref/layers.cpp
    src/cpu/ref/model.cpp
    src/cpu/ref/kld.cpp
    src/cpu/ref/dflash.cpp
    src/cpu/ref/vision.cpp
)
target_include_directories(maavo_ref PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(maavo_ref PUBLIC maavo_formats)
if(NOT MSVC)
    # explicit target, no -march=native (docs/spec/engine_architecture.md section 1);
    # -O3 so that the 16-lane dot loops vectorise.
    set(MAAVO_REF_MARCH "znver4" CACHE STRING "-march for the CPU reference (empty: compiler default)")
    target_compile_options(maavo_ref PRIVATE -O3)
    if(MAAVO_REF_MARCH)
        target_compile_options(maavo_ref PRIVATE -march=${MAAVO_REF_MARCH})
    endif()
endif()

add_executable(maavo-ref src/tools/ref/main.cpp src/tools/ref/mtp_study.cpp src/tools/ref/dflash_study.cpp)
target_link_libraries(maavo-ref PRIVATE maavo_ref)
add_executable(maavo-headscreen-dump src/tools/headscreen/dump.cpp)   # M7.15 study
target_link_libraries(maavo-headscreen-dump PRIVATE maavo_ref)
add_executable(maavo-vision src/tools/vision/main.cpp)   # M11.1: CPU reference of the vision encoder
target_link_libraries(maavo-vision PRIVATE maavo_ref)

add_executable(maavo-inspect src/tools/inspect/main.cpp)
target_link_libraries(maavo-inspect PRIVATE maavo_formats)
add_executable(maavo-pack src/tools/pack/main.cpp)
target_link_libraries(maavo-pack PRIVATE maavo_formats)

# Tokenizer and chat template (M1.2): byte-level BPE identical to llama.cpp, native template renderer.
add_library(maavo_tokenizer STATIC
    src/core/tokenizer/unicode.cpp
    src/core/tokenizer/unicode_tables.cpp
    src/core/tokenizer/tokenizer.cpp
    src/core/tokenizer/tokenizer_gguf.cpp
    src/core/tokenizer/chat_template.cpp
)
target_include_directories(maavo_tokenizer PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(maavo_tokenizer PUBLIC maavo_formats)
add_executable(maavo-spillbench src/tools/spillbench/main.cpp)   # M10.6a: sequential direct-I/O rates of the park spill directory
target_link_libraries(maavo-spillbench PRIVATE maavo_platform)
add_executable(maavo-tokenize src/tools/tokenize/main.cpp)
target_link_libraries(maavo-tokenize PRIVATE maavo_tokenizer)
if(NOT MSVC)
    target_compile_options(maavo_tokenizer PRIVATE -Wall -Wextra -Wpedantic)
    target_compile_options(maavo-tokenize PRIVATE -Wall -Wextra -Wpedantic)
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
    tests/test_gpu_info.cpp
    tests/test_io_policy.cpp
    tests/test_probe_logic.cpp
    tests/test_quant_types.cpp
    tests/test_dequant.cpp
    tests/test_file_variant.cpp
    tests/test_ref_ops.cpp
    tests/test_ref_modules.cpp
    tests/test_ref_kld.cpp
    tests/test_ref_config.cpp
    tests/test_vision.cpp
    tests/test_gguf.cpp
    tests/test_pack.cpp
    tests/test_tokenizer.cpp
)
target_link_libraries(maavo_tests PRIVATE maavo_tokenizer)
add_dependencies(maavo_tests maavo-tokenize)
target_link_libraries(maavo_tests PRIVATE maavo_formats maavo_ref)
# The CLI smoke tests run the tool binaries from the build directory.
add_dependencies(maavo_tests maavo-inspect maavo-pack)
# Absolute path to the fixture directory, baked in for the unit tests.
string(REPLACE "\\" "/" MAAVO_FIXTURES_DIR_NATIVE
       "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures")
target_compile_definitions(maavo_tests PRIVATE
    MAAVO_FIXTURES_DIR="${MAAVO_FIXTURES_DIR_NATIVE}"
    MAAVO_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")

if(MSVC)
    foreach(tgt maavo_core maavo_platform maavo_formats maavo_ref maavo-ref maavo-vision maavo-inspect maavo-pack doctor maavo_tests)
        target_compile_options(${tgt} PRIVATE /W4 /utf-8 /Zc:__cplusplus /EHsc)
    endforeach()
else()
    foreach(tgt maavo_core maavo_platform maavo_formats maavo_ref maavo-ref maavo-vision maavo-inspect maavo-pack doctor maavo_tests)
        target_compile_options(${tgt} PRIVATE -Wall -Wextra -Wpedantic)
    endforeach()
endif()

enable_testing()
add_test(NAME unit_tests COMMAND maavo_tests
         WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
# Tokenizer and chat-template tests, also run as their own ctest entries (they are part of unit_tests too).
add_test(NAME tokenizer_parity COMMAND maavo_tests tok_
         WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
add_test(NAME chat_template_parity COMMAND maavo_tests chat_
         WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
add_test(NAME schema_validation
         COMMAND maavo_tests --validate-schema-doctor $<TARGET_FILE:doctor>
                 ${CMAKE_CURRENT_SOURCE_DIR}/docs/machine_profile.schema.json
         WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
# Optional: gfx1101 HIP kernel compile check (task 0.2, step 7).
# NOT part of the default build: enable with -DMAAVO_HIP_COMPILE_CHECK=ON.
# Compiles tests/hip_compile_check/vector_add.cpp with hipcc for gfx1101
# and checks the resulting object embeds a gfx1101 offload entry.
# The object is only compiled and inspected; nothing GPU-side is run.
option(MAAVO_HIP_COMPILE_CHECK
       "Compile (never run) a trivial HIP kernel for gfx1101 to verify the toolchain" OFF)
if(MAAVO_HIP_COMPILE_CHECK)
    find_program(MAAVO_HIPCC hipcc DOC "Path to the HIP compiler driver (hipcc)")
    if(NOT MAAVO_HIPCC)
        message(FATAL_ERROR
            "MAAVO_HIP_COMPILE_CHECK=ON but hipcc was not found in PATH. "
            "Install ROCm (pacman: rocm-hip-sdk) or pass -DMAAVO_HIPCC=<path>.")
    endif()
    add_custom_target(hip_compile_check
        COMMAND ${MAAVO_HIPCC} --offload-arch=gfx1101 -c
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/hip_compile_check/vector_add.cpp
                -o ${CMAKE_CURRENT_BINARY_DIR}/vector_add_gfx1101.o
        COMMAND ${CMAKE_COMMAND}
                -DINPUT=${CMAKE_CURRENT_BINARY_DIR}/vector_add_gfx1101.o
                -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/hip_compile_check/verify_gfx1101.cmake
        VERBATIM
        COMMENT "HIP compile check: vector_add for gfx1101 (compile only, never executed)")
endif()

# GPU runtime, offline-compiled HIP kernels (M3.1), GPU tests and kernel benchmarks.
include(cmake/maavo_gpu.cmake)
if(MAAVO_GPU)
    # Engine (M2.2): simple GPU model runner, the maavo-run tool and the GPU op / forward-pass tests.
    add_library(maavo_engine STATIC src/engine/engine.cpp src/engine/decode_program.cpp src/engine/head_sketch.cpp src/engine/recurrent.cpp src/engine/spec.cpp src/engine/expert_cache.cpp src/engine/prefill.cpp src/engine/vision_gpu.cpp)
    target_include_directories(maavo_engine PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(maavo_engine PUBLIC maavo_gpu maavo_ref maavo_formats)
    target_compile_options(maavo_engine PRIVATE -O2 -Wall -Wextra -Wno-unused-parameter)
    add_executable(maavo-run src/tools/run/main.cpp)
    target_link_libraries(maavo-run PRIVATE maavo_engine maavo_tokenizer)
    target_compile_options(maavo-run PRIVATE -O2 -Wall -Wextra)
    add_executable(maavo-round-replay EXCLUDE_FROM_ALL bench/mtp_study/round_replay.cpp)   # task V2: paired A/B of sampled decode rounds at 20K-40K
    target_link_libraries(maavo-round-replay PRIVATE maavo_engine maavo_tokenizer)
    add_executable(maavo-long src/tools/long/main.cpp)   # M7.1: long-context / prefix-cache measurements
    target_link_libraries(maavo-long PRIVATE maavo_engine maavo_tokenizer)
    target_compile_options(maavo-long PRIVATE -O2 -Wall -Wextra)
    add_executable(maavo-vision-gpu src/tools/vision/gpu_main.cpp)   # M11.2: the vision encoder on the GPU, standalone
    target_link_libraries(maavo-vision-gpu PRIVATE maavo_engine)
    target_compile_options(maavo-vision-gpu PRIVATE -O2 -Wall -Wextra)
    add_executable(maavo-image-parity src/tools/vision/parity_main.cpp)   # M11.3b: prompts with images, GPU engine against the CPU reference
    target_link_libraries(maavo-image-parity PRIVATE maavo_engine maavo_tokenizer)
    target_compile_options(maavo-image-parity PRIVATE -O2 -Wall -Wextra)
    add_executable(maavo_gpu_tests
        tests/test_main_gpu.cpp
        tests/test_gpu_gemv.cpp
        tests/test_gpu_moe.cpp
        tests/test_gpu_ops.cpp
        tests/test_gpu_forward.cpp
        tests/test_gpu_window.cpp
        tests/test_gpu_head.cpp
        tests/test_gpu_window_ms.cpp
        tests/test_gpu_spec.cpp
        tests/test_gpu_cache.cpp
        tests/test_gpu_vmm.cpp
        tests/test_gpu_prefill.cpp
        tests/test_gpu_vision.cpp
        tests/test_gpu_variant.cpp)
    target_link_libraries(maavo_gpu_tests PRIVATE maavo_engine maavo_gpu maavo_formats maavo_ref maavo_tokenizer)
    target_compile_options(maavo_gpu_tests PRIVATE -Wall -Wextra -Wpedantic -O2)
    # The kernels on the processor (tests/emu, docs/RUNBOOK_tests.md): a libamdhip64.so.7 that stands in for the real one, so that a program runs without the graphics card. Built on request (target maavo_emu).
    add_library(maavo_emu SHARED EXCLUDE_FROM_ALL tests/emu/isa.cpp tests/emu/program.cpp tests/emu/hip.cpp)
    target_include_directories(maavo_emu SYSTEM PRIVATE "${MAAVO_ROCM}/include")
    target_compile_definitions(maavo_emu PRIVATE MAAVO_EMU_OBJDUMP="${MAAVO_LLVM}/llvm-objdump")
    target_compile_options(maavo_emu PRIVATE -O2 -march=x86-64-v4 -mprefer-vector-width=512 -ffp-contract=off -fno-math-errno -fno-trapping-math -fno-strict-aliasing -Wall -Wextra)
    target_link_options(maavo_emu PRIVATE "-Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/tests/emu/hip.map" "-Wl,-soname,libamdhip64.so.7")
    set_target_properties(maavo_emu PROPERTIES OUTPUT_NAME amdhip64 SUFFIX ".so.7" NO_SONAME TRUE LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/emu")
    # Registered as separate ctest entries (M7.5: a leading ^ in the filter means a prefix match, so that an area does not also run the tests whose names merely contain its prefix); each skips with a reason when no free gfx1101 is present.
    add_test(NAME gpu_gemv COMMAND maavo_gpu_tests ^gemv_
             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    add_test(NAME gpu_moe COMMAND maavo_gpu_tests ^moe_
             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    add_test(NAME gpu_ops COMMAND maavo_gpu_tests ^ops_
             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    add_test(NAME gpu_forward COMMAND maavo_gpu_tests ^forward_
             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    add_test(NAME gpu_window COMMAND maavo_gpu_tests ^window_
             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    add_test(NAME gpu_spec COMMAND maavo_gpu_tests ^spec_
             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    add_test(NAME gpu_cache COMMAND maavo_gpu_tests ^cache_
             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    add_test(NAME gpu_prefill COMMAND maavo_gpu_tests ^prefill_
             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    add_test(NAME gpu_vision COMMAND maavo_gpu_tests ^vision_
             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    add_test(NAME gpu_variant COMMAND maavo_gpu_tests ^variant_   # M12.1
             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    set_tests_properties(gpu_gemv gpu_moe gpu_ops gpu_forward gpu_window gpu_spec gpu_cache gpu_prefill gpu_vision gpu_variant PROPERTIES SKIP_REGULAR_EXPRESSION "SKIPPED:" RUN_SERIAL TRUE)
endif()

# HTTP inference server, task M9.1 (needs maavo_tests and, with the GPU build, maavo_engine: keep this last).
include(cmake/maavo_server.cmake)

# Web dashboard (task M13.1).
include(cmake/maavo_dashboard.cmake)

# Token sampling, exact speculative sampling (task M5.3).
include(cmake/maavo_sampling.cmake)

# ---- ctest tiers (task M7.5, docs/RUNBOOK_tests.md) ----------------------------------------------------------------------------------------------------------
#   ctest -L quick   the CPU tests plus gpu_quick: ONE maavo_gpu_tests process that runs a curated subtest list, at least one GPU test per subsystem, about 3 minutes
#   ctest -L full    everything: the CPU tests and every per-area GPU entry (gpu_quick is not part of it: its subtests are all inside the per-area entries)
# The per-area entries stay separate processes (a failing area is named by ctest, and `ctest -R gpu_spec` still works).
set(MAAVO_CPU_TESTS unit_tests tokenizer_parity chat_template_parity schema_validation sampling_cpu server_api dashboard)
set(MAAVO_GPU_AREA_TESTS gpu_gemv gpu_moe gpu_ops gpu_forward gpu_window gpu_spec gpu_cache gpu_prefill gpu_vision gpu_variant gpu_sampling gpu_spec_sampling gpu_backend gpu_images)
foreach(t ${MAAVO_CPU_TESTS})
    if(TEST ${t})
        set_tests_properties(${t} PROPERTIES LABELS "quick;full")
    endif()
endforeach()
foreach(t ${MAAVO_GPU_AREA_TESTS})
    if(TEST ${t})
        set_tests_properties(${t} PROPERTIES LABELS "full")
    endif()
endforeach()
if(MAAVO_GPU)
    # The quick tier: the subtests of the list, in this order (grouped by engine configuration so that the pooled engine is opened as few times as possible; tests/gpu_pool.h).
    # Filter items are name substrings, comma separated.
    set(MAAVO_GPU_QUICK_FILTER "gemv_quantize_x,gemv_synthetic_q4_k,gemv_synthetic_iq2_xxs,gemv_real_ud_iq4_xs,moe_real_experts_iq2_xxs,ops_rmsnorm,ops_gdn_step,ops_gemv_f32_bf16,prefill_products,prefill_hyper_connections,prefill_gdn,prefill_attention,prefill_experts,prefill_feed,vision_gpu_matches_reference,smpgpu_sample_matches_cpu_reference,smpgpu_verify_matches_cpu_reference,smpgpu_sample_rows_batched,window_matches_ops,window_matches_sequential,window_rollback,window_state_roundtrip,window_head_sketch,window_screened_head,quick_spec_exact,quick_spec_end_state,specsmp_window_rows_follow_the_model,backend_draft_controller_settles,backend_session_park_exact,backend_session_spill_exact,forward_vs_ref_iq4xs,cache_spec_exact,window_ms_exact_quick,sched_prefill_part_exact,sched_extend_catchup_exact,sched_concurrent_exact")
    add_test(NAME gpu_quick COMMAND maavo_gpu_tests "${MAAVO_GPU_QUICK_FILTER}"
             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    set_tests_properties(gpu_quick PROPERTIES SKIP_REGULAR_EXPRESSION "SKIPPED:" RUN_SERIAL TRUE LABELS "quick")
endif()
