# The Qwen4-35B-A3B engine: kernels, libraries, the server program maavo-server, tools and tests. Included from the top-level CMakeLists.txt.

# Text format, model config and session planning: CPU only.
add_library(maavo_qwen4_text STATIC
    src/models/qwen4/config.cpp
    src/models/qwen4/chat_template.cpp
    src/models/qwen4/server/prefix_plan.cpp)
target_link_libraries(maavo_qwen4_text PUBLIC maavo_formats maavo_tokenizer)

# CPU reference forward pass (M2.1): the F32 oracle.
add_library(maavo_qwen4_ref STATIC
    src/models/qwen4/ref/layers.cpp
    src/models/qwen4/ref/model.cpp
    src/models/qwen4/ref/dflash.cpp
    src/models/qwen4/ref/vision.cpp)
target_link_libraries(maavo_qwen4_ref PUBLIC maavo_ref maavo_qwen4_text)

# The chat format of the server: template, reply parser, image preprocessing
add_library(maavo_qwen4_chat STATIC src/models/qwen4/chat_format.cpp src/models/qwen4/reply_parser.cpp)
target_link_libraries(maavo_qwen4_chat PUBLIC maavo_server maavo_qwen4_ref maavo_qwen4_text)

add_executable(maavo-ref src/models/qwen4/tools/ref/main.cpp src/models/qwen4/tools/ref/mtp_study.cpp src/models/qwen4/tools/ref/dflash_study.cpp)
target_link_libraries(maavo-ref PRIVATE maavo_qwen4_ref)
add_executable(maavo-headscreen-dump src/models/qwen4/tools/headscreen/dump.cpp)   # M7.15 study
target_link_libraries(maavo-headscreen-dump PRIVATE maavo_qwen4_ref)
add_executable(maavo-vision src/models/qwen4/tools/vision/main.cpp)   # M11.1: CPU reference of the vision encoder
target_link_libraries(maavo-vision PRIVATE maavo_qwen4_ref)

# maavo-server: --fake works everywhere, --model needs the GPU build. The release and the installer know this program by its name.
add_executable(maavo-server src/models/qwen4/main.cpp)
target_link_libraries(maavo-server PRIVATE maavo_qwen4_chat)
add_executable(maavo-image src/models/qwen4/tools/image/main.cpp)   # M11.3a: the server's image decoder and resizer on files
target_link_libraries(maavo-image PRIVATE maavo_qwen4_chat)

if(MSVC)
    target_compile_options(maavo_qwen4_text PRIVATE /W4 /utf-8 /Zc:__cplusplus /EHsc)
    target_compile_options(maavo_qwen4_ref PRIVATE /W4 /utf-8 /Zc:__cplusplus /EHsc)
else()
    target_compile_options(maavo_qwen4_ref PRIVATE -O3)
    if(MAAVO_REF_MARCH)
        target_compile_options(maavo_qwen4_ref PRIVATE -march=${MAAVO_REF_MARCH})
    endif()
    foreach(tgt maavo_qwen4_text maavo_qwen4_ref maavo_qwen4_chat maavo-ref maavo-vision maavo-server maavo-image)
        target_compile_options(${tgt} PRIVATE -Wall -Wextra -Wpedantic)
    endforeach()
endif()

target_sources(maavo_tests PRIVATE
    tests/test_file_variant.cpp
    tests/test_ref_ops.cpp
    tests/test_ref_modules.cpp
    tests/test_ref_config.cpp
    tests/test_vision.cpp)
target_link_libraries(maavo_tests PRIVATE maavo_qwen4_chat)

if(MAAVO_GPU)
    set(MAAVO_QWEN4_KERNELS decode_persistent decode_window decode_window_spec decode_window_spec_shell decode_window_hcf decode_window_spec_shell_hcf decode_window_img_hcf decode_window_spec_shell_img_hcf decode_window_ms_shell_hcf decode_window_ms decode_mtp decode_mtp_smp moe_gemv decode_window_iq3 ops decode_window_var decode_window_spec_var decode_window_ms_var decode_mtp_q8 engram_var phase_bench prefill_gemm prefill_ops round_ops draft_rows vision_ops decode_window_img decode_window_spec_img decode_window_var_img decode_window_spec_var_img decode_mtp_img decode_mtp_q8_img prefill_image)
    maavo_add_kernels(DIR src/models/qwen4/kernels NAMES ${MAAVO_QWEN4_KERNELS}
        INCLUDED decode_window.hip decode_window_phase.inc decode_window_spec.hip decode_window_spec_shell.hip decode_window_ms.hip decode_window_img.hip decode_window_spec_img.hip decode_mtp.hip prefill_ops.hip)
    maavo_kernel_set(qwen4 ${MAAVO_QWEN4_KERNELS} ${MAAVO_GEMV_KERNELS} cache_ops sampler bench_kernels)

    add_library(maavo_qwen4_engine STATIC
        src/models/qwen4/engine/engine.cpp
        src/models/qwen4/engine/spec.cpp
        src/models/qwen4/engine/expert_cache.cpp
        src/models/qwen4/engine/prefill.cpp
        src/models/qwen4/engine/vision_gpu.cpp
        src/models/qwen4/engine/moe.cpp)
    target_link_libraries(maavo_qwen4_engine PUBLIC maavo_gpu maavo_kernels_qwen4 maavo_qwen4_ref maavo_formats)
    target_compile_options(maavo_qwen4_engine PRIVATE -O2 -Wall -Wextra -Wno-unused-parameter)

    add_library(maavo_qwen4_server STATIC src/models/qwen4/server/engine_backend.cpp src/models/qwen4/server/scheduler.cpp)
    target_link_libraries(maavo_qwen4_server PUBLIC maavo_qwen4_chat maavo_qwen4_engine)
    target_compile_options(maavo_qwen4_server PRIVATE -Wall -Wextra -Wno-unused-parameter)
    target_link_libraries(maavo-server PRIVATE maavo_qwen4_server)
    target_compile_definitions(maavo-server PRIVATE MAAVO_SERVER_WITH_ENGINE)

    add_subdirectory(bench/kernels)
    add_executable(maavo-run src/models/qwen4/tools/run/main.cpp)
    target_link_libraries(maavo-run PRIVATE maavo_qwen4_engine maavo_tokenizer)
    add_executable(maavo-long src/models/qwen4/tools/long/main.cpp)   # M7.1: long-context / prefix-cache measurements
    target_link_libraries(maavo-long PRIVATE maavo_qwen4_engine maavo_tokenizer)
    add_executable(maavo-vision-gpu src/models/qwen4/tools/vision/gpu_main.cpp)   # M11.2: the vision encoder on the GPU, standalone
    target_link_libraries(maavo-vision-gpu PRIVATE maavo_qwen4_engine)
    add_executable(maavo-image-parity src/models/qwen4/tools/vision/parity_main.cpp)   # M11.3b: prompts with images, GPU engine against the CPU reference
    target_link_libraries(maavo-image-parity PRIVATE maavo_qwen4_engine maavo_tokenizer)
    foreach(tgt maavo-run maavo-long maavo-vision-gpu maavo-image-parity)
        target_compile_options(${tgt} PRIVATE -O2 -Wall -Wextra)
    endforeach()
    add_executable(maavo-mtp-readback EXCLUDE_FROM_ALL bench/mtp_study/readback.cpp)
    target_link_libraries(maavo-mtp-readback PRIVATE maavo_qwen4_engine maavo_tokenizer)
    add_executable(maavo-window-replay EXCLUDE_FROM_ALL bench/mtp_study/window_replay.cpp)
    target_link_libraries(maavo-window-replay PRIVATE maavo_qwen4_engine maavo_tokenizer)
    add_executable(maavo-round-replay EXCLUDE_FROM_ALL bench/mtp_study/round_replay.cpp)   # task V2: paired A/B of sampled decode rounds at 20K-40K
    target_link_libraries(maavo-round-replay PRIVATE maavo_qwen4_engine maavo_tokenizer)

    # GPU tests of the shared kernels (gemv, sampler, vmm) and of this engine
    add_executable(maavo_gpu_tests
        tests/test_main_gpu.cpp
        tests/test_gpu_gemv.cpp
        tests/test_gpu_moe.cpp
        tests/test_gpu_ops.cpp
        tests/test_gpu_forward.cpp
        tests/test_gpu_persistent.cpp
        tests/test_gpu_window.cpp
        tests/test_gpu_window_ms.cpp
        tests/test_gpu_spec.cpp
        tests/test_gpu_cache.cpp
        tests/test_gpu_vmm.cpp
        tests/test_gpu_prefill.cpp
        tests/test_gpu_vision.cpp
        tests/test_gpu_variant.cpp
        tests/test_gpu_backend.cpp         # M5.5: EngineBackend (prefill cancellation)
        tests/test_gpu_scheduler.cpp       # M10.4: the concurrent scheduler (exactness against agents served alone)
        tests/test_gpu_images.cpp          # M11.3b: images in the engine and in EngineBackend
        tests/test_gpu_sampling.cpp
        tests/test_gpu_spec_sampling.cpp)
    target_link_libraries(maavo_gpu_tests PRIVATE maavo_qwen4_server maavo_qwen4_engine maavo_tokenizer)
    target_compile_options(maavo_gpu_tests PRIVATE -Wall -Wextra -Wpedantic -O2)
    # One ctest entry per area. A leading ^ in the filter means a prefix match (M7.5), so that an area does not also run the tests whose names merely contain its prefix.
    # Each skips with a reason when no free gfx1101 is present.
    set(_areas gemv:gemv_ moe:moe_ ops:ops_ forward:forward_ persistent:persistent_ window:window_ spec:spec_ cache:cache_ prefill:prefill_ vision:vision_ variant:variant_
               backend:backend_ scheduler:sched_ gated_sessions:gated_sessions_ images:image_ sampling:smpgpu_ spec_sampling:specsmp_)
    foreach(area ${_areas})
        string(REPLACE ":" ";" area "${area}")
        list(GET area 0 _name)
        list(GET area 1 _prefix)
        add_test(NAME gpu_${_name} COMMAND maavo_gpu_tests ^${_prefix}
                 WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
        set_tests_properties(gpu_${_name} PROPERTIES SKIP_REGULAR_EXPRESSION "SKIPPED:" RUN_SERIAL TRUE)
    endforeach()
    # V1: the scheduler with the confidence gate; MAAVO_SPEC_GATE is read once per process
    set_tests_properties(gpu_gated_sessions PROPERTIES ENVIRONMENT "MAAVO_SPEC_GATE=1")
    # Full tier, production configuration (task M7.13): 1000 runs per set and the production MTP draft head of 32768 rows. The quick tier does not run this entry;
    # its one specsmp subtest (specsmp_window_rows_follow_the_model) keeps the test's own defaults, 500 and 8192 rows (tests/test_gpu_spec_sampling.cpp).
    set_tests_properties(gpu_spec_sampling PROPERTIES ENVIRONMENT "MAAVO_SPECSMP_N=1000;MAAVO_SPECSMP_VOCAB=32768")
endif()
