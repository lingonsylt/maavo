# The Gemma 4 26B-A4B engine. Correct, not optimised: docs/RUNBOOK_new_model.md, step 2. Included from the top-level CMakeLists.txt.
add_library(maavo_gemma4_text STATIC
    src/models/gemma4/config.cpp
    src/models/gemma4/tokenizer.cpp
    src/models/gemma4/chat_format.cpp)
target_link_libraries(maavo_gemma4_text PUBLIC maavo_server)
if(NOT MSVC)
    target_compile_options(maavo_gemma4_text PRIVATE -Wall -Wextra -Wpedantic)
endif()
target_sources(maavo_tests PRIVATE tests/test_gemma4.cpp)
target_link_libraries(maavo_tests PRIVATE maavo_gemma4_text)

if(MAAVO_GPU)
    maavo_add_kernels(DIR src/models/gemma4/kernels NAMES gemma4_ops)
    maavo_kernel_set(gemma4 gemma4_ops)
    add_library(maavo_gemma4_engine STATIC src/models/gemma4/engine.cpp src/models/gemma4/backend.cpp)
    target_link_libraries(maavo_gemma4_engine PUBLIC maavo_gpu maavo_kernels_gemma4 maavo_gemma4_text)
    add_executable(maavo-server-gemma4 src/models/gemma4/main.cpp)
    target_link_libraries(maavo-server-gemma4 PRIVATE maavo_gemma4_engine)
    add_executable(maavo-gemma4-check src/models/gemma4/tools/check.cpp)
    target_link_libraries(maavo-gemma4-check PRIVATE maavo_gemma4_engine maavo_ref)
    add_executable(maavo_gemma4_gpu_tests tests/test_gpu_gemma4.cpp)
    target_link_libraries(maavo_gemma4_gpu_tests PRIVATE maavo_gemma4_engine)
    add_test(NAME gpu_gemma4 COMMAND maavo_gemma4_gpu_tests WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    set_tests_properties(gpu_gemma4 PROPERTIES SKIP_REGULAR_EXPRESSION "SKIPPED:" RUN_SERIAL TRUE LABELS "full")
    foreach(tgt maavo_gemma4_engine maavo-server-gemma4 maavo-gemma4-check maavo_gemma4_gpu_tests)
        target_compile_options(${tgt} PRIVATE -O2 -Wall -Wextra)
    endforeach()
endif()
