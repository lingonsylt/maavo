# Token sampling and exact speculative sampling (task M5.3). Included from the top-level CMakeLists.txt after the server (needs maavo_tests, and with the
# GPU build maavo_engine and maavo_gpu_tests).
#   src/core/sampling.{h,cpp}   parameters, RNG, CPU reference of the distribution and of the rejection round (no GPU)
#   src/engine/sampler.{h,cpp}  host side of kernels/hip/sampler.hip (kernel list: cmake/maavo_gpu.cmake)
target_sources(maavo_core PRIVATE src/core/sampling.cpp)
target_sources(maavo_tests PRIVATE tests/test_sampling.cpp tests/test_copy_draft.cpp)
add_test(NAME sampling_cpu COMMAND maavo_tests samp_
         WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
if(MAAVO_GPU)
    target_sources(maavo_engine PRIVATE src/engine/sampler.cpp)
    target_sources(maavo_gpu_tests PRIVATE tests/test_gpu_sampling.cpp)
    add_test(NAME gpu_sampling COMMAND maavo_gpu_tests ^smpgpu_
             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    target_sources(maavo_gpu_tests PRIVATE tests/test_gpu_spec_sampling.cpp)
    add_test(NAME gpu_spec_sampling COMMAND maavo_gpu_tests ^specsmp_
             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    set_tests_properties(gpu_spec_sampling PROPERTIES SKIP_REGULAR_EXPRESSION "SKIPPED:" RUN_SERIAL TRUE)
    # Full tier, production configuration (task M7.13): 1000 runs per set and the production MTP draft head of 32768 rows. The quick tier does not run this entry;
    # its one specsmp subtest (specsmp_window_rows_follow_the_model) keeps the test's own defaults, 500 and 8192 rows (tests/test_gpu_spec_sampling.cpp).
    set_tests_properties(gpu_spec_sampling PROPERTIES ENVIRONMENT "MAAVO_SPECSMP_N=1000;MAAVO_SPECSMP_VOCAB=32768")
    set_tests_properties(gpu_sampling PROPERTIES SKIP_REGULAR_EXPRESSION "SKIPPED:" RUN_SERIAL TRUE)
endif()
