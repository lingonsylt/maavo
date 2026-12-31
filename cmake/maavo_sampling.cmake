# Token sampling and exact speculative sampling (task M5.3). Included from the top-level CMakeLists.txt after maavo_tests.
#   src/core/sampling.{h,cpp}  parameters, RNG, CPU reference of the distribution and of the rejection round (no GPU)
#   src/gpu/sampler.{h,cpp}    host side of kernels/hip/sampler.hip (cmake/maavo_gpu.cmake)
target_sources(maavo_core PRIVATE src/core/sampling.cpp)
target_sources(maavo_tests PRIVATE tests/test_sampling.cpp tests/test_copy_draft.cpp)
add_test(NAME sampling_cpu COMMAND maavo_tests samp_
         WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
