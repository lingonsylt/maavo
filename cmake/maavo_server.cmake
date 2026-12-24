# HTTP inference server (task M9.1): library, tool and tests. Included from the top-level CMakeLists.txt after maavo_tests exists.
#   maavo_server        API layer, HTTP/1.1 server, fake backend, output parsing. CPU only, no GPU headers.
#   maavo-server        the tool; --fake works everywhere, --model needs the GPU build (MAAVO_GPU).
# The socket layer is part of the platform library (src/platform/{linux,windows}/*_platform_net.cpp, D11).
if(WIN32)
    target_sources(maavo_platform PRIVATE src/platform/windows/windows_platform_net.cpp)
else()
    target_sources(maavo_platform PRIVATE src/platform/linux/linux_platform_net.cpp)
endif()

add_library(maavo_server STATIC
    src/server/backend.cpp
    src/server/fake_backend.cpp
    src/server/output_parser.cpp
    src/server/http.cpp
    src/server/api.cpp
    src/server/image_input.cpp
    src/server/stb_image.cpp
    src/server/prefix_plan.cpp
    src/server/metrics.cpp
)
target_include_directories(maavo_server PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_include_directories(maavo_server SYSTEM PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
target_link_libraries(maavo_server PUBLIC maavo_tokenizer maavo_platform maavo_core maavo_ref)   # maavo_ref: the image preprocessing (cpu/ref/vision.h)
find_package(Threads REQUIRED)
target_link_libraries(maavo_server PUBLIC Threads::Threads)
# M13.1: the commit this build comes from ("-dirty" with local changes), refreshed at every build, so that the request history can tell builds apart.
set(MAAVO_BUILD_ID_CPP ${CMAKE_CURRENT_BINARY_DIR}/generated/build_id.cpp)
add_custom_target(maavo_build_id BYPRODUCTS ${MAAVO_BUILD_ID_CPP}
    COMMAND ${CMAKE_COMMAND} -DOUT=${MAAVO_BUILD_ID_CPP} -DSRC=${CMAKE_CURRENT_SOURCE_DIR} -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/build_id.cmake VERBATIM)
target_sources(maavo_server PRIVATE ${MAAVO_BUILD_ID_CPP})
add_dependencies(maavo_server maavo_build_id)

add_executable(maavo-server src/tools/server/main.cpp)
target_link_libraries(maavo-server PRIVATE maavo_server)
add_executable(maavo-image src/tools/image/main.cpp)   # M11.3a: the server's image decoder and resizer on files
target_link_libraries(maavo-image PRIVATE maavo_server)

if(MAAVO_GPU)
    add_library(maavo_server_engine STATIC src/server/engine_backend.cpp src/server/scheduler.cpp)
    target_link_libraries(maavo_server_engine PUBLIC maavo_server maavo_engine)
    target_link_libraries(maavo-server PRIVATE maavo_server_engine)
    target_compile_definitions(maavo-server PRIVATE MAAVO_SERVER_WITH_ENGINE)
    # M5.5: EngineBackend GPU test (prefill cancellation)
    target_sources(maavo_gpu_tests PRIVATE tests/test_gpu_backend.cpp)
    # M10.4: the concurrent scheduler (exactness against agents served alone)
    target_sources(maavo_gpu_tests PRIVATE tests/test_gpu_scheduler.cpp)
    target_link_libraries(maavo_gpu_tests PRIVATE maavo_server_engine)
    add_test(NAME gpu_backend COMMAND maavo_gpu_tests ^backend_
             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    set_tests_properties(gpu_backend PROPERTIES SKIP_REGULAR_EXPRESSION "SKIPPED:" RUN_SERIAL TRUE)
    add_test(NAME gpu_scheduler COMMAND maavo_gpu_tests ^sched_
             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    set_tests_properties(gpu_scheduler PROPERTIES SKIP_REGULAR_EXPRESSION "SKIPPED:" RUN_SERIAL TRUE)
    # V1: the scheduler with the confidence gate; MAAVO_SPEC_GATE is read once per process
    add_test(NAME gpu_gated_sessions COMMAND maavo_gpu_tests ^gated_sessions_
             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    set_tests_properties(gpu_gated_sessions PROPERTIES SKIP_REGULAR_EXPRESSION "SKIPPED:" RUN_SERIAL TRUE ENVIRONMENT "MAAVO_SPEC_GATE=1")
    # M11.3b: images in the engine and in EngineBackend
    target_sources(maavo_gpu_tests PRIVATE tests/test_gpu_images.cpp)
    add_test(NAME gpu_images COMMAND maavo_gpu_tests ^image_
             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    set_tests_properties(gpu_images PROPERTIES SKIP_REGULAR_EXPRESSION "SKIPPED:" RUN_SERIAL TRUE)
endif()

if(NOT MSVC)
    foreach(tgt maavo_server maavo-server maavo-image)
        target_compile_options(${tgt} PRIVATE -Wall -Wextra -Wpedantic)
    endforeach()
    if(MAAVO_GPU)
        target_compile_options(maavo_server_engine PRIVATE -Wall -Wextra -Wno-unused-parameter)
    endif()
endif()

target_sources(maavo_tests PRIVATE tests/test_server.cpp tests/test_server_images.cpp)
target_link_libraries(maavo_tests PRIVATE maavo_server)
add_test(NAME server_api COMMAND maavo_tests srv_
         WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
