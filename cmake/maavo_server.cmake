# HTTP inference server (task M9.1): library, tool and tests. Included from the top-level CMakeLists.txt after maavo_tests exists.
#   maavo_server        API layer, HTTP/1.1 server, fake backend, output parsing. CPU only, no GPU headers.
# The server programs belong to the engines (src/models/<name>/engine.cmake).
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
    src/server/metrics.cpp
)
target_include_directories(maavo_server PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_include_directories(maavo_server SYSTEM PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
target_link_libraries(maavo_server PUBLIC maavo_tokenizer maavo_platform maavo_core maavo_qwen4_ref)   # maavo_qwen4_ref: the image preprocessing (models/qwen4/ref/vision.h)
find_package(Threads REQUIRED)
target_link_libraries(maavo_server PUBLIC Threads::Threads)
# M13.1: the commit this build comes from ("-dirty" with local changes), refreshed at every build, so that the request history can tell builds apart.
set(MAAVO_BUILD_ID_CPP ${CMAKE_CURRENT_BINARY_DIR}/generated/build_id.cpp)
add_custom_target(maavo_build_id BYPRODUCTS ${MAAVO_BUILD_ID_CPP}
    COMMAND ${CMAKE_COMMAND} -DOUT=${MAAVO_BUILD_ID_CPP} -DSRC=${CMAKE_CURRENT_SOURCE_DIR} -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/build_id.cmake VERBATIM)
target_sources(maavo_server PRIVATE ${MAAVO_BUILD_ID_CPP})
add_dependencies(maavo_server maavo_build_id)

if(NOT MSVC)
    target_compile_options(maavo_server PRIVATE -Wall -Wextra -Wpedantic)
endif()

target_sources(maavo_tests PRIVATE tests/test_server.cpp tests/test_server_images.cpp)
target_link_libraries(maavo_tests PRIVATE maavo_server)
add_test(NAME server_api COMMAND maavo_tests srv_
         WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
