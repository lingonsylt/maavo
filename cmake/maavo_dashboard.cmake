# maavo-dashboard (task M13): the web page with the server's numbers and their history. CPU only, no GPU headers. Needs SQLite's development files;
# without them it is left out with a message and everything else builds as before. Included after cmake/maavo_server.cmake.
find_package(SQLite3 QUIET)
if(NOT SQLite3_FOUND)
    message(STATUS "maavo-dashboard: unavailable: SQLite3 development files not found")
    return()
endif()
# CMake 4.3 renamed the target
set(MAAVO_SQLITE SQLite::SQLite3)
if(TARGET SQLite3::SQLite3)
    set(MAAVO_SQLITE SQLite3::SQLite3)
endif()
set(MAAVO_WEB_CPP ${CMAKE_CURRENT_BINARY_DIR}/generated/web_assets.cpp)
file(GLOB MAAVO_WEB_FILES CONFIGURE_DEPENDS dashboard/web/*)
add_custom_command(OUTPUT ${MAAVO_WEB_CPP}
    COMMAND ${CMAKE_COMMAND} -DDIR=${CMAKE_CURRENT_SOURCE_DIR}/dashboard/web -DOUT=${MAAVO_WEB_CPP} -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_web.cmake
    DEPENDS ${MAAVO_WEB_FILES} cmake/embed_web.cmake VERBATIM)
add_library(maavo_dashboard STATIC
    src/dashboard/http_client.cpp
    src/dashboard/sensors.cpp
    src/dashboard/store.cpp
    src/dashboard/log_import.cpp
    src/dashboard/collector.cpp
    src/dashboard/control.cpp
    src/dashboard/mcp.cpp
    src/dashboard/app.cpp
    ${MAAVO_WEB_CPP}
)
target_link_libraries(maavo_dashboard PUBLIC maavo_server ${MAAVO_SQLITE})
add_executable(maavo-dashboard src/tools/dashboard/main.cpp)
target_link_libraries(maavo-dashboard PRIVATE maavo_dashboard)
if(NOT MSVC)
    target_compile_options(maavo_dashboard PRIVATE -Wall -Wextra -Wpedantic)
    target_compile_options(maavo-dashboard PRIVATE -Wall -Wextra -Wpedantic)
endif()
target_sources(maavo_tests PRIVATE tests/test_dashboard.cpp)
target_link_libraries(maavo_tests PRIVATE maavo_dashboard)
add_test(NAME dashboard COMMAND maavo_tests dash_ WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
