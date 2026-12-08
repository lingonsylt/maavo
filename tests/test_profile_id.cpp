// Unit tests for the machine-profile id and UTC timestamp helpers.
// Pure, platform-independent code.
#include <string>

#include "core/profile_id.h"
#include "test_framework.h"

using namespace maavo;

MAAVO_TEST(fnv1a_known_vectors) {
    CHECK_EQ(fnv1a_64_hex(""), std::string("cbf29ce484222325"));
    CHECK_EQ(fnv1a_64_hex("a"), std::string("af63dc4c8601ec8c"));
    CHECK_EQ(fnv1a_64_hex("foobar"), std::string("85944171f73967e8"));
}

MAAVO_TEST(profile_id_is_pipe_joined_hash) {
    CHECK_EQ(build_profile_id("CPU-A", "GPU-B", "OS-C"),
             fnv1a_64_hex("CPU-A|GPU-B|OS-C"));
    CHECK_EQ(build_profile_id("", "", ""), fnv1a_64_hex("||"));
    // Hostname-independence: same hardware description -> same id.
    CHECK_EQ(build_profile_id("Ryzen 7 7600X", "RX 7800 XT", "CachyOS"),
             build_profile_id("Ryzen 7 7600X", "RX 7800 XT", "CachyOS"));
    // Different OS -> different id.
    CHECK(build_profile_id("Ryzen 7 7600X", "RX 7800 XT", "CachyOS")
          != build_profile_id("Ryzen 7 7600X", "RX 7800 XT", "Windows 11"));
}

MAAVO_TEST(utc_timestamp_known_values) {
    CHECK_EQ(utc_timestamp_from_epoch(0), std::string("19700101T000000Z"));
    CHECK_EQ(utc_timestamp_from_epoch(1706745600), std::string("20240201T000000Z"));
    CHECK_EQ(utc_timestamp_from_epoch(1706749261), std::string("20240201T010101Z"));
    CHECK_EQ(utc_timestamp_from_epoch(951782400), std::string("20000229T000000Z"));
    CHECK_EQ(utc_timestamp_from_epoch(86399), std::string("19700101T235959Z"));
    CHECK_EQ(utc_timestamp_from_epoch(86400), std::string("19700102T000000Z"));
}