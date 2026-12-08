// Unit tests for the output-filename rules. Pure, platform-independent code.
#include <string>

#include "core/profile_id.h"
#include "test_framework.h"

using namespace maavo;

MAAVO_TEST(filename_clean) {
    CHECK_EQ(build_output_filename("abc123", "20240201T000000Z", "clean", false, ".json"),
             std::string("doctor_abc123_20240201T000000Z.json"));
}

MAAVO_TEST(filename_non_target_only) {
    CHECK_EQ(build_output_filename("abc123", "20240201T000000Z", "clean", true, ".json"),
             std::string("doctor_abc123_20240201T000000Z_NONTARGET.json"));
}

MAAVO_TEST(filename_contaminated) {
    CHECK_EQ(build_output_filename("abc123", "20240201T000000Z", "contaminated", false, ".json"),
             std::string("doctor_abc123_20240201T000000Z_CONTAMINATED.json"));
    CHECK_EQ(build_output_filename("abc123", "20240201T000000Z", "contaminated", true, ".json"),
             std::string("doctor_abc123_20240201T000000Z_CONTAMINATED_NONTARGET.json"));
}

MAAVO_TEST(filename_unknown) {
    CHECK_EQ(build_output_filename("abc123", "20240201T000000Z", "unknown", false, ".json"),
             std::string("doctor_abc123_20240201T000000Z_UNKNOWN.json"));
    CHECK_EQ(build_output_filename("abc123", "20240201T000000Z", "unknown", true, ".json"),
             std::string("doctor_abc123_20240201T000000Z_UNKNOWN_NONTARGET.json"));
}

MAAVO_TEST(filename_unexpected_quality_treated_as_unknown) {
    CHECK_EQ(build_output_filename("id", "20240201T000000Z", "", false, ".json"),
             std::string("doctor_id_20240201T000000Z_UNKNOWN.json"));
    CHECK_EQ(build_output_filename("id", "20240201T000000Z", "CLEAN", false, ".json"),
             std::string("doctor_id_20240201T000000Z_UNKNOWN.json"));
}

MAAVO_TEST(filename_extension_rules) {
    CHECK_EQ(build_output_filename("id", "ts", "clean", false, ""),
             std::string("doctor_id_ts.json"));
    CHECK_EQ(build_output_filename("id", "ts", "clean", false, ".txt"),
             std::string("doctor_id_ts.txt"));
}