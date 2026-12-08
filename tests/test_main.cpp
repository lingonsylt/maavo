// maavo_tests entry point. Modes:
//   maavo_tests [name-filter]                     run registered unit tests
//   maavo_tests --validate-schema-doctor <doc> <schema>
//     runs doctor --dry-run into a temp file and validates the JSON output
//     against the committed schema (subset validator in test_schema.cpp).
#include <cstdio>
#include <string>

#include "platform/platform.h"
#include "test_framework.h"

using namespace maavo;

// Implemented in test_schema.cpp.
namespace maavo_tests {
bool validate_document_against_schema(const std::string& json_text,
                                      const std::string& schema_text,
                                      std::string& error);
}

int main(int argc, char** argv) {
    if (argc >= 2 && std::string(argv[1]) == "--validate-schema-doctor") {
        if (argc != 4) {
            std::fprintf(stderr,
                "usage: maavo_tests --validate-schema-doctor <doctor> <schema>\n");
            return 2;
        }
        const std::string doctor = argv[2];
        platform::TextRead sr = platform::read_file_text(argv[3]);
        if (!sr.ok) {
            std::fprintf(stderr, "cannot read schema %s: %s\n",
                         argv[3], sr.error.c_str());
            return 2;
        }
        const std::string out = platform::temp_dir() + "/maavo_schema_check.json";
        platform::CommandResult r =
            platform::run_command(doctor, {"--dry-run", "--quiet", "--json", out});
        if (!r.ok) {
            std::fprintf(stderr, "doctor --dry-run failed (exit %d): %s\n%s\n",
                         r.exit_code, r.error.c_str(), r.output.c_str());
            return 2;
        }
        platform::TextRead jr = platform::read_file_text(out);
        if (!jr.ok) {
            std::fprintf(stderr, "doctor produced no readable output: %s\n",
                         jr.error.c_str());
            return 2;
        }
        std::string error;
        if (!maavo_tests::validate_document_against_schema(jr.text, sr.text, error)) {
            std::fprintf(stderr, "schema validation FAILED: %s\n", error.c_str());
            std::string del_err;
            platform::delete_file(out, del_err);
            return 1;
        }
        std::string del_err;
        platform::delete_file(out, del_err);
        std::printf("doctor --dry-run output validates against the schema\n");
        return 0;
    }
    const char* filter = (argc >= 2) ? argv[1] : nullptr;
    return mft::run_all(filter);
}