// Unit tests for the HIP runtime-loading failure paths. These run on any
// machine: no HIP library is required, the loaders are injected fakes.
// Verifies that a missing HIP runtime is reported as "unavailable", never a
// crash.
#include <string>
#include <vector>

#include "core/hip_runtime.h"
#include "test_framework.h"

using namespace maavo;

namespace {

int g_fake_library = 0;
int g_fake_symbol = 0;

void* fake_load(const char* name) {
    // Only the expected library name yields a fake handle.
    if (std::string(name) == "libamdhip64") return &g_fake_library;
    return nullptr;
}

void* fake_symbol_count_only(void* lib, const char* name) {
    if (lib != &g_fake_library) return nullptr;
    if (std::string(name) == "hipGetDeviceCount") return &g_fake_symbol;
    return nullptr;
}

void* fake_symbol_all(void* lib, const char*) {
    if (lib != &g_fake_library) return nullptr;
    return &g_fake_symbol;
}

void* null_load(const char*) { return nullptr; }

void* null_symbol(void*, const char*) { return nullptr; }

} // namespace

MAAVO_TEST(hip_load_without_platform_loader) {
    HipFunctions fns;
    std::string error;
    std::vector<std::string> missing;
    CHECK(!hip_load(nullptr, nullptr, fns, error, missing));
    CHECK(error.find("HIP runtime not found") != std::string::npos);
}

MAAVO_TEST(hip_load_library_missing) {
    HipFunctions fns;
    std::string error;
    std::vector<std::string> missing;
    CHECK(!hip_load(null_load, null_symbol, fns, error, missing));
    CHECK(error.find("HIP runtime not found") != std::string::npos);
}

MAAVO_TEST(hip_load_without_required_symbol) {
    // Library "loads" but even hipGetDeviceCount is absent -> unavailable.
    HipFunctions fns;
    std::string error;
    std::vector<std::string> missing;
    CHECK(!hip_load(fake_load, null_symbol, fns, error, missing));
    CHECK(error.find("hipGetDeviceCount") != std::string::npos);
}

MAAVO_TEST(hip_load_reports_missing_optional_symbols) {
    HipFunctions fns;
    std::string error;
    std::vector<std::string> missing;
    CHECK(hip_load(fake_load, fake_symbol_count_only, fns, error, missing));
    CHECK(error.empty());
    CHECK(fns.hipGetDeviceCount != nullptr);
    CHECK_EQ(missing.size(), (std::size_t)22);   // 19 + hipHostRegister, hipHostUnregister, hipGetErrorString
    bool has_memcpy = false, has_version = false;
    for (const std::string& m : missing) {
        if (m == "hipMemcpy") has_memcpy = true;
        if (m == "hipRuntimeGetVersion") has_version = true;
    }
    CHECK(has_memcpy);
    CHECK(has_version);
}

MAAVO_TEST(hip_load_all_symbols) {
    HipFunctions fns;
    std::string error;
    std::vector<std::string> missing;
    CHECK(hip_load(fake_load, fake_symbol_all, fns, error, missing));
    CHECK(missing.empty());
    CHECK(fns.hipMemcpy != nullptr);
    CHECK(fns.hipEventElapsedTime != nullptr);
}

MAAVO_TEST(hip_error_names) {
    CHECK_EQ(std::string(hip_error_name(0)), std::string("hipSuccess"));
    CHECK_EQ(std::string(hip_error_name(2)), std::string("hipErrorOutOfMemory"));
    CHECK_EQ(std::string(hip_error_name(999)), std::string("hipErrorUnknown"));
    CHECK_EQ(std::string(hip_error_name(12345)), std::string("hipErrorUnknownCode"));
}