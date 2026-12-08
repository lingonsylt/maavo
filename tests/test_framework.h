#pragma once
// Minimal unit-test framework: registry + CHECK macros, no dependencies.
// Platform-independent code.
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace mft {

struct TestCase {
    std::string name;
    void (*fn)();
};

inline std::vector<TestCase>& registry() {
    static std::vector<TestCase> r;
    return r;
}

struct Registrar {
    Registrar(const char* name, void (*fn)()) { registry().push_back({name, fn}); }
};

struct CheckFailure : std::runtime_error {
    using std::runtime_error::runtime_error;
};

inline int run_all(const char* filter) {
    int failed = 0, ran = 0;
    for (const TestCase& t : registry()) {
        if (filter && *filter && t.name.find(filter) == std::string::npos) continue;
        ++ran;
        try {
            t.fn();
            std::printf("[ ok ] %s\n", t.name.c_str());
        } catch (const std::exception& e) {
            ++failed;
            std::printf("[FAIL] %s\n       %s\n", t.name.c_str(), e.what());
        } catch (...) {
            ++failed;
            std::printf("[FAIL] %s\n       non-standard exception\n", t.name.c_str());
        }
    }
    std::printf("%d ran, %d failed\n", ran, failed);
    return failed == 0 ? 0 : 1;
}

} // namespace mft

#define MAAVO_TEST(name)                                               \
    static void name();                                                \
    static ::mft::Registrar reg_##name(#name, &name);                  \
    static void name()

#define CHECK(cond)                                                    \
    do {                                                               \
        if (!(cond))                                                   \
            throw ::mft::CheckFailure(                                 \
                std::string(__FILE__) + ":" + std::to_string(__LINE__) + \
                ": CHECK(" #cond ") failed");                          \
    } while (0)

#define CHECK_EQ(a, b)                                                 \
    do {                                                               \
        auto&& _maavo_a = (a);                                        \
        auto&& _maavo_b = (b);                                        \
        if (!(_maavo_a == _maavo_b))                                  \
            throw ::mft::CheckFailure(                                \
                std::string(__FILE__) + ":" + std::to_string(__LINE__) + \
                ": CHECK_EQ(" #a ", " #b ") values differ");          \
    } while (0)
