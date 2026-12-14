#pragma once
// Minimal unit-test framework: registry + CHECK macros, no dependencies.
// Platform-independent code.
#include <cstdio>
#include <ctime>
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

// M7.5: `filter` is a comma-separated list of name patterns: a substring of the name, or, with a leading '^', a prefix. The tests of the first item run first (in registration order), then those of the second that did not run yet, and so on:
// the list is also the order of a run, so a curated list can group the subtests that share an engine (tests/gpu_pool.h). Every test prints its wall time.
inline std::vector<const TestCase*> select(const char* filter) {
    std::vector<const TestCase*> out;
    auto have = [&](const TestCase* t) { for (const TestCase* o : out) if (o == t) return true; return false; };
    if (!filter || !*filter) { for (const TestCase& t : registry()) out.push_back(&t); return out; }
    const std::string f = filter;
    for (std::size_t p0 = 0; p0 <= f.size();) {
        const std::size_t p1 = f.find(',', p0);
        const std::string item = f.substr(p0, p1 == std::string::npos ? std::string::npos : p1 - p0);
        if (!item.empty())
            for (const TestCase& t : registry())
                if ((item[0] == '^' ? t.name.compare(0, item.size() - 1, item, 1, std::string::npos) == 0 : t.name.find(item) != std::string::npos) && !have(&t)) out.push_back(&t);
        if (p1 == std::string::npos) break;
        p0 = p1 + 1;
    }
    return out;
}

inline int run_all(const char* filter) {
    int failed = 0, ran = 0;
    // wall clock through timespec_get: <chrono> cannot be included after the HIP headers in some translation units (they define __noinline__)
    auto now = [] { std::timespec ts{}; std::timespec_get(&ts, TIME_UTC); return static_cast<double>(ts.tv_sec) + 1e-9 * static_cast<double>(ts.tv_nsec); };
    const double t_all = now();
    auto since = [&](double t) { return now() - t; };
    for (const TestCase* tp : select(filter)) {
        const TestCase& t = *tp;
        ++ran;
        const double t0 = now();
        try {
            t.fn();
            std::printf("[ ok ] %s (%.1f s)\n", t.name.c_str(), since(t0));
        } catch (const std::exception& e) {
            ++failed;
            std::printf("[FAIL] %s (%.1f s)\n       %s\n", t.name.c_str(), since(t0), e.what());
        } catch (...) {
            ++failed;
            std::printf("[FAIL] %s (%.1f s)\n       non-standard exception\n", t.name.c_str(), since(t0));
        }
        std::fflush(stdout);
    }
    std::printf("%d ran, %d failed, %.1f s\n", ran, failed, since(t_all));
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
