// Unit tests for the pure planning logic of the memory probes (task 0.2d
// items 7, 8, 9) and the shared statistics helper (item 6). The HIP and
// memory calls themselves are NOT run here.
#include <cmath>
#include <string>
#include <vector>

#include "core/hip_runtime.h"
#include "core/probe_logic.h"
#include "core/stats.h"
#include "test_framework.h"

using namespace maavo;

MAAVO_TEST(stats_summarize_all_fields) {
    std::vector<double> v;
    for (int i = 1; i <= 100; ++i) v.push_back((double)i);
    const Summary s = summarize(v);
    CHECK_EQ(s.n, (std::size_t)100);
    CHECK_EQ(s.min, 1.0);
    CHECK_EQ(s.max, 100.0);
    CHECK(std::fabs(s.median - 50.5) < 1e-12);
    CHECK(std::fabs(s.p90 - 90.1) < 1e-9);      // rank 0.9*99 = 89.1 -> 90.1
    CHECK(std::fabs(s.p99 - 99.01) < 1e-9);
    CHECK(std::fabs(s.mean - 50.5) < 1e-12);
    // Unsorted input and a single value.
    const Summary one = summarize({7.0});
    CHECK_EQ(one.n, (std::size_t)1);
    CHECK(one.min == 7.0 && one.median == 7.0 && one.p90 == 7.0 && one.p99 == 7.0
          && one.max == 7.0 && one.mean == 7.0);
    const Summary un = summarize({3.0, 1.0, 2.0});
    CHECK(un.min == 1.0 && un.median == 2.0 && un.max == 3.0);
    // Empty: n == 0, NaN statistics.
    const Summary e = summarize({});
    CHECK_EQ(e.n, (std::size_t)0);
    CHECK(std::isnan(e.median) && std::isnan(e.p99) && std::isnan(e.mean));
    CHECK_EQ(format_summary(e, "GB/s", 2), std::string("n=0 (no samples)"));
    const std::string f = format_summary(summarize({1.0, 2.0, 3.0}), "us", 1);
    CHECK(f.find("n=3") == 0);
    CHECK(f.find("p50=2.0") != std::string::npos);
    CHECK(f.find("p99=") != std::string::npos);
    CHECK(f.find(" us") != std::string::npos);
}

MAAVO_TEST(pin_probe_step_sequence) {
    const std::vector<std::size_t> s = pin_probe_steps();
    CHECK_EQ(s.front(), kMiB);
    CHECK_EQ(s[1], 2 * kMiB);                       // doubling
    CHECK_EQ(s[10], kGiB);                          // 1,2,4,...,1024 MiB = 11 steps
    CHECK_EQ(s[11], 2 * kGiB);                      // then +1 GiB
    CHECK_EQ(s[12], 3 * kGiB);
    CHECK_EQ(s.back(), 20 * kGiB);
    CHECK_EQ(s.size(), (std::size_t)(11 + 19));     // 2..20 GiB
    for (std::size_t i = 1; i < s.size(); ++i) CHECK(s[i] > s[i - 1]);
}

MAAVO_TEST(pin_probe_floor_rule) {
    const long long gib = (long long)kGiB;
    CHECK(!pin_probe_would_breach_floor(kGiB, 10 * gib));        // 9 GiB left
    CHECK(!pin_probe_would_breach_floor(kGiB, 4 * gib));         // exactly 3 GiB left
    CHECK(pin_probe_would_breach_floor(2 * kGiB, 4 * gib));      // 2 GiB left
    CHECK(pin_probe_would_breach_floor(kMiB, -1));               // unknown: stop
    CHECK(pin_probe_would_breach_floor(kMiB, 3 * gib - 1));
}

MAAVO_TEST(pin_probe_stops_on_first_failure) {
    // Fake machine: mlock-like limit of 8 MiB, plenty of RAM.
    std::vector<std::size_t> tried;
    auto attempt = [&](std::size_t bytes, std::string& err, double& ms) {
        tried.push_back(bytes);
        ms = 0.5;
        if (bytes > 8 * kMiB) { err = "mlock failed: Cannot allocate memory"; return false; }
        return true;
    };
    PinProbeResult r = run_pin_probe(pin_probe_steps(), []() { return 20ll * (long long)kGiB; }, attempt);
    CHECK_EQ(r.steps.size(), (std::size_t)5);       // 1,2,4,8 ok, 16 fails
    CHECK_EQ(tried.size(), (std::size_t)5);
    CHECK_EQ(r.max_ok_bytes, 8 * kMiB);
    CHECK_EQ(r.first_failed_bytes, 16 * kMiB);
    CHECK(r.steps[0].ok && r.steps[3].ok && !r.steps[4].ok);
    CHECK(r.steps[4].error.find("Cannot allocate memory") != std::string::npos);
    CHECK(r.steps[0].ms == 0.5);                    // time recorded per step
    CHECK(r.stop_reason.find("first failure at 16 MiB") == 0);
}

MAAVO_TEST(pin_probe_stops_before_available_memory_floor) {
    // 7 GiB available: steps up to 4 GiB are fine (3 GiB left), 5 GiB is not.
    long long avail = 7ll * (long long)kGiB;
    std::vector<std::size_t> tried;
    auto attempt = [&](std::size_t bytes, std::string&, double& ms) {
        tried.push_back(bytes);
        ms = 1.0;
        return true;
    };
    PinProbeResult r = run_pin_probe(pin_probe_steps(), [&]() { return avail; }, attempt);
    CHECK_EQ(r.max_ok_bytes, 4 * kGiB);
    CHECK_EQ(tried.back(), 4 * kGiB);
    CHECK_EQ(r.first_failed_bytes, (std::size_t)0);
    CHECK(r.stop_reason.find("stopped before the step") == 0);
    CHECK(r.stop_reason.find("5120 MiB") != std::string::npos);
    // Unknown availability stops immediately without attempting anything.
    tried.clear();
    PinProbeResult none = run_pin_probe(pin_probe_steps(), []() { return -1ll; }, attempt);
    CHECK(tried.empty());
    CHECK(none.steps.empty());
    CHECK(none.stop_reason.find("could not be read") != std::string::npos);
}

MAAVO_TEST(transfer_sweep_sizes_and_rates) {
    const std::vector<std::size_t> s = transfer_sizes();
    CHECK_EQ(s.size(), (std::size_t)5);
    CHECK_EQ(s[0], (std::size_t)4096);
    CHECK_EQ(s[1], (std::size_t)65536);
    CHECK_EQ(s[2], (std::size_t)1782579);           // the expert size
    CHECK_EQ(s[3], 16 * kMiB);
    CHECK_EQ(s[4], 256 * kMiB);
    CHECK(kTransferRuns >= 20 && kTransferWarmups == 3);
    CHECK(std::fabs(gbps_from_us(1000000000, 1e6) - 1.0) < 1e-12);   // 1e9 B in 1 s
    CHECK_EQ(gbps_from_us(100, 0.0), 0.0);
}

MAAVO_TEST(ram_bandwidth_sizing_and_threads) {
    // Plenty of memory: at least 1 GiB, whole pages per thread.
    const std::size_t big = ram_bw_buffer_bytes(20ll * (long long)kGiB, 12);
    CHECK(big >= kGiB);
    CHECK(big % (4096 * 12) == 0);
    // A quarter of MemAvailable when that is smaller (7 GiB -> 1.75 GiB > 1 GiB: still 1 GiB).
    CHECK(ram_bw_buffer_bytes(7ll * (long long)kGiB, 12) < kGiB + 4096ull * 12);
    // 2 GiB available -> 512 MiB.
    const std::size_t small = ram_bw_buffer_bytes(2ll * (long long)kGiB, 12);
    CHECK(small <= 512 * kMiB && small > 511 * kMiB);
    CHECK_EQ(ram_bw_buffer_bytes(0, 12), (std::size_t)0);
    CHECK_EQ(ram_bw_buffer_bytes(-5, 12), (std::size_t)0);
    // Thread counts 1,2,4,6,12, trimmed to the logical CPUs.
    CHECK_EQ(ram_bw_thread_counts(12).size(), (std::size_t)5);
    std::vector<std::size_t> skipped;
    const std::vector<std::size_t> t8 = ram_bw_thread_counts(8, &skipped);
    CHECK_EQ(t8.size(), (std::size_t)4);
    CHECK_EQ(t8.back(), (std::size_t)6);
    CHECK_EQ(skipped.size(), (std::size_t)1);
    CHECK_EQ(skipped[0], (std::size_t)12);
    CHECK(kRamBwMinRuns >= 5);
    CHECK(std::fabs(gbps_from_seconds(2e9, 0.5) - 4.0) < 1e-12);
}

namespace {
int g_lib = 0;
void* fake_symbol(void* lib, const char* name) {
    if (lib != &g_lib) return nullptr;
    static int sink;
    const std::string n = name;
    if (n == "hipGetDeviceCount" || n == "hipHostRegister") return &sink;
    return nullptr;
}
} // namespace

MAAVO_TEST(hip_candidate_order_and_tilde) {
    const std::vector<HipCandidate> c = build_hip_candidates(
        "/opt/x/libamdhip64.so", "~/env/lib.so", {"libamdhip64.so", "libamdhip64.so.7"},
        {"~/.unsloth/llama.cpp/build/bin/libamdhip64.so", "/abs/other.so"}, "/home/u");
    CHECK_EQ(c.size(), (std::size_t)6);
    CHECK_EQ(c[0].origin, std::string("--hip-lib"));
    CHECK(c[0].strict);
    CHECK_EQ(c[1].origin, std::string("MAAVO_HIP_LIB"));
    CHECK_EQ(c[1].path, std::string("/home/u/env/lib.so"));
    CHECK_EQ(c[2].path, std::string("libamdhip64.so"));
    CHECK(!c[2].strict);
    CHECK_EQ(c[3].path, std::string("libamdhip64.so.7"));
    CHECK_EQ(c[4].path, std::string("/home/u/.unsloth/llama.cpp/build/bin/libamdhip64.so"));
    CHECK_EQ(c[5].path, std::string("/abs/other.so"));
    // Absent explicit sources are simply not in the list.
    const std::vector<HipCandidate> d = build_hip_candidates("", "", {"a.so"}, {}, "/home/u");
    CHECK_EQ(d.size(), (std::size_t)1);
    CHECK(!d[0].strict);
}

MAAVO_TEST(hip_search_reports_every_attempt) {
    HipLibraryOps ops;
    ops.open = [](const std::string& path, std::string& err) -> void* {
        if (path == "/ok/libamdhip64.so") return &g_lib;
        err = "cannot open shared object file: No such file or directory";
        return nullptr;
    };
    ops.symbol = fake_symbol;
    ops.close = [](void*) {};
    ops.path_of = [](void*) { return std::string("/ok/libamdhip64.so.7.18"); };

    // Default names fail, the config candidate works.
    std::vector<HipCandidate> cands = {
        {"libamdhip64.so", "default name", false},
        {"libamdhip64.so.7", "default name", false},
        {"/ok/libamdhip64.so", "config/doctor.json", false}};
    HipFunctions fns;
    HipLoadReport rep;
    std::vector<std::string> missing;
    CHECK(hip_load_search(cands, ops, fns, rep, missing));
    CHECK(rep.loaded);
    CHECK_EQ(rep.attempts.size(), (std::size_t)3);
    CHECK(!rep.attempts[0].ok && !rep.attempts[1].ok && rep.attempts[2].ok);
    CHECK_EQ(rep.resolved_path, std::string("/ok/libamdhip64.so.7.18"));
    CHECK(fns.hipGetDeviceCount != nullptr);
    CHECK(fns.hipHostRegister != nullptr);          // new optional symbol resolved
    CHECK(fns.hipMalloc == nullptr);
    CHECK(rep.summary().find("earlier attempts failed") != std::string::npos);

    // A failing explicit --hip-lib stops the search (no silent substitution).
    std::vector<HipCandidate> strict = {
        {"/bad/path.so", "--hip-lib", true},
        {"/ok/libamdhip64.so", "config/doctor.json", false}};
    CHECK(!hip_load_search(strict, ops, fns, rep, missing));
    CHECK(!rep.loaded);
    CHECK_EQ(rep.attempts.size(), (std::size_t)1);
    CHECK(rep.summary().find("/bad/path.so") != std::string::npos);
    CHECK(rep.summary().find("No such file") != std::string::npos);

    // Nothing loads: every path and reason is listed.
    std::vector<HipCandidate> none = {{"a.so", "default name", false}, {"b.so", "config/doctor.json", false}};
    CHECK(!hip_load_search(none, ops, fns, rep, missing));
    CHECK(rep.summary().find("a.so") != std::string::npos);
    CHECK(rep.summary().find("b.so") != std::string::npos);
}

MAAVO_TEST(hip_version_decode_and_enums) {
    CHECK_EQ(decode_hip_version(71826473), std::string("7.18.26473"));   // test system runtime
    CHECK_EQ(decode_hip_version(71399004), std::string("7.13.99004"));   // user-level SDK
    CHECK_EQ(decode_hip_version(-1), std::string());
    // Values read from the 7.13 SDK header (hipDeviceAttribute_t).
    CHECK_EQ(hip::ATTR_MULTIPROCESSOR_COUNT, 63);
    CHECK_EQ(hip::ATTR_CLOCK_RATE_KHZ, 5);
    CHECK_EQ(std::string(hip_error_name(100)), std::string("hipErrorNoDevice"));
    CHECK_EQ(std::string(hip_error_name(712)), std::string("hipErrorHostMemoryAlreadyRegistered"));
}
