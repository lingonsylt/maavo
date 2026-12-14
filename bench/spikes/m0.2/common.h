// M0.2 spike: shared host helpers (stats, JSON records, HIP wrappers, timers).
#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

// HIP headers define __noinline__ as a macro, which breaks libstdc++ <format>; include them after the C++ headers.
#include <thread>
#include <hip/hip_runtime_api.h>

#define HC(call)                                                                                    \
    do {                                                                                            \
        hipError_t e_ = (call);                                                                     \
        if (e_ != hipSuccess) {                                                                     \
            std::fprintf(stderr, "HIP error %s (%d) at %s:%d: %s\n", hipGetErrorString(e_), (int)e_, __FILE__, \
                         __LINE__, #call);                                                          \
            std::exit(2);                                                                           \
        }                                                                                           \
    } while (0)

inline double now_us() {
    using namespace std::chrono;
    return duration<double, std::micro>(steady_clock::now().time_since_epoch()).count();
}

struct Stats {
    size_t n = 0;
    double median = 0, p10 = 0, p90 = 0, min = 0, max = 0;
};

// Linear-interpolation percentile (type 7) on a sorted copy.
inline double percentile(std::vector<double> v, double q) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    double pos = q * (double)(v.size() - 1);
    size_t lo = (size_t)std::floor(pos);
    size_t hi = std::min(lo + 1, v.size() - 1);
    return v[lo] + (v[hi] - v[lo]) * (pos - (double)lo);
}

inline Stats stats_of(const std::vector<double>& v) {
    Stats s;
    s.n = v.size();
    if (v.empty()) return s;
    s.median = percentile(v, 0.5);
    s.p10 = percentile(v, 0.1);
    s.p90 = percentile(v, 0.9);
    s.min = *std::min_element(v.begin(), v.end());
    s.max = *std::max_element(v.begin(), v.end());
    return s;
}

// One reported number (a statistic set over n runs).
struct Rec {
    std::string section;   // e.g. "1a"
    std::string name;      // metric name
    std::string unit;      // e.g. "us/launch"
    std::string timer;     // "hipEvent", "chrono", "device wall_clock64", ...
    Stats st;
    int warmup = 0;
    std::string note;      // configuration / caveats, free text (no quotes needed escaped; escaped on output)
    std::string status = "ok";  // "ok" or "unavailable: <reason>"
};

struct Opts {
    int warmup = 3;
    int runs = 20;
    int pin_core = 3;        // core for host polling threads
    std::string outdir = "bench/results/m0.2";
    bool quick = false;      // smoke test: fewer runs
    std::string sections = "1,2,3,4,5,6,7";
    std::string kernels_co = "kernels.co";
    std::string hsa_co = "hsa_kernels.co";
    std::string card = "/sys/class/drm/card1/device";
};

struct Ctx {
    Opts opt;
    hipModule_t mod = nullptr;
    std::vector<Rec> recs;
    double wall_khz = 100000;  // device wall_clock64 rate
    hipFunction_t fn(const char* name) {
        hipFunction_t f = nullptr;
        hipError_t e = hipModuleGetFunction(&f, mod, name);
        if (e != hipSuccess) {
            std::fprintf(stderr, "kernel %s not found: %s\n", name, hipGetErrorString(e));
            std::exit(2);
        }
        return f;
    }
    void add(Rec r) {
        std::printf("[%s] %-62s %s n=%zu median=%.4g p10=%.4g p90=%.4g min=%.4g %s [%s]%s\n", r.section.c_str(),
                    r.name.c_str(), r.status == "ok" ? "" : "UNAVAILABLE", r.st.n, r.st.median, r.st.p10, r.st.p90,
                    r.st.min, r.unit.c_str(), r.timer.c_str(), r.status == "ok" ? "" : (" " + r.status).c_str());
        std::fflush(stdout);
        recs.push_back(std::move(r));
    }
    void unavailable(const std::string& sec, const std::string& name, const std::string& reason) {
        Rec r;
        r.section = sec;
        r.name = name;
        r.status = "unavailable: " + reason;
        add(r);
    }
};

// Runs fn() `warmup` times (discarded) then `runs` times, collecting the returned value.
inline std::vector<double> run_n(int warmup, int runs, const std::function<double()>& fn) {
    for (int i = 0; i < warmup; ++i) fn();
    std::vector<double> v;
    v.reserve(runs);
    for (int i = 0; i < runs; ++i) v.push_back(fn());
    return v;
}

inline Rec make_rec(const std::string& sec, const std::string& name, const std::string& unit,
                    const std::string& timer, const std::vector<double>& v, int warmup, const std::string& note = "") {
    Rec r;
    r.section = sec;
    r.name = name;
    r.unit = unit;
    r.timer = timer;
    r.st = stats_of(v);
    r.warmup = warmup;
    r.note = note;
    return r;
}

struct EvPair {
    hipEvent_t a, b;
    EvPair() {
        HC(hipEventCreate(&a));
        HC(hipEventCreate(&b));
    }
    ~EvPair() {
        (void)hipEventDestroy(a);
        (void)hipEventDestroy(b);
    }
    void start(hipStream_t s) { HC(hipEventRecord(a, s)); }
    void stop(hipStream_t s) { HC(hipEventRecord(b, s)); }
    // milliseconds between the events (stream must have completed)
    double ms() {
        float f = 0;
        HC(hipEventElapsedTime(&f, a, b));
        return f;
    }
};

// Setup copies/memsets go through the legacy null stream, which a non-blocking stream does not wait for.
inline void dsync() { HC(hipDeviceSynchronize()); }

// Launch helpers
inline void launch(hipFunction_t f, unsigned gx, unsigned bx, hipStream_t s, void** args, unsigned lds = 0) {
    HC(hipModuleLaunchKernel(f, gx, 1, 1, bx, 1, 1, lds, s, args, nullptr));
}

std::string env_snapshot_json(const Opts& o);  // sysfs snapshot (power, clocks), defined in main.cpp
void section_launch(Ctx&);   // task 1
void section_persist(Ctx&);  // task 2
void section_signal(Ctx&);   // task 3
void section_bw(Ctx&);       // task 4
void section_zerocopy(Ctx&); // task 5
void section_overlap(Ctx&);  // task 6
void section_hsa(Ctx&);      // task 7
