// Task 3: CPU <-> GPU signalling through host memory (system-scope atomics).
#include <pthread.h>
#include <sched.h>

#include <atomic>
#include <thread>

#include "common.h"

namespace {
struct HostMem {
    std::string name;
    void* host = nullptr;   // pointer used by the host thread
    void* dev = nullptr;    // pointer passed to the kernel
    std::function<void()> release;
    bool ok = false;
    std::string why;
};

HostMem make_mem(const std::string& kind, size_t bytes) {
    HostMem m;
    m.name = kind;
    if (kind == "hipHostMalloc(default flags=0)" || kind == "hipHostMalloc(hipHostMallocCoherent)" ||
        kind == "hipHostMalloc(hipHostMallocNonCoherent)") {
        unsigned flags = 0;
        if (kind.find("NonCoherent") != std::string::npos) flags = hipHostMallocNonCoherent;
        else if (kind.find("Coherent") != std::string::npos) flags = hipHostMallocCoherent;
        void* p = nullptr;
        hipError_t e = hipHostMalloc(&p, bytes, flags);
        if (e != hipSuccess) { m.why = hipGetErrorString(e); return m; }
        void* d = nullptr;
        e = hipHostGetDevicePointer(&d, p, 0);
        if (e != hipSuccess) { m.why = std::string("hipHostGetDevicePointer: ") + hipGetErrorString(e); hipHostFree(p); return m; }
        m.host = p; m.dev = d; m.ok = true;
        m.release = [p]() { hipHostFree(p); };
    } else {  // hipHostRegister'd malloc memory
        void* p = std::aligned_alloc(4096, bytes);
        std::memset(p, 0, bytes);
        hipError_t e = hipHostRegister(p, bytes, hipHostRegisterMapped);
        if (e != hipSuccess) { m.why = hipGetErrorString(e); std::free(p); return m; }
        void* d = nullptr;
        e = hipHostGetDevicePointer(&d, p, 0);
        if (e != hipSuccess) { m.why = std::string("hipHostGetDevicePointer: ") + hipGetErrorString(e); hipHostUnregister(p); std::free(p); return m; }
        m.host = p; m.dev = d; m.ok = true;
        m.release = [p]() { hipHostUnregister(p); std::free(p); };
    }
    return m;
}

void pin_to(int core) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(core, &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}
}  // namespace

void section_signal(Ctx& c) {
    const int W = c.opt.warmup, R = c.opt.runs;
    const int ITERS = c.opt.quick ? 500 : 2000;
    hipFunction_t fpp = c.fn("k_pingpong");
    hipFunction_t fsc = c.fn("k_syscost");
    hipStream_t s;
    HC(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
    double ticks_per_us = c.wall_khz / 1000.0;
    unsigned long long* d_rtt = nullptr;
    HC(hipMalloc(&d_rtt, sizeof(unsigned long long) * ITERS));
    unsigned* d_err = nullptr;
    HC(hipHostMalloc(&d_err, 64, hipHostMallocCoherent));
    unsigned long long* d_out = nullptr;
    HC(hipMalloc(&d_out, 64));

    const char* kinds[] = {"hipHostMalloc(default flags=0)", "hipHostMalloc(hipHostMallocCoherent)",
                           "hipHostMalloc(hipHostMallocNonCoherent)", "malloc+hipHostRegister(Mapped)"};
    for (const char* kind : kinds) {
        HostMem m = make_mem(kind, 8192);
        if (!m.ok) { c.unavailable("3", std::string("ping-pong ") + kind, m.why); continue; }
        auto* A = reinterpret_cast<unsigned*>(m.host);               // GPU -> host
        auto* Bf = reinterpret_cast<unsigned*>((char*)m.host + 1024); // host -> GPU
        unsigned* dA = reinterpret_cast<unsigned*>(m.dev);
        unsigned* dB = reinterpret_cast<unsigned*>((char*)m.dev + 1024);

        std::vector<double> pooled_rtt, run_med, pooled_oneway, pooled_turn;
        bool failed = false;
        std::string why;
        for (int run = 0; run < W + R && !failed; ++run) {
            __atomic_store_n(A, 0u, __ATOMIC_SEQ_CST);
            __atomic_store_n(Bf, 0u, __ATOMIC_SEQ_CST);
            d_err[0] = 0;
            std::vector<double> turn(ITERS, 0.0);
            std::atomic<bool> host_timeout{false};
            std::thread th([&]() {
                pin_to(c.opt.pin_core);
                for (int i = 1; i <= ITERS; ++i) {
                    double t_start = now_us();
                    double limit = (i == 1) ? 5e6 : 2e6;
                    unsigned v;
                    while ((v = __atomic_load_n(A, __ATOMIC_ACQUIRE)) != (unsigned)i) {
                        if (now_us() - t_start > limit) {
                            host_timeout = true;
                            __atomic_store_n(Bf, 0xFFFFFFFFu, __ATOMIC_RELEASE);
                            return;
                        }
                    }
                    double t_seen = now_us();
                    __atomic_store_n(Bf, (unsigned)i, __ATOMIC_RELEASE);
                    turn[i - 1] = now_us() - t_seen;
                }
            });
            int it = ITERS;
            void* args[] = {&dA, &dB, &it, &d_rtt, &d_err};
            // note: the kernel takes (A, B, iters, rtt, err); host region offsets passed as device pointers
            launch(fpp, 1, 32, s, args);
            // wait with timeout (the kernel and the host thread both have their own guards)
            double t0 = now_us();
            bool done = false;
            while (now_us() - t0 < 60e6) {
                if (hipStreamQuery(s) == hipSuccess) { done = true; break; }
            }
            th.join();
            if (!done) { failed = true; why = "GPU kernel did not finish within 60 s (possible hang)"; break; }
            HC(hipStreamSynchronize(s));
            if (host_timeout || d_err[0]) {
                failed = true;
                why = host_timeout ? "host never saw GPU write within 2 s (flag not visible to the CPU)"
                                   : (d_err[0] == 2 ? "GPU aborted on host timeout" : "GPU spin limit: never saw host reply");
                break;
            }
            if (run >= W) {
                std::vector<unsigned long long> t(ITERS);
                HC(hipMemcpy(t.data(), d_rtt, sizeof(unsigned long long) * ITERS, hipMemcpyDeviceToHost));
                std::vector<double> rt(ITERS);
                for (int i = 0; i < ITERS; ++i) {
                    rt[i] = (double)t[i] / ticks_per_us;
                    pooled_rtt.push_back(rt[i]);
                    pooled_turn.push_back(turn[i]);
                    pooled_oneway.push_back((rt[i] - turn[i]) / 2.0);
                }
                run_med.push_back(percentile(rt, 0.5));
            }
        }
        std::string nm = std::string("ping-pong ") + kind;
        if (failed) { c.unavailable("3", nm, why); }
        else {
            std::string note = "1 GPU thread (system-scope release store + acquire load) <-> pinned host thread on core " +
                               std::to_string(c.opt.pin_core) + "; " + std::to_string(ITERS) + " round trips per run; GPU wall_clock64 resolution " +
                               std::to_string(1000.0 / ticks_per_us) + " ns";
            c.add(make_rec("3", nm + " round trip (all iterations pooled)", "us", "device wall_clock64 (GPU store to GPU sees reply)", pooled_rtt, W, note));
            c.add(make_rec("3", nm + " round trip (per-run median)", "us", "device wall_clock64", run_med, W, note));
            c.add(make_rec("3", nm + " host turnaround (sees flag to reply issued)", "us", "chrono (steady_clock; includes ~2 clock reads of overhead)", pooled_turn, W, note));
            c.add(make_rec("3", nm + " one-way visibility estimate (RTT-turnaround)/2", "us", "derived; ASSUMES symmetric directions (not independently measured)", pooled_oneway, W, note));
        }

        // GPU-side cost of system-scope load/store on this memory (single thread).
        if (!failed) {
            std::vector<double> ld_v, st_v;
            int iters = c.opt.quick ? 2000 : 20000;
            for (int run = 0; run < W + R; ++run) {
                unsigned* dH = dA;
                void* args[] = {&dH, &iters, &d_out};
                launch(fsc, 1, 32, s, args);
                HC(hipStreamSynchronize(s));
                unsigned long long o[3];
                HC(hipMemcpy(o, d_out, 24, hipMemcpyDeviceToHost));
                if (run >= W) { ld_v.push_back((double)o[0] / ticks_per_us / iters); st_v.push_back((double)o[1] / ticks_per_us / iters); }
            }
            std::string note = "single GPU thread, " + std::to_string(iters) + " back-to-back ops per run; value = loop/iters";
            c.add(make_rec("3", nm + " GPU system-scope acquire load of host memory", "us/load", "device wall_clock64", ld_v, W, note));
            c.add(make_rec("3", nm + " GPU system-scope release store to host memory", "us/store", "device wall_clock64", st_v, W, note));
        }
        m.release();
    }
    hipFree(d_rtt);
    hipFree(d_out);
    hipHostFree(d_err);
    hipStreamDestroy(s);
}
