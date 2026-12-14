// Task 2: persistent kernel stub with device-wide barriers.
#include "common.h"

namespace {
const int PH = 400;  // phases per "decode step"

// Host replica of the stub's per-phase computation.
std::vector<unsigned> expected_data(unsigned Wg, int nphases, const std::vector<unsigned>& init) {
    std::vector<unsigned> a = init, b(init.size());
    for (int p = 0; p < nphases; ++p) {
        for (unsigned w = 0; w < Wg; ++w) {
            unsigned nbw = (w + 1) % Wg;
            for (unsigned t = 0; t < 256; ++t) b[w * 256 + t] = a[nbw * 256 + t] * 1664525u + 1013904223u + (unsigned)p;
        }
        std::swap(a, b);
    }
    return a;
}

struct PersistCfg {
    unsigned W;
    int barmode, sleepmode, work, phases;
};

struct Buffers {
    unsigned *ctrl, *a, *b, *err;  // err in pinned host memory (host abort flag)
    unsigned long long* times;
    unsigned maxW;
};

// Launch + watchdog wait. Returns false on deadlock/timeout. `ms_event` = launch to end via hipEvents.
bool run_persist(Ctx& c, hipFunction_t f, const PersistCfg& cfg, Buffers& B, hipStream_t s, EvPair& ev, double& ev_us,
                 double& dev_us, double& chrono_us, std::string& why) {
    std::vector<unsigned> init(cfg.W * 256);
    for (size_t i = 0; i < init.size(); ++i) init[i] = (unsigned)(i * 2654435761u + 12345u);
    HC(hipMemcpy(B.a, init.data(), init.size() * 4, hipMemcpyHostToDevice));
    HC(hipMemcpy(B.b, init.data(), init.size() * 4, hipMemcpyHostToDevice));
    HC(hipMemset(B.ctrl, 0, 128 * 4 + 64 * 4 * B.maxW));
    HC(hipMemset(B.times, 0, 16));
    B.err[0] = 0;
    B.err[1] = 0;
    __sync_synchronize();
    dsync();
    unsigned* ctrl = B.ctrl; unsigned *ba = B.a, *bb = B.b;
    int np = cfg.phases, sm = cfg.sleepmode, bm = cfg.barmode, wk = cfg.work;
    unsigned* err = B.err;
    unsigned long long* times = B.times;
    void* args[] = {&ctrl, &ba, &bb, &np, &sm, &bm, &wk, &err, &times};
    double t0 = now_us();
    ev.start(s);
    launch(f, cfg.W, 256, s, args);
    ev.stop(s);
    // watchdog: poll event completion up to 20 s
    bool done = false;
    double deadline = t0 + 20e6;
    while (now_us() < deadline) {
        if (hipEventQuery(ev.b) == hipSuccess) { done = true; break; }
    }
    chrono_us = now_us() - t0;
    if (!done) {
        // ask the kernel to abort (it checks err[1] every 1024 spins), wait a bit more
        __atomic_store_n(&B.err[1], 1u, __ATOMIC_SEQ_CST);
        double d2 = now_us() + 5e6;
        while (now_us() < d2 && hipEventQuery(ev.b) != hipSuccess) {}
        why = "deadlock/timeout after 20 s";
        if (hipEventQuery(ev.b) != hipSuccess) why += "; kernel did NOT respond to abort flag (GPU may be hung)";
        else why += "; kernel aborted via host flag";
        HC(hipStreamSynchronize(s));
        return false;
    }
    HC(hipStreamSynchronize(s));
    ev_us = ev.ms() * 1000.0;
    unsigned long long tt[2];
    HC(hipMemcpy(tt, B.times, 16, hipMemcpyDeviceToHost));
    dev_us = (double)(tt[1] - tt[0]) / (c.wall_khz / 1000.0);  // ticks / (ticks per us)
    if (__atomic_load_n(&B.err[0], __ATOMIC_SEQ_CST)) {
        why = "spin limit hit (err flag set)";
        return false;
    }
    return true;
}
}  // namespace

void section_persist(Ctx& c) {
    const int W = c.opt.warmup, R = c.opt.runs;
    hipFunction_t f = c.fn("k_persist");
    hipStream_t s;
    HC(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
    EvPair ev;
    const unsigned maxW = 240;
    Buffers B;
    B.maxW = maxW;
    HC(hipMalloc(&B.ctrl, 128 * 4 + 64 * 4 * maxW));
    HC(hipMalloc(&B.a, maxW * 256 * 4));
    HC(hipMalloc(&B.b, maxW * 256 * 4));
    HC(hipMalloc(&B.times, 16));
    HC(hipHostMalloc(&B.err, 64, hipHostMallocCoherent));

    for (unsigned Wg : {60u, 120u, 240u}) {
        int occ = 0;
        HC(hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(&occ, f, 256, 0));
        std::string occ_note = "occupancy (max active 256-thread WGs per multiprocessor (WGP)) = " + std::to_string(occ) + " -> capacity " +
                               std::to_string(occ * 30) + " WGs on 30 WGPs (hipDeviceProp multiProcessorCount=30; 60 CUs)";
        for (int barmode : {0, 1}) {
            for (int sleepmode : {0, 1}) {
                std::string cfgname = "W=" + std::to_string(Wg) + " bar=" + (barmode == 0 ? "atomic-counter+gen" : "per-WG-flags+leader") +
                                      " sleep=" + (sleepmode == 0 ? "none" : "s_sleep(1)");
                bool failed = false;
                std::string why;
                // 400 phases, no work: barrier cost
                // 400 phases, with work: one "decode step" stub
                // 20000 phases, no work: steady per-barrier cost
                struct Variant { int phases, work; const char* tag; };
                for (Variant v : {Variant{PH, 1, "400 phases + dependent work"}, Variant{PH, 0, "400 phases, barrier only"},
                                  Variant{20000, 0, "20000 phases, barrier only"}}) {
                    if (failed) break;
                    std::vector<double> ev_v, dev_v, chr_v;
                    PersistCfg cfg{Wg, barmode, sleepmode, v.work, v.phases};
                    int nrun = (v.phases > 1000 && c.opt.quick) ? 5 : R;
                    for (int i = 0; i < W + nrun; ++i) {
                        double e = 0, d = 0, ch = 0;
                        if (!run_persist(c, f, cfg, B, s, ev, e, d, ch, why)) { failed = true; break; }
                        if (v.work) {
                            // verify the dependent computation
                            std::vector<unsigned> init(Wg * 256), got(Wg * 256);
                            for (size_t k = 0; k < init.size(); ++k) init[k] = (unsigned)(k * 2654435761u + 12345u);
                            auto exp = expected_data(Wg, cfg.phases, init);
                            HC(hipMemcpy(got.data(), (cfg.phases & 1) ? B.b : B.a, got.size() * 4, hipMemcpyDeviceToHost));
                            if (got != exp) { failed = true; why = "RESULT MISMATCH (barrier broken or visibility bug)"; break; }
                        }
                        if (i >= W) { ev_v.push_back(e); dev_v.push_back(d); chr_v.push_back(ch); }
                    }
                    std::string name = cfgname + ", " + v.tag;
                    if (failed) {
                        c.unavailable("2", name, why);
                        continue;
                    }
                    std::string note = occ_note + "; 256 thr/WG; kernel launched with hipModuleLaunchKernel; " +
                                       (v.work ? "result verified against host replica each run" : "no data work");
                    c.add(make_rec("2", name + " [launch+kernel, hipEvent]", "us/launch", "hipEvent", ev_v, W, note));
                    c.add(make_rec("2", name + " [in-kernel loop, device]", "us/launch", "device wall_clock64 (WG0 thread0, loop start to end)", dev_v, W, note));
                    std::vector<double> per;
                    for (double d : dev_v) per.push_back(d / v.phases);
                    c.add(make_rec("2", name + " [per barrier, in-kernel]", "us/barrier", "device wall_clock64 / phases", per, W, note));
                }
            }
        }
    }

    // Cooperative launch with grid sync.
    {
        int coopAttr = 0;
        hipError_t e = hipDeviceGetAttribute(&coopAttr, hipDeviceAttributeCooperativeLaunch, 0);
        if (e != hipSuccess || !coopAttr) {
            c.unavailable("2c", "hipModuleLaunchCooperativeKernel grid sync",
                          std::string("hipDeviceAttributeCooperativeLaunch = ") + std::to_string(coopAttr) + " (" + hipGetErrorString(e) + ")");
        } else {
            hipFunction_t fc = c.fn("k_coop");
            for (unsigned Wg : {60u, 120u, 240u}) {
                for (int work : {1}) {
                    bool failed = false;
                    std::string why;
                    struct V { int phases; };
                    for (V v : {V{PH}, V{20000}}) {
                        std::vector<double> ev_v, dev_v;
                        std::vector<unsigned> init(Wg * 256);
                        for (size_t k = 0; k < init.size(); ++k) init[k] = (unsigned)(k * 2654435761u + 12345u);
                        auto exp = (v.phases == PH) ? expected_data(Wg, v.phases, init) : std::vector<unsigned>();
                        int nrun = (v.phases > 1000 && c.opt.quick) ? 5 : R;
                        for (int i = 0; i < W + nrun && !failed; ++i) {
                            HC(hipMemcpy(B.a, init.data(), init.size() * 4, hipMemcpyHostToDevice));
                            HC(hipMemcpy(B.b, init.data(), init.size() * 4, hipMemcpyHostToDevice));
                            HC(hipMemset(B.times, 0, 16));
                            dsync();
                            unsigned *ba = B.a, *bb = B.b;
                            int np = v.phases, wk = work;
                            unsigned long long* times = B.times;
                            void* args[] = {&ba, &bb, &np, &wk, &times};
                            double t0 = now_us();
                            ev.start(s);
                            hipError_t le = hipModuleLaunchCooperativeKernel(fc, Wg, 1, 1, 256, 1, 1, 0, s, args);
                            if (le != hipSuccess) { failed = true; why = std::string("launch failed: ") + hipGetErrorString(le); break; }
                            ev.stop(s);
                            bool done = false;
                            while (now_us() < t0 + 20e6) { if (hipEventQuery(ev.b) == hipSuccess) { done = true; break; } }
                            if (!done) { failed = true; why = "timeout >20 s (possible hang; the GPU may need a reset)"; break; }
                            HC(hipStreamSynchronize(s));
                            unsigned long long tt[2];
                            HC(hipMemcpy(tt, B.times, 16, hipMemcpyDeviceToHost));
                            if (!exp.empty()) {
                                std::vector<unsigned> got(Wg * 256);
                                HC(hipMemcpy(got.data(), (v.phases & 1) ? B.b : B.a, got.size() * 4, hipMemcpyDeviceToHost));
                                if (got != exp) { failed = true; why = "RESULT MISMATCH"; break; }
                            }
                            if (i >= W) {
                                ev_v.push_back(ev.ms() * 1000.0);
                                dev_v.push_back((double)(tt[1] - tt[0]) / (c.wall_khz / 1000.0));
                            }
                        }
                        std::string name = "cooperative grid.sync() W=" + std::to_string(Wg) + ", " + std::to_string(v.phases) + " phases + dependent work";
                        if (failed) { c.unavailable("2c", name, why); break; }
                        c.add(make_rec("2c", name + " [launch+kernel, hipEvent]", "us/launch", "hipEvent", ev_v, W, "hipModuleLaunchCooperativeKernel"));
                        c.add(make_rec("2c", name + " [in-kernel loop, device]", "us/launch", "device wall_clock64", dev_v, W, "hipModuleLaunchCooperativeKernel"));
                        std::vector<double> per;
                        for (double d : dev_v) per.push_back(d / v.phases);
                        c.add(make_rec("2c", name + " [per barrier, in-kernel]", "us/barrier", "device wall_clock64 / phases", per, W, "hipModuleLaunchCooperativeKernel"));
                    }
                }
            }
        }
    }
    hipFree(B.ctrl); hipFree(B.a); hipFree(B.b); hipFree(B.times); hipHostFree(B.err);
    hipStreamDestroy(s);
}
