// Tasks 4, 5, 6: VRAM bandwidth roofline, zero-copy host reads, copy/compute overlap.
#include <thread>

#include "common.h"

namespace {
const double RATED_GBPS = 624.0;
const size_t GiB = 1ull << 30, MiB = 1ull << 20;
const size_t EXPERT_BYTES = 1782576;  // 1,782,579 rounded down to a multiple of 16 B (u32x4 granularity)

struct KCfg {
    unsigned blocks, threads;
    int U, NT;
    std::string str() const {
        return "blocks=" + std::to_string(blocks) + " threads=" + std::to_string(threads) + " U=" + std::to_string(U) +
               " nontemporal=" + std::to_string(NT);
    }
};

KCfg g_best_read{1920, 512, 4, 0};  // fallback if section 4 is skipped; replaced after tuning

std::string kname(const char* kind, int U, int NT) {
    return std::string("k_") + kind + "_u" + std::to_string(U) + "_n" + std::to_string(NT);
}

struct Rig {
    Ctx& c;
    hipStream_t s;
    EvPair ev;
    unsigned* d_sum;
    explicit Rig(Ctx& cc) : c(cc) {
        HC(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
        HC(hipMalloc(&d_sum, 64));
    }
    ~Rig() { hipFree(d_sum); hipStreamDestroy(s); }

    // read (sum) kernel: returns event ms; verifies the sum equals expect (when expect_valid).
    double read_once(const KCfg& k, const void* p, size_t bytes, unsigned passes, bool verify, unsigned expect_per_word,
                     double* chrono_us = nullptr) {
        hipFunction_t f = c.fn(kname("rd", k.U, k.NT).c_str());
        size_t n = bytes / 16;
        const void* pp = p;
        unsigned* out = d_sum;
        HC(hipMemsetAsync(d_sum, 0, 4, s));
        void* args[] = {&pp, &n, &passes, &out};
        HC(hipStreamSynchronize(s));
        double t0 = now_us();
        ev.start(s);
        launch(f, k.blocks, k.threads, s, args);
        ev.stop(s);
        HC(hipStreamSynchronize(s));
        double t1 = now_us();
        if (chrono_us) *chrono_us = t1 - t0;
        if (verify) {
            unsigned got = 0;
            HC(hipMemcpy(&got, d_sum, 4, hipMemcpyDeviceToHost));
            unsigned expect = (unsigned)((unsigned long long)(bytes / 4) * passes * expect_per_word);
            if (got != expect) {
                std::fprintf(stderr, "FAIL read verify %s: sum %u expected %u (bytes=%zu passes=%u)\n", k.str().c_str(), got, expect, bytes, passes);
                std::exit(3);
            }
        }
        return ev.ms();
    }
    // `nl` back-to-back single-pass launches (a kernel boundary between passes: no cross-pass cache
    // reuse except through whatever the whole buffer keeps resident). Returns total event ms.
    double read_multi(const KCfg& k, const void* p, size_t bytes, int nl, bool verify) {
        hipFunction_t f = c.fn(kname("rd", k.U, k.NT).c_str());
        size_t n = bytes / 16;
        const void* pp = p;
        unsigned* out = d_sum;
        unsigned passes = 1;
        HC(hipMemsetAsync(d_sum, 0, 4, s));
        void* args[] = {&pp, &n, &passes, &out};
        HC(hipStreamSynchronize(s));
        ev.start(s);
        for (int i = 0; i < nl; ++i) launch(f, k.blocks, k.threads, s, args);
        ev.stop(s);
        HC(hipStreamSynchronize(s));
        if (verify) {
            unsigned got = 0;
            HC(hipMemcpy(&got, d_sum, 4, hipMemcpyDeviceToHost));
            unsigned expect = (unsigned)((unsigned long long)(bytes / 4) * nl);
            if (got != expect) { std::fprintf(stderr, "FAIL read_multi verify: %u vs %u\n", got, expect); std::exit(3); }
        }
        return ev.ms();
    }
    double write_once(const KCfg& k, void* p, size_t bytes, unsigned val, double* chrono_us = nullptr) {
        hipFunction_t f = c.fn(kname("wr", k.U, k.NT).c_str());
        size_t n = bytes / 16;
        void* pp = p;
        void* args[] = {&pp, &n, &val};
        HC(hipStreamSynchronize(s));
        double t0 = now_us();
        ev.start(s);
        launch(f, k.blocks, k.threads, s, args);
        ev.stop(s);
        HC(hipStreamSynchronize(s));
        if (chrono_us) *chrono_us = now_us() - t0;
        return ev.ms();
    }
    double copy_once(const KCfg& k, const void* src, void* dst, size_t bytes, double* chrono_us = nullptr) {
        hipFunction_t f = c.fn(kname("cp", k.U, k.NT).c_str());
        size_t n = bytes / 16;
        const void* ps = src;
        void* pd = dst;
        void* args[] = {&ps, &pd, &n};
        HC(hipStreamSynchronize(s));
        double t0 = now_us();
        ev.start(s);
        launch(f, k.blocks, k.threads, s, args);
        ev.stop(s);
        HC(hipStreamSynchronize(s));
        if (chrono_us) *chrono_us = now_us() - t0;
        return ev.ms();
    }
};

std::vector<KCfg> sweep_space(bool small) {
    std::vector<KCfg> v;
    std::vector<unsigned> blocks = small ? std::vector<unsigned>{60, 120, 240, 480, 960, 1920}
                                         : std::vector<unsigned>{120, 240, 480, 960, 1920, 3840, 7680, 15360};
    std::vector<unsigned> thr = {256, 512, 1024};
    std::vector<int> Us = small ? std::vector<int>{2, 4, 8} : std::vector<int>{1, 2, 4, 8};
    std::vector<int> NTs = small ? std::vector<int>{0} : std::vector<int>{0, 1};
    for (unsigned b : blocks)
        for (unsigned t : thr)
            for (int u : Us)
                for (int nt : NTs) v.push_back({b, t, u, nt});
    return v;
}

// Generic tuner: time_fn(cfg) returns ms for one launch. Returns best cfg by median of `reps`.
KCfg tune(const std::vector<KCfg>& space, const std::function<double(const KCfg&)>& time_fn, int reps, double* best_ms,
          std::vector<std::pair<KCfg, double>>* all = nullptr) {
    KCfg best = space[0];
    double bm = 1e30;
    for (const KCfg& k : space) {
        time_fn(k);  // warm
        std::vector<double> v;
        for (int i = 0; i < reps; ++i) v.push_back(time_fn(k));
        double m = percentile(v, 0.5);
        if (all) all->push_back({k, m});
        if (m < bm) { bm = m; best = k; }
    }
    *best_ms = bm;
    return best;
}
}  // namespace

// ============================================================ task 4
void section_bw(Ctx& c) {
    const int W = c.opt.warmup, R = c.opt.runs;
    Rig rig(c);
    size_t freeB = 0, totB = 0;
    HC(hipMemGetInfo(&freeB, &totB));
    std::printf("hipMemGetInfo: free %zu B, total %zu B\n", freeB, totB);
    const int sweep_reps = c.opt.quick ? 2 : 5;

    std::vector<size_t> sizes = {1 * GiB, 4 * GiB, 8 * GiB};
    if (c.opt.quick) sizes = {1 * GiB};
    // ---- read and write
    for (size_t S : sizes) {
        void* buf = nullptr;
        if (hipMalloc(&buf, S) != hipSuccess) { c.unavailable("4", "read/write " + std::to_string(S >> 30) + " GiB", "hipMalloc failed"); continue; }
        std::string sz = std::to_string(S >> 30) + " GiB";
        // fill with 1 (also a write measurement; tuned below)
        {
            double bm = 0;
            KCfg bw = tune(sweep_space(false), [&](const KCfg& k) { return rig.write_once(k, buf, S, 1u); }, sweep_reps, &bm);
            std::vector<double> ev_gbps, ch_gbps;
            for (int i = 0; i < W + R; ++i) {
                double chr = 0;
                double ms = rig.write_once(bw, buf, S, 1u, &chr);
                if (i >= W) { ev_gbps.push_back((double)S / (ms * 1e-3) / 1e9); ch_gbps.push_back((double)S / (chr * 1e-6) / 1e9); }
            }
            std::string note = "best of sweep (" + std::to_string(sweep_space(false).size()) + " configs, " + std::to_string(sweep_reps) + " runs each, median): " + bw.str() + "; vs rated " + std::to_string((int)RATED_GBPS) + " GB/s";
            c.add(make_rec("4", "VRAM write " + sz, "GB/s (1e9 B/s)", "hipEvent", ev_gbps, W, note));
            c.add(make_rec("4", "VRAM write " + sz, "GB/s (1e9 B/s)", "chrono (launch to sync return)", ch_gbps, W, note));
            std::vector<double> frac;
            for (double g : ev_gbps) frac.push_back(100.0 * g / RATED_GBPS);
            c.add(make_rec("4", "VRAM write " + sz + " as % of rated 624 GB/s", "%", "hipEvent", frac, W, note));
            // verify content
            rig.read_once(g_best_read, buf, S, 1, true, 1u);
        }
        {
            double bm = 0;
            KCfg br = tune(sweep_space(false), [&](const KCfg& k) { return rig.read_once(k, buf, S, 1, false, 1u); }, sweep_reps, &bm);
            std::vector<double> ev_gbps, ch_gbps;
            for (int i = 0; i < W + R; ++i) {
                double chr = 0;
                double ms = rig.read_once(br, buf, S, 1, i == W, 1u, &chr);
                if (i >= W) { ev_gbps.push_back((double)S / (ms * 1e-3) / 1e9); ch_gbps.push_back((double)S / (chr * 1e-6) / 1e9); }
            }
            std::string note = "streaming sum-reduce, 128-bit loads, grid-stride; sum verified; best of sweep (" + std::to_string(sweep_space(false).size()) + " configs, " + std::to_string(sweep_reps) + " runs each, median): " + br.str() + "; vs rated " + std::to_string((int)RATED_GBPS) + " GB/s";
            c.add(make_rec("4", "VRAM read " + sz, "GB/s (1e9 B/s)", "hipEvent", ev_gbps, W, note));
            c.add(make_rec("4", "VRAM read " + sz, "GB/s (1e9 B/s)", "chrono (launch to sync return)", ch_gbps, W, note));
            std::vector<double> frac;
            for (double g : ev_gbps) frac.push_back(100.0 * g / RATED_GBPS);
            c.add(make_rec("4", "VRAM read " + sz + " as % of rated 624 GB/s", "%", "hipEvent", frac, W, note));
            if (S == 4 * GiB || c.opt.quick) g_best_read = br;
        }
        hipFree(buf);
    }
    // ---- copy (two buffers) and hipMemcpy D2D
    for (size_t S : {1 * GiB, 4 * GiB, 8 * GiB}) {
        std::string sz = std::to_string(S >> 30) + " GiB";
        if (c.opt.quick && S > GiB) continue;
        void *src = nullptr, *dst = nullptr;
        hipError_t e1 = hipMalloc(&src, S);
        hipError_t e2 = e1 == hipSuccess ? hipMalloc(&dst, S) : e1;
        if (e1 != hipSuccess || e2 != hipSuccess) {
            if (src) hipFree(src);
            std::string why = "2 x " + sz + " does not fit in VRAM (total " + std::to_string(totB) + " B): hipMalloc: " + hipGetErrorString(e2);
            c.unavailable("4", "copy kernel " + sz + " -> " + sz, why);
            c.unavailable("4", "hipMemcpy D2D " + sz, why);
            continue;
        }
        HC(hipMemset(dst, 0, S));
        dsync();
        rig.write_once(g_best_read, src, S, 1u);
        {
            double bm = 0;
            KCfg bc = tune(sweep_space(false), [&](const KCfg& k) { return rig.copy_once(k, src, dst, S); }, sweep_reps, &bm);
            std::vector<double> tr, rate, chr_tr;
            for (int i = 0; i < W + R; ++i) {
                double chr = 0;
                double ms = rig.copy_once(bc, src, dst, S, &chr);
                if (i >= W) { tr.push_back(2.0 * S / (ms * 1e-3) / 1e9); rate.push_back((double)S / (ms * 1e-3) / 1e9); chr_tr.push_back(2.0 * S / (chr * 1e-6) / 1e9); }
            }
            rig.read_once(g_best_read, dst, S, 1, true, 1u);  // verify the copy
            std::string note = "read S + write S; copy verified by summing dst; best of sweep: " + bc.str();
            c.add(make_rec("4", "VRAM copy kernel " + sz + " (read+write traffic)", "GB/s (1e9 B/s)", "hipEvent", tr, W, note));
            c.add(make_rec("4", "VRAM copy kernel " + sz + " (read+write traffic)", "GB/s (1e9 B/s)", "chrono (launch to sync return)", chr_tr, W, note));
            c.add(make_rec("4", "VRAM copy kernel " + sz + " (copy rate = S/t)", "GB/s (1e9 B/s)", "hipEvent", rate, W, note));
            std::vector<double> frac;
            for (double g : tr) frac.push_back(100.0 * g / RATED_GBPS);
            c.add(make_rec("4", "VRAM copy kernel " + sz + " traffic as % of rated 624 GB/s", "%", "hipEvent", frac, W, note));
        }
        {
            HC(hipMemset(dst, 0, S));
            dsync();
            std::vector<double> tr, rate, chr_tr;
            for (int i = 0; i < W + R; ++i) {
                HC(hipStreamSynchronize(rig.s));
                double t0 = now_us();
                rig.ev.start(rig.s);
                HC(hipMemcpyAsync(dst, src, S, hipMemcpyDeviceToDevice, rig.s));
                rig.ev.stop(rig.s);
                HC(hipStreamSynchronize(rig.s));
                double chr = now_us() - t0;
                double ms = rig.ev.ms();
                if (i >= W) { tr.push_back(2.0 * S / (ms * 1e-3) / 1e9); rate.push_back((double)S / (ms * 1e-3) / 1e9); chr_tr.push_back(2.0 * S / (chr * 1e-6) / 1e9); }
            }
            rig.read_once(g_best_read, dst, S, 1, true, 1u);
            std::string note = "hipMemcpyAsync D2D on one stream; content verified";
            c.add(make_rec("4", "hipMemcpy D2D " + sz + " (read+write traffic)", "GB/s (1e9 B/s)", "hipEvent", tr, W, note));
            c.add(make_rec("4", "hipMemcpy D2D " + sz + " (read+write traffic)", "GB/s (1e9 B/s)", "chrono (call to sync return)", chr_tr, W, note));
            c.add(make_rec("4", "hipMemcpy D2D " + sz + " (copy rate = S/t)", "GB/s (1e9 B/s)", "hipEvent", rate, W, note));
        }
        hipFree(src);
        hipFree(dst);
    }

    // ---- cache effects: repeated reads of a small buffer (many passes inside one kernel)
    {
        void* buf = nullptr;
        HC(hipMalloc(&buf, 512 * MiB));
        rig.write_once(g_best_read, buf, 512 * MiB, 1u);
        struct Sz { size_t bytes; const char* label; };
        std::vector<Sz> szs = {{EXPERT_BYTES, "1.7 MB (1,782,576 B)"}, {4 * MiB, "4 MiB"}, {8 * MiB, "8 MiB"}, {16 * MiB, "16 MiB"},
                               {32 * MiB, "32 MiB"}, {48 * MiB, "48 MiB"}, {64 * MiB, "64 MiB"}, {96 * MiB, "96 MiB"},
                               {128 * MiB, "128 MiB"}, {256 * MiB, "256 MiB"}, {512 * MiB, "512 MiB"}};
        if (c.opt.quick) szs = {szs[0], szs[4], szs[6], szs[8], szs[10]};
        for (const Sz& z : szs) {
            // <= 4 MiB: launch time is comparable to one pass, so repeat passes inside one kernel (rotated
            // offsets); > 4 MiB: repeat with back-to-back launches (a kernel boundary between passes).
            bool in_kernel = z.bytes <= 4 * MiB;
            unsigned passes = (unsigned)std::max<size_t>(1, (8 * GiB) / z.bytes);
            if (!in_kernel) passes = (unsigned)std::min<size_t>(passes, 512);
            double bm = 0;
            auto timef = [&](const KCfg& k) {
                return in_kernel ? rig.read_once(k, buf, z.bytes, passes, false, 1u) : rig.read_multi(k, buf, z.bytes, (int)passes, false);
            };
            KCfg bc = tune(sweep_space(true), timef, 3, &bm);
            std::vector<double> ev_gbps;
            for (int i = 0; i < W + R; ++i) {
                double ms = in_kernel ? rig.read_once(bc, buf, z.bytes, passes, i == W, 1u) : rig.read_multi(bc, buf, z.bytes, (int)passes, i == W);
                if (i >= W) ev_gbps.push_back((double)z.bytes * passes / (ms * 1e-3) / 1e9);
            }
            std::string note = (in_kernel ? std::to_string(passes) + " passes inside one kernel (rotated offsets)" : std::to_string(passes) + " back-to-back single-pass launches (includes per-launch overhead)") +
                               ", total " + std::to_string((z.bytes * passes) >> 20) + " MiB read; sum verified; best of sweep: " + bc.str();
            c.add(make_rec("4", std::string("VRAM re-read, buffer ") + z.label, "GB/s (1e9 B/s)", "hipEvent", ev_gbps, W, note));
        }
        hipFree(buf);
    }
}

// ============================================================ task 5
void section_zerocopy(Ctx& c) {
    const int W = c.opt.warmup, R = c.opt.runs;
    Rig rig(c);
    hipFunction_t fTimed = c.fn("k_rd_timed");
    hipFunction_t fEmpty = c.fn("k_empty");
    hipFunction_t fChase = c.fn("k_chase");
    double ticks_per_us = c.wall_khz / 1000.0;

    struct Mem { std::string name; void* host; void* dev; std::function<void()> rel; };
    auto make = [&](const std::string& kind, size_t bytes, Mem& m) -> std::string {
        m.name = kind;
        if (kind.rfind("hipHostMalloc", 0) == 0) {
            unsigned fl = kind.find("NonCoherent") != std::string::npos ? hipHostMallocNonCoherent : 0;
            void* p = nullptr;
            hipError_t e = hipHostMalloc(&p, bytes, fl);
            if (e != hipSuccess) return hipGetErrorString(e);
            void* d = nullptr;
            e = hipHostGetDevicePointer(&d, p, 0);
            if (e != hipSuccess) { hipHostFree(p); return hipGetErrorString(e); }
            m.host = p; m.dev = d; m.rel = [p]() { hipHostFree(p); };
        } else {
            void* p = std::aligned_alloc(4096, (bytes + 4095) & ~4095ull);
            hipError_t e = hipHostRegister(p, bytes, hipHostRegisterMapped);
            if (e != hipSuccess) { std::free(p); return hipGetErrorString(e); }
            void* d = nullptr;
            e = hipHostGetDevicePointer(&d, p, 0);
            if (e != hipSuccess) { hipHostUnregister(p); std::free(p); return hipGetErrorString(e); }
            m.host = p; m.dev = d; m.rel = [p]() { hipHostUnregister(p); std::free(p); };
        }
        // fill with 1s
        unsigned* u = (unsigned*)m.host;
        for (size_t i = 0; i < bytes / 4; ++i) u[i] = 1u;
        return "";
    };

    // baseline: empty kernel single launch (event span), same method as the timed reads below
    {
        std::vector<double> ev_us, ch_us;
        for (int i = 0; i < W + R * 10; ++i) {
            HC(hipStreamSynchronize(rig.s));
            double t0 = now_us();
            rig.ev.start(rig.s);
            launch(fEmpty, 60, 256, rig.s, nullptr);
            rig.ev.stop(rig.s);
            HC(hipStreamSynchronize(rig.s));
            double ch = now_us() - t0;
            if (i >= W) { ev_us.push_back(rig.ev.ms() * 1000.0); ch_us.push_back(ch); }
        }
        c.add(make_rec("5", "baseline: single empty kernel (60 WG x 256)", "us", "hipEvent", ev_us, W, "single launch, events around it; this is the floor for the 1.7 MB read numbers below"));
        c.add(make_rec("5", "baseline: single empty kernel (60 WG x 256)", "us", "chrono (launch to sync return)", ch_us, W, "single launch"));
    }

    const char* kinds[] = {"hipHostMalloc(default)", "hipHostMalloc(NonCoherent)", "malloc+hipHostRegister(Mapped)"};
    // Reference: same buffer in VRAM
    void* d_vram = nullptr;
    HC(hipMalloc(&d_vram, 256 * MiB));
    rig.write_once(g_best_read, d_vram, 256 * MiB, 1u);
    unsigned long long* d_span = nullptr;
    HC(hipMalloc(&d_span, 16));

    auto timed_read = [&](const void* p, size_t bytes, unsigned blocks, unsigned thr, bool verify, double& ev_us, double& dev_us, double& ch_us) {
        size_t n = bytes / 16;
        unsigned long long init[2] = {~0ull, 0ull};
        HC(hipMemcpy(d_span, init, 16, hipMemcpyHostToDevice));
        dsync();
        HC(hipMemsetAsync(rig.d_sum, 0, 4, rig.s));
        const void* pp = p;
        unsigned* out = rig.d_sum;
        unsigned long long* sp = d_span;
        void* args[] = {&pp, &n, &out, &sp};
        HC(hipStreamSynchronize(rig.s));
        double t0 = now_us();
        rig.ev.start(rig.s);
        launch(fTimed, blocks, thr, rig.s, args);
        rig.ev.stop(rig.s);
        HC(hipStreamSynchronize(rig.s));
        ch_us = now_us() - t0;
        ev_us = rig.ev.ms() * 1000.0;
        unsigned long long sp_h[2];
        HC(hipMemcpy(sp_h, d_span, 16, hipMemcpyDeviceToHost));
        dev_us = (double)(sp_h[1] - sp_h[0]) / ticks_per_us;
        if (verify) {
            unsigned got = 0;
            HC(hipMemcpy(&got, rig.d_sum, 4, hipMemcpyDeviceToHost));
            if (got != (unsigned)(bytes / 4)) { std::fprintf(stderr, "FAIL zero-copy verify: %u vs %zu\n", got, bytes / 4); std::exit(3); }
        }
    };

    // --- single 1.7 MB read latency: tune grid for VRAM and each host memory, then measure
    auto tune_timed = [&](const void* p, size_t bytes) {
        std::vector<std::pair<unsigned, unsigned>> space;
        for (unsigned b : {15u, 30u, 60u, 120u, 240u, 480u}) for (unsigned t : {128u, 256u, 512u, 1024u}) space.push_back({b, t});
        std::pair<unsigned, unsigned> best = space[0];
        double bm = 1e30;
        for (auto& cfg : space) {
            double e, d, ch;
            timed_read(p, bytes, cfg.first, cfg.second, false, e, d, ch);
            std::vector<double> v;
            for (int i = 0; i < 7; ++i) { timed_read(p, bytes, cfg.first, cfg.second, false, e, d, ch); v.push_back(e); }
            double m = percentile(v, 0.5);
            if (m < bm) { bm = m; best = cfg; }
        }
        return best;
    };
    {
        auto cfg = tune_timed(d_vram, EXPERT_BYTES);
        std::vector<double> ev_us, dev_us, ch_us;
        for (int i = 0; i < W + R * 5; ++i) {
            double e, d, ch;
            timed_read(d_vram, EXPERT_BYTES, cfg.first, cfg.second, i == W, e, d, ch);
            if (i >= W) { ev_us.push_back(e); dev_us.push_back(d); ch_us.push_back(ch); }
        }
        std::string note = "1,782,576 B read once from VRAM (L2/MALL may hold it from previous runs); grid " + std::to_string(cfg.first) + "x" + std::to_string(cfg.second) + " (tuned by median of 7)";
        c.add(make_rec("5", "single read of 1.7 MB from VRAM, kernel span", "us", "hipEvent (launch+kernel)", ev_us, W, note));
        c.add(make_rec("5", "single read of 1.7 MB from VRAM, in-kernel span", "us", "device wall_clock64 (min start to max end over WGs)", dev_us, W, note));
        c.add(make_rec("5", "single read of 1.7 MB from VRAM, launch to sync", "us", "chrono", ch_us, W, note));
    }
    for (const char* kind : kinds) {
        for (size_t bytes : {EXPERT_BYTES, 256 * MiB}) {
            Mem m;
            std::string err = make(kind, bytes, m);
            std::string label = std::string(kind) + " " + (bytes == EXPERT_BYTES ? "1.7 MB" : "256 MiB");
            if (!err.empty()) { c.unavailable("5", "kernel read from " + label, err); continue; }
            auto cfg = tune_timed(m.dev, bytes);
            std::vector<double> ev_us, dev_us, ch_us, gbps_ev, gbps_dev;
            for (int i = 0; i < W + R * (bytes == EXPERT_BYTES ? 5 : 1); ++i) {
                double e, d, ch;
                timed_read(m.dev, bytes, cfg.first, cfg.second, i == W, e, d, ch);
                if (i >= W) { ev_us.push_back(e); dev_us.push_back(d); ch_us.push_back(ch); gbps_ev.push_back((double)bytes / (e * 1e-6) / 1e9); gbps_dev.push_back((double)bytes / (d * 1e-6) / 1e9); }
            }
            std::string note = "single pass, sum verified; grid " + std::to_string(cfg.first) + "x" + std::to_string(cfg.second) + " (tuned by median of 7)";
            c.add(make_rec("5", "single read of " + label + ", kernel span", "us", "hipEvent (launch+kernel)", ev_us, W, note));
            c.add(make_rec("5", "single read of " + label + ", in-kernel span", "us", "device wall_clock64 (min start to max end over WGs)", dev_us, W, note));
            c.add(make_rec("5", "single read of " + label + ", launch to sync", "us", "chrono", ch_us, W, note));
            c.add(make_rec("5", "single read of " + label + ", bandwidth", "GB/s (1e9 B/s)", "hipEvent", gbps_ev, W, note));
            c.add(make_rec("5", "single read of " + label + ", bandwidth", "GB/s (1e9 B/s)", "device wall_clock64 in-kernel span", gbps_dev, W, note));
            // sustained: repeated passes using the generic read kernel
            if (bytes == EXPERT_BYTES) {
                unsigned passes = 200;
                std::vector<KCfg> sp;
                for (unsigned b : {60u, 120u, 240u, 480u, 960u}) for (unsigned t : {256u, 512u, 1024u}) for (int u : {2, 4, 8}) sp.push_back({b, t, u, 0});
                double bm = 0;
                KCfg bc = tune(sp, [&](const KCfg& k) { return rig.read_once(k, m.dev, bytes, passes, false, 1u); }, 3, &bm);
                std::vector<double> g;
                for (int i = 0; i < W + R; ++i) {
                    double ms = rig.read_once(bc, m.dev, bytes, passes, i == W, 1u);
                    if (i >= W) g.push_back((double)bytes * passes / (ms * 1e-3) / 1e9);
                }
                c.add(make_rec("5", "sustained re-read of " + label + " (" + std::to_string(passes) + " passes in one kernel)", "GB/s (1e9 B/s)", "hipEvent", g, W,
                               "best config " + bc.str() + "; whether the GPU caches host memory between passes depends on the memory type"));
            } else {
                // bandwidth sweep for the large buffer
                std::vector<KCfg> sp;
                for (unsigned b : {60u, 120u, 240u, 480u, 960u, 1920u, 3840u}) for (unsigned t : {256u, 512u, 1024u}) for (int u : {1, 4, 8}) sp.push_back({b, t, u, 0});
                double bm = 0;
                KCfg bc = tune(sp, [&](const KCfg& k) { return rig.read_once(k, m.dev, bytes, 1, false, 1u); }, 3, &bm);
                std::vector<double> g;
                for (int i = 0; i < W + R; ++i) {
                    double ms = rig.read_once(bc, m.dev, bytes, 1, i == W, 1u);
                    if (i >= W) g.push_back((double)bytes / (ms * 1e-3) / 1e9);
                }
                c.add(make_rec("5", "kernel read bandwidth from " + label + ", generic read kernel (tuned)", "GB/s (1e9 B/s)", "hipEvent", g, W, "best config " + bc.str() + " (grid sweep: 63 configs)"));
            }
            m.rel();
        }
    }

    // --- H2D copies for comparison
    {
        Mem m;
        std::string err = make("hipHostMalloc(default)", 256 * MiB, m);
        if (!err.empty()) { c.unavailable("5", "H2D copy", err); }
        else {
            const size_t B = 1782579;
            std::vector<double> ev_us, ch_us, sust_ev, sust_ch;
            for (int i = 0; i < W + R * 10; ++i) {
                HC(hipStreamSynchronize(rig.s));
                double t0 = now_us();
                rig.ev.start(rig.s);
                HC(hipMemcpyAsync(d_vram, m.host, B, hipMemcpyHostToDevice, rig.s));
                rig.ev.stop(rig.s);
                HC(hipStreamSynchronize(rig.s));
                double ch = now_us() - t0;
                if (i >= W) { ev_us.push_back(rig.ev.ms() * 1000.0); ch_us.push_back(ch); }
            }
            c.add(make_rec("5", "hipMemcpyAsync H2D 1,782,579 B from pinned, single", "us", "hipEvent (around the copy)", ev_us, W, "doctor measured 73.1 us for this size"));
            c.add(make_rec("5", "hipMemcpyAsync H2D 1,782,579 B from pinned, single", "us", "chrono (call to sync return)", ch_us, W, "doctor measured 73.1 us for this size"));
            const int NB = 100;
            for (int i = 0; i < W + R; ++i) {
                HC(hipStreamSynchronize(rig.s));
                double t0 = now_us();
                rig.ev.start(rig.s);
                for (int k = 0; k < NB; ++k) HC(hipMemcpyAsync(d_vram, m.host, B, hipMemcpyHostToDevice, rig.s));
                rig.ev.stop(rig.s);
                HC(hipStreamSynchronize(rig.s));
                double ch = now_us() - t0;
                if (i >= W) { sust_ev.push_back(rig.ev.ms() * 1000.0 / NB); sust_ch.push_back(ch / NB); }
            }
            c.add(make_rec("5", "hipMemcpyAsync H2D 1,782,579 B, sustained back to back", "us/copy", "hipEvent", sust_ev, W, std::to_string(NB) + " copies queued, total/" + std::to_string(NB)));
            c.add(make_rec("5", "hipMemcpyAsync H2D 1,782,579 B, sustained back to back", "us/copy", "chrono", sust_ch, W, std::to_string(NB) + " copies queued, total/" + std::to_string(NB)));
            std::vector<double> big;
            for (int i = 0; i < W + R; ++i) {
                HC(hipStreamSynchronize(rig.s));
                rig.ev.start(rig.s);
                HC(hipMemcpyAsync(d_vram, m.host, 256 * MiB, hipMemcpyHostToDevice, rig.s));
                rig.ev.stop(rig.s);
                HC(hipStreamSynchronize(rig.s));
                if (i >= W) big.push_back((double)(256 * MiB) / (rig.ev.ms() * 1e-3) / 1e9);
            }
            c.add(make_rec("5", "hipMemcpyAsync H2D 256 MiB from pinned", "GB/s (1e9 B/s)", "hipEvent", big, W, "doctor measured 28.4 GB/s"));

            // end-to-end: copy to VRAM then kernel reads VRAM, vs kernel reading pinned directly (chrono, launch to sync)
            auto cfgV = tune_timed(d_vram, EXPERT_BYTES);
            std::vector<double> copy_then_read, direct;
            auto timed_seq = [&](bool do_copy, const void* src, double& out_us) {
                size_t n = EXPERT_BYTES / 16;
                const void* pp = src;
                unsigned* o = rig.d_sum;
                unsigned long long* sp = nullptr;
                (void)sp;
                HC(hipMemsetAsync(rig.d_sum, 0, 4, rig.s));
                unsigned long long* dsp = d_span;
                unsigned long long init[2] = {~0ull, 0ull};
                HC(hipMemcpy(dsp, init, 16, hipMemcpyHostToDevice));
                dsync();
                void* args[] = {&pp, &n, &o, &dsp};
                HC(hipStreamSynchronize(rig.s));
                double t0 = now_us();
                rig.ev.start(rig.s);
                if (do_copy) HC(hipMemcpyAsync(d_vram, m.host, EXPERT_BYTES, hipMemcpyHostToDevice, rig.s));
                launch(fTimed, cfgV.first, cfgV.second, rig.s, args);
                rig.ev.stop(rig.s);
                HC(hipStreamSynchronize(rig.s));
                (void)t0;
                out_us = rig.ev.ms() * 1000.0;
            };
            for (int i = 0; i < W + R * 5; ++i) {
                double a, b;
                timed_seq(true, d_vram, a);
                timed_seq(false, m.dev, b);
                if (i >= W) { copy_then_read.push_back(a); direct.push_back(b); }
            }
            c.add(make_rec("5", "H2D copy of 1.7 MB + kernel read from VRAM (one stream)", "us", "hipEvent (before copy to after kernel)", copy_then_read, W, "the copy-then-compute path for one expert; kernel grid " + std::to_string(cfgV.first) + "x" + std::to_string(cfgV.second)));
            c.add(make_rec("5", "kernel reads the 1.7 MB directly from pinned host memory", "us", "hipEvent (launch+kernel)", direct, W, "zero-copy path for one expert; same grid"));
            m.rel();
        }
    }

    // --- dependent-load latency: pinned host vs VRAM
    {
        const unsigned NODES = 4096;
        const size_t SPACING = 64 * 1024;  // bytes between nodes (64 KiB) -> region 256 MiB
        std::vector<unsigned> perm(NODES);
        for (unsigned i = 0; i < NODES; ++i) perm[i] = i;
        uint64_t rng = 88172645463325252ull;
        for (unsigned i = NODES - 1; i > 0; --i) {
            rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
            std::swap(perm[i], perm[rng % (i + 1)]);
        }
        std::vector<unsigned> next(NODES);  // single cycle: perm[i] -> perm[i+1]
        for (unsigned i = 0; i < NODES; ++i) next[perm[i]] = perm[(i + 1) % NODES];
        // element index in 32-bit units of node k = k * SPACING/4
        auto fill_chain = [&](unsigned* base) {
            for (unsigned k = 0; k < NODES; ++k) base[(size_t)k * (SPACING / 4)] = next[k] * (unsigned)(SPACING / 4);
        };
        unsigned long long* d_o = nullptr;
        HC(hipMalloc(&d_o, 16));
        auto chase = [&](const void* buf, const std::string& label, bool is_vram) {
            const unsigned hops = NODES;
            std::vector<double> ns;
            for (int i = 0; i < W + R; ++i) {
                const void* pb = buf;
                int h = hops;
                unsigned long long* o = d_o;
                void* args[] = {&pb, &h, &o};
                launch(fChase, 1, 32, rig.s, args);
                HC(hipStreamSynchronize(rig.s));
                unsigned long long r[2];
                HC(hipMemcpy(r, d_o, 16, hipMemcpyDeviceToHost));
                if (i >= W) ns.push_back((double)r[0] / ticks_per_us * 1000.0 / hops);
            }
            c.add(make_rec("5", "dependent-load latency, " + label, "ns/hop", "device wall_clock64 / hops", ns, W,
                           std::to_string(NODES) + " nodes one cycle, 64 KiB apart over 256 MiB, 1 thread" + (is_vram ? "" : "") + "; includes TLB misses"));
        };
        // VRAM
        {
            std::vector<unsigned> h((size_t)NODES * (SPACING / 4), 0);
            fill_chain(h.data());
            HC(hipMemcpy(d_vram, h.data(), h.size() * 4, hipMemcpyHostToDevice));
            chase(d_vram, "VRAM", true);
        }
        for (const char* kind : kinds) {
            Mem m;
            std::string err = make(kind, 256 * MiB, m);
            if (!err.empty()) { c.unavailable("5", std::string("dependent-load latency, ") + kind, err); continue; }
            std::memset(m.host, 0, 256 * MiB);
            fill_chain((unsigned*)m.host);
            chase(m.dev, kind, false);
            m.rel();
        }
        hipFree(d_o);
    }
    hipFree(d_span);
    hipFree(d_vram);
}

// ============================================================ task 6
void section_overlap(Ctx& c) {
    const int W = c.opt.warmup, R = c.opt.runs;
    hipStream_t sA, sB;
    HC(hipStreamCreateWithFlags(&sA, hipStreamNonBlocking));
    HC(hipStreamCreateWithFlags(&sB, hipStreamNonBlocking));
    EvPair evA, evB;
    const size_t S = 4 * GiB;
    void* big = nullptr;
    HC(hipMalloc(&big, S));
    void* dst = nullptr;
    HC(hipMalloc(&dst, 64 * MiB));
    unsigned* d_sum = nullptr;
    HC(hipMalloc(&d_sum, 64));
    void* pinned = nullptr;
    HC(hipHostMalloc(&pinned, 64 * MiB, 0));
    std::memset(pinned, 1, 64 * MiB);
    Rig rig(c);
    rig.write_once(g_best_read, big, S, 1u);
    KCfg k = g_best_read;
    hipFunction_t f = c.fn(kname("rd", k.U, k.NT).c_str());
    const size_t B = 1782579;
    const int BATCH = 20;
    const char* sdma = std::getenv("HSA_ENABLE_SDMA");
    std::string sdma_s = sdma ? sdma : "(unset; runtime default)";

    unsigned passes = 12;  // ~100 ms at ~500 GB/s on 4 GiB; recalibrated below
    auto launch_kernel = [&](unsigned ps) {  // ps back-to-back single-pass launches on stream A
        size_t n = S / 16;
        const void* pp = big;
        unsigned* o = d_sum;
        unsigned one = 1;
        void* args[] = {&pp, &n, &one, &o};
        evA.start(sA);
        for (unsigned i = 0; i < ps; ++i) launch(f, k.blocks, k.threads, sA, args);
        evA.stop(sA);
    };
    // calibrate the number of launches so the sequence lasts ~150 ms alone
    {
        launch_kernel(4);
        HC(hipStreamSynchronize(sA));
        double ms1 = evA.ms() / 4;
        passes = (unsigned)std::max(2.0, std::ceil(150.0 / ms1));
    }
    auto copies_batch = [&]() {  // returns us per copy for BATCH copies back to back, issue+sync, chrono; also events
        double t0 = now_us();
        for (int i = 0; i < BATCH; ++i) HC(hipMemcpyAsync(dst, pinned, B, hipMemcpyHostToDevice, sB));
        HC(hipStreamSynchronize(sB));
        return (now_us() - t0) / BATCH;
    };

    std::vector<double> k_alone, k_conc, c_alone, c_conc, k_ratio, c_ratio, cnt_conc, bw_alone, bw_conc;
    for (int run = 0; run < W + R; ++run) {
        // kernel alone
        launch_kernel(passes);
        HC(hipStreamSynchronize(sA));
        double ka = evA.ms();
        // copies alone: 30 batches
        std::vector<double> cv;
        for (int i = 0; i < 30; ++i) cv.push_back(copies_batch());
        double ca = percentile(cv, 0.5);
        // concurrent
        launch_kernel(passes);
        std::vector<double> cc;
        int n_in = 0;
        while (hipEventQuery(evA.b) == hipErrorNotReady) {
            bool running_before = hipEventQuery(evA.b) == hipErrorNotReady;
            double us = copies_batch();
            bool running_after = hipEventQuery(evA.b) == hipErrorNotReady;
            if (running_before && running_after) { cc.push_back(us); n_in += BATCH; }
        }
        HC(hipStreamSynchronize(sA));
        double kc = evA.ms();
        if (run >= W && !cc.empty()) {
            double cm = percentile(cc, 0.5);
            k_alone.push_back(ka); k_conc.push_back(kc); c_alone.push_back(ca); c_conc.push_back(cm);
            k_ratio.push_back(kc / ka); c_ratio.push_back(cm / ca);
            cnt_conc.push_back(n_in);
            bw_alone.push_back((double)B / (ca * 1e-6) / 1e9);
            bw_conc.push_back((double)B / (cm * 1e-6) / 1e9);
        }
    }
    std::string base = "kernel: streaming read of 4 GiB VRAM, " + std::to_string(passes) + " back-to-back single-pass launches, " + k.str() + " on stream A; copies: hipMemcpyAsync H2D 1,782,579 B pinned->VRAM on stream B in batches of " + std::to_string(BATCH) + " (issue+sync); HSA_ENABLE_SDMA=" + sdma_s +
                       "; concurrent copy figures only use batches fully inside the kernel's run";
    if (k_alone.empty()) { c.unavailable("6", "copy/compute overlap", "no copy batch completed while the kernel was running"); }
    else {
        c.add(make_rec("6", "read kernel alone", "ms", "hipEvent", k_alone, W, base));
        c.add(make_rec("6", "read kernel while copies run on stream B", "ms", "hipEvent", k_conc, W, base));
        c.add(make_rec("6", "read kernel slowdown (concurrent / alone)", "ratio", "hipEvent", k_ratio, W, base));
        c.add(make_rec("6", "H2D copy alone (median of 30 batches/run)", "us/copy", "chrono (issue+sync per batch)/20", c_alone, W, base));
        c.add(make_rec("6", "H2D copy during the kernel (median of batches fully inside)", "us/copy", "chrono (issue+sync per batch)/20", c_conc, W, base));
        c.add(make_rec("6", "H2D copy slowdown (concurrent / alone)", "ratio", "chrono", c_ratio, W, base));
        c.add(make_rec("6", "H2D copy rate alone", "GB/s (1e9 B/s)", "chrono", bw_alone, W, base));
        c.add(make_rec("6", "H2D copy rate during the kernel", "GB/s (1e9 B/s)", "chrono", bw_conc, W, base));
        c.add(make_rec("6", "copies completed inside the kernel window per run", "copies", "count", cnt_conc, W, base));
    }

    // ---- 6b: do a zero-copy kernel read and an H2D copy share the one PCIe link?
    {
        void* hp = nullptr;
        if (hipHostMalloc(&hp, 256 * MiB, 0) != hipSuccess) {
            c.unavailable("6b", "zero-copy read + H2D copy sharing the link", "hipHostMalloc 256 MiB failed");
        } else {
            std::memset(hp, 0, 256 * MiB);
            unsigned* u = (unsigned*)hp;
            for (size_t i = 0; i < 256 * MiB / 4; ++i) u[i] = 1u;
            void* hdev = nullptr;
            HC(hipHostGetDevicePointer(&hdev, hp, 0));
            // tune the host-read kernel config (single pass over 256 MiB)
            std::vector<KCfg> sp;
            for (unsigned b : {240u, 960u, 3840u}) for (unsigned t : {256u, 512u}) for (int uu : {4, 8}) sp.push_back({b, t, uu, 0});
            double bm = 0;
            KCfg kh = tune(sp, [&](const KCfg& kk) { return rig.read_once(kk, hdev, 256 * MiB, 1, false, 1u); }, 3, &bm);
            hipFunction_t fh = c.fn(kname("rd", kh.U, kh.NT).c_str());
            const int L = 10;  // launches of 256 MiB: ~90 ms
            auto launch_host_read = [&]() {
                size_t n = 256 * MiB / 16;
                const void* pp = hdev;
                unsigned* o = d_sum;
                unsigned one = 1;
                void* args[] = {&pp, &n, &one, &o};
                evA.start(sA);
                for (int i = 0; i < L; ++i) launch(fh, kh.blocks, kh.threads, sA, args);
                evA.stop(sA);
            };
            std::vector<double> kr_alone, kr_conc, cr_alone, cr_conc, sum_conc, cnt;
            for (int run = 0; run < W + R; ++run) {
                launch_host_read();
                HC(hipStreamSynchronize(sA));
                double ka2 = evA.ms();
                std::vector<double> cv;
                for (int i = 0; i < 30; ++i) cv.push_back(copies_batch());
                double ca2 = percentile(cv, 0.5);
                launch_host_read();
                std::vector<double> cc;
                while (hipEventQuery(evA.b) == hipErrorNotReady) {
                    bool rb = hipEventQuery(evA.b) == hipErrorNotReady;
                    double us = copies_batch();
                    bool ra = hipEventQuery(evA.b) == hipErrorNotReady;
                    if (rb && ra) cc.push_back(us);
                }
                HC(hipStreamSynchronize(sA));
                double kc2 = evA.ms();
                if (run >= W && !cc.empty()) {
                    double cm = percentile(cc, 0.5);
                    double rk_a = (double)L * 256 * MiB / (ka2 * 1e-3) / 1e9, rk_c = (double)L * 256 * MiB / (kc2 * 1e-3) / 1e9;
                    double rc_a = (double)B / (ca2 * 1e-6) / 1e9, rc_c = (double)B / (cm * 1e-6) / 1e9;
                    kr_alone.push_back(rk_a); kr_conc.push_back(rk_c); cr_alone.push_back(rc_a); cr_conc.push_back(rc_c);
                    sum_conc.push_back(rk_c + rc_c);
                    cnt.push_back((double)cc.size() * BATCH);
                }
            }
            std::string nb = "stream A: " + std::to_string(L) + " back-to-back reads of 256 MiB pinned host memory by a kernel (" + kh.str() + "); stream B: H2D copies of 1,782,579 B pinned->VRAM in batches of " + std::to_string(BATCH) + "; HSA_ENABLE_SDMA=" + sdma_s;
            if (kr_alone.empty()) c.unavailable("6b", "zero-copy read + H2D copy sharing the link", "no copy batch completed inside the kernel window");
            else {
                c.add(make_rec("6b", "zero-copy kernel read of pinned host memory, alone", "GB/s (1e9 B/s)", "hipEvent", kr_alone, W, nb));
                c.add(make_rec("6b", "zero-copy kernel read of pinned host memory, while H2D copies run", "GB/s (1e9 B/s)", "hipEvent", kr_conc, W, nb));
                c.add(make_rec("6b", "H2D copy rate alone", "GB/s (1e9 B/s)", "chrono (issue+sync per batch)", cr_alone, W, nb));
                c.add(make_rec("6b", "H2D copy rate while the zero-copy kernel runs", "GB/s (1e9 B/s)", "chrono (issue+sync per batch)", cr_conc, W, nb));
                c.add(make_rec("6b", "sum of both rates when run together (PCIe total)", "GB/s (1e9 B/s)", "hipEvent + chrono", sum_conc, W, nb));
            }
            hipHostFree(hp);
        }
    }
    hipFree(big); hipFree(dst); hipFree(d_sum); hipHostFree(pinned);
    hipStreamDestroy(sA); hipStreamDestroy(sB);
}
