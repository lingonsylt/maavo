// M7.18: GPU-side gap between back-to-back dependent kernels on one HIP stream, measured with in-kernel wall-clock stamps.
//   m7_18_gap --co k.co --M 200 --reps 20 --rounds 3 [--cfg api:kernel:wgs:spin_us ...]
// api: modk modcoop hipk hipcoop extk extany extmod graph graphcoop   kernel: k_base k_pad256 k_pad1024 k_pad3000 k_lds k_vgpr k_scratch k_big k_gbar
// One line per config (rounds interleave the configs, ABAB..). Gaps are ticks of the 100 MHz wall clock converted to us.
#include "m7_18_k.h"
#include <hip/hip_ext.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>
#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "%s:%d %s -> %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_)); exit(2); } } while (0)
using clk = std::chrono::steady_clock;
static double us_since(clk::time_point t) { return std::chrono::duration<double, std::micro>(clk::now() - t).count(); }

struct Cfg { std::string api, kern; int wgs; double spin_us; int thr; };
static const void* host_sym(const std::string& k) {
    if (k == "k_base") return (const void*)k_base;       if (k == "k_pad256") return (const void*)k_pad256;
    if (k == "k_pad1024") return (const void*)k_pad1024; if (k == "k_pad3000") return (const void*)k_pad3000;
    if (k == "k_lds") return (const void*)k_lds;         if (k == "k_vgpr") return (const void*)k_vgpr;
    if (k == "k_scratch") return (const void*)k_scratch; if (k == "k_big") return (const void*)k_big;
    if (k == "k_gbar") return (const void*)k_gbar; if (k == "k_gbar_t") return (const void*)k_gbar_t; if (k == "k_gbar_s") return (const void*)k_gbar_s;       if (k == "k_code16k") return (const void*)k_code16k;
    if (k == "k_code64k") return (const void*)k_code64k; if (k == "k_code256k") return (const void*)k_code256k; if (k == "k_code1m") return (const void*)k_code1m;
    if (k == "k_skip256k") return (const void*)k_skip256k; if (k == "k_skip1m") return (const void*)k_skip1m;       return nullptr;
}
struct Res { std::vector<double> gap, wall_per, enq_per, dur, spread, cycle; };

int main(int argc, char** argv) {
    std::string co = "k.co"; int M = 200, reps = 20, rounds = 3; std::vector<Cfg> cfgs; int warm_ms = 0, wgdump_wgs = 0, wgdump_mode = 0, wgdump_thr = 256; double wgdump_spin = 30;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--co") co = argv[++i]; else if (a == "--M") M = atoi(argv[++i]); else if (a == "--reps") reps = atoi(argv[++i]);
        else if (a == "--rounds") rounds = atoi(argv[++i]); else if (a == "--warm") warm_ms = atoi(argv[++i]);
        else if (a == "--wgmode") wgdump_mode = atoi(argv[++i]); else if (a == "--threads") wgdump_thr = atoi(argv[++i]);
        else if (a == "--wgdump") { wgdump_wgs = atoi(argv[++i]); wgdump_spin = atof(argv[++i]); }
        else if (a == "--cfg") { char api[32], kn[32]; int w, thr = 256; double s; if (sscanf(argv[++i], "%31[^:]:%31[^:]:%d:%lf:%d", api, kn, &w, &s, &thr) < 4) { fprintf(stderr, "bad cfg\n"); return 1; } cfgs.push_back({api, kn, w, s, thr}); }
    }
    CK(hipSetDevice(0));
    hipModule_t mod; CK(hipModuleLoad(&mod, co.c_str()));
    hipStream_t st; CK(hipStreamCreateWithFlags(&st, hipStreamNonBlocking));
    unsigned long long* d_ts; CK(hipMalloc(&d_ts, 4 * (size_t)(M + 4) * 8));
    unsigned* d_bar; CK(hipMalloc(&d_bar, 4 * (size_t)(M + 4)));
    std::vector<char> zeros(4096, 0); char* d_pad; CK(hipMalloc(&d_pad, 4096)); CK(hipMemcpy(d_pad, zeros.data(), 4096, hipMemcpyHostToDevice));
    std::vector<unsigned long long> h_init(4 * (size_t)(M + 4)), h_ts(4 * (size_t)(M + 4));
    for (int i = 0; i < M + 4; i++) { h_init[4*i] = ~0ull; h_init[4*i+1] = 0; h_init[4*i+2] = ~0ull; h_init[4*i+3] = 0; }
    // --wgdump <wgs> <spin_us>: one launch, print every WG's start (us from the first), duration and hw id; --warm <ms>: burn the GPU first (clock ramp)
    if (warm_ms > 0) { hipFunction_t f; CK(hipModuleGetFunction(&f, mod, "k_base")); auto tw = clk::now(); unsigned long long* ts = d_ts; int idx = 0; unsigned spin = 100000; void* a[] = {&ts, &idx, &spin};
        while (us_since(tw) < warm_ms * 1000.0) { CK(hipModuleLaunchKernel(f, 480, 1, 1, 256, 1, 1, 0, st, a, nullptr)); CK(hipStreamSynchronize(st)); } }
    if (wgdump_wgs > 0) { hipFunction_t f; CK(hipModuleGetFunction(&f, mod, "k_wg")); unsigned long long* d_wg; CK(hipMalloc(&d_wg, 3 * 8 * (size_t)wgdump_wgs)); int idx = wgdump_mode; unsigned spin = (unsigned)(wgdump_spin * 100.0); void* a[] = {&d_wg, &idx, &spin};
        for (int r = 0; r < 3; r++) { CK(hipModuleLaunchKernel(f, wgdump_wgs, 1, 1, wgdump_thr, 1, 1, 0, st, a, nullptr)); CK(hipStreamSynchronize(st)); }
        std::vector<unsigned long long> h(3 * (size_t)wgdump_wgs); CK(hipMemcpy(h.data(), d_wg, h.size() * 8, hipMemcpyDeviceToHost)); unsigned long long m = ~0ull; for (int b = 0; b < wgdump_wgs; b++) m = std::min(m, h[3*b]);
        for (int b = 0; b < wgdump_wgs; b++) printf("wg %3d start %8.2f us dur %8.2f us hwid 0x%llx\n", b, (h[3*b] - m) / 100.0, (h[3*b+1] - h[3*b]) / 100.0, h[3*b+2]);
        return 0; }
    std::vector<Res> R(cfgs.size());
    std::vector<hipGraphExec_t> gexec(cfgs.size(), nullptr);

    auto launch = [&](const Cfg& c, hipFunction_t f, int idx, bool coop_hint) -> hipError_t {
        unsigned spin = (unsigned)(c.spin_us * 100.0);
        unsigned long long* ts = d_ts; int nwg = c.wgs; unsigned* bar = d_bar; char* pad = d_pad;
        std::vector<void*> a = {&ts, &idx, &spin};
        if (c.kern.rfind("k_gbar", 0) == 0) { a.push_back(&bar); a.push_back(&nwg); } else if (c.kern.find("pad") != std::string::npos || c.kern == "k_big") a.push_back(pad);
        // by-value struct params: pass the address of 3000 zero bytes (runtime copies the size from the kernel metadata)
        const std::string& api = c.api;
        if (api == "modk" || api == "graph") return hipModuleLaunchKernel(f, c.wgs, 1, 1, c.thr, 1, 1, 0, st, a.data(), nullptr);
        if (api == "modcoop" || api == "graphcoop") return hipModuleLaunchCooperativeKernel(f, c.wgs, 1, 1, c.thr, 1, 1, 0, st, a.data());
        if (api == "extmod") return hipExtModuleLaunchKernel(f, c.wgs * c.thr, 1, 1, c.thr, 1, 1, 0, st, a.data(), nullptr, nullptr, nullptr, 0);
        const void* h = host_sym(c.kern);
        if (api == "hipk") return hipLaunchKernel(h, dim3(c.wgs), dim3(c.thr), a.data(), 0, st);
        if (api == "hipcoop") return hipLaunchCooperativeKernel(h, dim3(c.wgs), dim3(c.thr), a.data(), 0, st);
        if (api == "extk") return hipExtLaunchKernel(h, dim3(c.wgs), dim3(c.thr), a.data(), 0, st, nullptr, nullptr, 0);
        if (api == "extany") return hipExtLaunchKernel(h, dim3(c.wgs), dim3(c.thr), a.data(), 0, st, nullptr, nullptr, hipExtAnyOrderLaunch);
        (void)coop_hint; return hipErrorInvalidValue;
    };

    for (int round = 0; round < rounds; round++) {
        for (size_t ci = 0; ci < cfgs.size(); ci++) {
            const Cfg& c = cfgs[ci]; hipFunction_t f; CK(hipModuleGetFunction(&f, mod, c.kern.c_str()));
            bool graph = c.api.rfind("graph", 0) == 0;
            if (graph && !gexec[ci]) {
                hipGraph_t g; CK(hipStreamBeginCapture(st, hipStreamCaptureModeGlobal));
                for (int i = 0; i < M; i++) { hipError_t e = launch(c, f, i, false); if (e != hipSuccess) { fprintf(stderr, "capture launch %s: %s\n", c.api.c_str(), hipGetErrorString(e)); return 3; } }
                CK(hipStreamEndCapture(st, &g)); CK(hipGraphInstantiate(&gexec[ci], g, nullptr, nullptr, 0)); CK(hipGraphDestroy(g));
            }
            for (int rep = -2; rep < reps; rep++) {   // two warm-ups
                CK(hipMemcpy(d_ts, h_init.data(), h_init.size() * 8, hipMemcpyHostToDevice)); CK(hipMemset(d_bar, 0, 4 * (size_t)(M + 4)));
                CK(hipStreamSynchronize(st));
                auto t0 = clk::now(); double enq;
                if (graph) { CK(hipGraphLaunch(gexec[ci], st)); enq = us_since(t0); }
                else { for (int i = 0; i < M; i++) { hipError_t e = launch(c, f, i, false); if (e != hipSuccess) { fprintf(stderr, "launch %s %s: %s\n", c.api.c_str(), c.kern.c_str(), hipGetErrorString(e)); return 3; } } enq = us_since(t0); }
                CK(hipStreamSynchronize(st)); double wall = us_since(t0);
                if (rep < 0) continue;
                CK(hipMemcpy(h_ts.data(), d_ts, h_ts.size() * 8, hipMemcpyDeviceToHost));
                for (int i = 2; i < M - 1; i++) {
                    double gap = (double)((long long)h_ts[4*(i+1)] - (long long)h_ts[4*i+3]) / 100.0;   // us
                    R[ci].gap.push_back(gap);
                    R[ci].dur.push_back((double)(h_ts[4*i+3] - h_ts[4*i]) / 100.0 - c.spin_us);
                    R[ci].spread.push_back((double)(h_ts[4*i+1] - h_ts[4*i]) / 100.0);
                }
                R[ci].wall_per.push_back(wall / M); R[ci].enq_per.push_back(enq / M);
            }
            // lock-step cycle: launch one kernel and wait for it
            if (!graph) {
                std::vector<double> cy;
                for (int k = 0; k < 30; k++) { CK(hipMemcpy(d_ts, h_init.data(), h_init.size() * 8, hipMemcpyHostToDevice)); CK(hipMemset(d_bar, 0, 4 * (size_t)(M + 4)));
                    auto t0 = clk::now(); CK(launch(c, f, 0, false)); CK(hipStreamSynchronize(st)); double w = us_since(t0);
                    CK(hipMemcpy(h_ts.data(), d_ts, 64, hipMemcpyDeviceToHost)); cy.push_back(w - (double)(h_ts[3] - h_ts[0]) / 100.0); }
                std::sort(cy.begin(), cy.end()); R[ci].cycle.push_back(cy[cy.size() / 2]);
            }
        }
    }
    auto q = [](std::vector<double> v, double p) { if (v.empty()) return 0.0; std::sort(v.begin(), v.end()); return v[(size_t)(p * (v.size() - 1))]; };
    printf("%-9s %-10s %4s %6s thr | gap_us p10 med p90 | durExtra_us med | wgSpread_us med | wall/launch_us med | enq/launch_us med | idle cycle_us (1 launch+sync minus kernel) med\n", "api", "kernel", "wgs", "spin");
    for (size_t ci = 0; ci < cfgs.size(); ci++) {
        const Cfg& c = cfgs[ci]; Res& r = R[ci];
        printf("%-9s %-10s %4d %6.1f %4d | %7.2f %7.2f %7.2f | %7.2f | %7.2f | %8.2f | %8.2f | %8.2f\n", c.api.c_str(), c.kern.c_str(), c.wgs, c.spin_us, c.thr,
               q(r.gap, .1), q(r.gap, .5), q(r.gap, .9), q(r.dur, .5), q(r.spread, .5), q(r.wall_per, .5), q(r.enq_per, .5), q(r.cycle, .5));
    }
    return 0;
}
