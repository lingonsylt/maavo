// Decode GEMV benchmark (M3.1): every dense shape of the model x type x N = 1, 2, 4, 8.
//
// Method (also written into the JSON header):
//  * Weights are the real UD-IQ4_XS tensor bytes (or random valid blocks when --model is missing) copied
//    into `copies` consecutive buffers so that the rotated footprint is >= --footprint-mib (default 512 MiB,
//    8x the 64 MiB Infinity Cache). Launch i reads copy (i mod copies), so no launch re-reads data that a
//    recent launch left in the cache.
//  * "batched": K back-to-back launches (K = min(copies, 32), each on a different copy) between two events;
//    time per call = elapsed / K. Median over --reps samples after warmup. This is the throughput of
//    independent calls and the basis of the roofline percentage.
//  * "single": one launch between two events (includes launch + drain latency, ~ what a dependent chain of
//    separate launches pays). Median over --reps samples.
//  * GB/s = weight bytes of the tensor / time (activations and outputs are not counted).
//  * Roofline reference: 616 GB/s (M0.2, measured read bandwidth); a plain streaming kernel (bw_read) is
//    measured in the same run for comparison.
//  * The launch config (rows per slot, column split) is autotuned per (type, shape, N) on the batched time.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "core/gguf/gguf.h"
#include "core/quant/dequant.h"
#include "gpu/device.h"
#include "gpu/gemv.h"

namespace fs = std::filesystem;
using namespace maavo::gpu;

namespace {

struct Shape {
    const char* label;
    WType t;
    int rows, cols;
    int count;            // calls per decoded token (layers)
    const char* tensor;   // GGUF tensor providing real bytes
};

// Dense tensors of the trunk read per decoded token (docs/spec/qwen4exp_ud-iq4_xs_tensors.tsv).
const Shape kShapes[] = {
    {"attn_qkv_gate", WType::Q5_K, 12288, 2048, 30, "blk.0.attn_qkv_gate.weight"},
    {"ssm_out", WType::Q8_0, 2048, 4096, 30, "blk.0.ssm_out.weight"},
    {"ssm_beta_alpha", WType::Q8_0, 64, 2048, 30, "blk.0.ssm_beta_alpha.weight"},
    {"attn_q", WType::Q8_0, 8192, 2048, 10, "blk.3.attn_q.weight"},
    {"attn_k", WType::Q8_0, 512, 2048, 10, "blk.3.attn_k.weight"},
    {"attn_v", WType::Q8_0, 512, 2048, 10, "blk.3.attn_v.weight"},
    {"attn_output", WType::Q8_0, 2048, 4096, 10, "blk.3.attn_output.weight"},
    {"shexp_gate", WType::Q8_0, 512, 2048, 40, "blk.0.ffn_gate_shexp.weight"},
    {"shexp_up", WType::Q8_0, 512, 2048, 40, "blk.0.ffn_up_shexp.weight"},
    {"shexp_down", WType::Q8_0, 2048, 512, 40, "blk.0.ffn_down_shexp.weight"},
    {"hc_attn_down_inject", WType::Q8_0, 260, 8192, 40, "blk.0.hc_attn_down_inject.weight"},
    {"hc_ffn_down_inject", WType::Q8_0, 260, 8192, 40, "blk.0.hc_ffn_down_inject.weight"},
    {"hc_attn_up", WType::Q6_K, 8192, 256, 40, "blk.0.hc_attn_up.weight"},
    {"hc_ffn_up", WType::Q6_K, 8192, 256, 40, "blk.0.hc_ffn_up.weight"},
    {"output_hc_down", WType::Q8_0, 256, 8192, 1, "output_hc_down.weight"},
    {"output_hc_up", WType::Q8_0, 8192, 256, 1, "output_hc_up.weight"},
    {"output (head)", WType::Q6_K, 248320, 2048, 1, "output.weight"},
    // expert-shaped tensors, run through the dense kernels for the per-type view (the MoE kernel has its own bench)
    {"expert_gate/up (1 expert)", WType::IQ4_XS, 512, 2048, 0, "blk.0.ffn_gate_exps.weight"},
    {"expert_down (1 expert)", WType::Q4_K, 2048, 512, 0, "blk.0.ffn_down_exps.weight"},
    // formats that are not in the UD-IQ4_XS file: random valid blocks of the same shape as the experts
    {"synthetic iq3_xxs 2048x512 expert", WType::IQ3_XXS, 512, 2048, 0, nullptr},
    {"synthetic iq2_xxs 2048x512 expert", WType::IQ2_XXS, 512, 2048, 0, nullptr},
    {"synthetic iq3_xxs 12288x2048", WType::IQ3_XXS, 12288, 2048, 0, nullptr},
    {"synthetic iq2_xxs 12288x2048", WType::IQ2_XXS, 12288, 2048, 0, nullptr},
    {"synthetic iq4_xs 12288x2048", WType::IQ4_XS, 12288, 2048, 0, nullptr},
    {"synthetic q4_k 12288x2048", WType::Q4_K, 12288, 2048, 0, nullptr},
};

constexpr double kRoofline = 616.0;   // GB/s, M0.2 measured

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

struct Opts {
    std::string model, out = "bench/results/m3.1", only;
    int reps = 60;
    int footprint_mib = 512;
    bool quick = false;
    int terms = 2;   // activation terms: 2 (M2.4 default) or 1 (single-term A/B)
};

std::string find_model() {
    const char* home = std::getenv("HOME");
    if (!home) return {};
    const fs::path snaps = fs::path(home) / ".cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots";
    std::error_code ec;
    if (!fs::exists(snaps, ec)) return {};
    for (const auto& s : fs::directory_iterator(snaps, ec)) {
        const fs::path c = s.path() / "UD-IQ4_XS" / "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf";
        if (fs::exists(c, ec)) return c.string();
    }
    return {};
}

struct Result {
    std::string label;
    WType t;
    int rows, cols, n;
    GemvConfig cfg;
    double bytes;
    double us_batched, us_single;
    int copies;
    bool real_data;
};

struct Ctx {
    GemvKernels K;
    Module bench{"bench_kernels"};
    std::unique_ptr<maavo::gguf::GgufFile> gguf;
    Opts o;
    std::vector<Result> results;
};

// time K launches between two events; returns per-call microseconds (median of `reps`)
template <class F>
double time_batched(F&& launch_i, int K, int reps, int warm) {
    Event a, b;
    for (int w = 0; w < warm; ++w)
        for (int i = 0; i < K; ++i) launch_i(i);
    MAAVO_HIP(hipDeviceSynchronize());
    std::vector<double> t;
    for (int r = 0; r < reps; ++r) {
        a.record();
        for (int i = 0; i < K; ++i) launch_i(i);
        b.record();
        b.sync();
        t.push_back(double(b.since(a)) * 1000.0 / K);
    }
    return median(t);
}

template <class F>
double time_single(F&& launch_i, int copies, int reps, int warm) {
    Event a, b;
    for (int w = 0; w < warm; ++w) launch_i(w % copies);
    MAAVO_HIP(hipDeviceSynchronize());
    std::vector<double> t;
    for (int r = 0; r < reps; ++r) {
        a.record();
        launch_i(r % copies);
        b.record();
        b.sync();
        t.push_back(double(b.since(a)) * 1000.0);
    }
    return median(t);
}

void gpu_warm(Ctx& c) {
    // ~0.3 s of streaming reads so that the clocks ramp up before the first measurement
    const std::size_t bytes = 1ull << 30;
    DeviceBuffer buf(bytes), out(64);
    buf.zero();
    auto k = Kernel<const void*, std::size_t, unsigned*>(c.bench, "bw_read");
    Event a, b;
    a.record();
    for (int i = 0; i < 400; ++i) k.launch(dim3(960), dim3(256), 0, nullptr, buf.data(), bytes / 16, out.as<unsigned>());
    b.record();
    b.sync();
}

double measure_roofline(Ctx& c) {
    const std::size_t bytes = 1ull << 30;
    DeviceBuffer buf(bytes), out(64);
    buf.zero();
    auto k = Kernel<const void*, std::size_t, unsigned*>(c.bench, "bw_read");
    const double us = time_batched([&](int) { k.launch(dim3(960), dim3(256), 0, nullptr, buf.data(), bytes / 16, out.as<unsigned>()); },
                                   4, c.o.reps, 3);
    return bytes / (us * 1e-6) / 1e9;
}

void run_shape(Ctx& c, const Shape& sh) {
    const WTypeInfo& ti = wtype_info(sh.t);
    const std::size_t row_bytes = std::size_t(sh.cols / ti.block_elems) * ti.block_bytes;
    const std::size_t bytes = row_bytes * sh.rows;

    // weights: real bytes if available
    std::vector<std::uint8_t> host;
    bool real = false;
    const std::uint8_t* src = nullptr;
    if (c.gguf && sh.tensor) {
        const auto* t = c.gguf->find_tensor(sh.tensor);
        if (t && t->type_id == ti.ggml_id && t->ne[0] == (std::uint64_t)sh.cols && t->n_bytes >= bytes) {
            src = t->data;
            real = true;
        }
    }
    if (!src) {
        // random valid blocks: random bytes + small positive F16 scales
        host.resize(bytes);
        std::mt19937_64 g(42);
        for (std::size_t i = 0; i < bytes; i += 8) {
            std::uint64_t v = g();
            std::memcpy(&host[i], &v, std::min<std::size_t>(8, bytes - i));
        }
        std::vector<int> offs;
        switch (sh.t) {
            case WType::Q8_0: case WType::IQ4_XS: case WType::IQ3_XXS: case WType::IQ2_XXS: offs = {0}; break;
            case WType::Q4_K: case WType::Q5_K: offs = {0, 2}; break;
            case WType::Q6_K: offs = {208}; break;
        }
        const std::uint16_t h = maavo::quant::float_to_half(0.01f);
        for (std::size_t b = 0; b < bytes / ti.block_bytes; ++b)
            for (int o : offs) std::memcpy(&host[b * ti.block_bytes + o], &h, 2);
        src = host.data();
    }

    const std::size_t stride = (bytes + 255) & ~std::size_t(255);
    const std::size_t target = std::size_t(c.o.footprint_mib) << 20;
    int copies = (int)std::max<std::size_t>(1, (target + stride - 1) / stride);
    copies = std::min<int>(copies, 4096);
    DeviceBuffer w(stride * copies);
    for (int i = 0; i < copies; ++i) w.upload(src, bytes, stride * i);

    for (int n : {1, 2, 4, 8}) {
        if (n > 1 && c.o.quick && sh.count == 0) continue;
        std::vector<float> x(std::size_t(n) * sh.cols);
        std::mt19937 g(7);
        std::normal_distribution<float> nd;
        for (auto& v : x) v = nd(g);
        DeviceBuffer dx(x.size() * 4), dxq(xq_bytes(n, sh.cols)), dxm(xmeta_bytes(n, sh.cols)), dy(std::size_t(n) * sh.rows * 4);
        dx.upload(x.data(), x.size() * 4);
        c.K.quantize_x(dx.as<float>(), dxq.data(), dxm.data(), sh.cols, n);
        MAAVO_HIP(hipDeviceSynchronize());

        const int K = std::min(copies, 32);
        auto launch = [&](const GemvConfig& cfg, int i) {
            c.K.gemv(sh.t, static_cast<char*>(w.data()) + stride * (i % copies), sh.rows, sh.cols, dxq.data(), dxm.data(),
                     dy.as<float>(), n, nullptr, &cfg);
        };

        // autotune on the batched time
        const int ll = GemvKernels::lrow_log2(sh.t, sh.cols);
        GemvConfig best{};
        double best_us = 1e30;
        for (int rpw : {1, 2, 4})
            for (int ks : {1, 2, 4}) {
                if (ks > 1 && ll < 4) continue;
                GemvConfig cfg{rpw, ks};
                if (!c.K.has_config(sh.t, n, cfg)) continue;
                const double us = time_batched([&](int i) { launch(cfg, i); }, K, 15, 2);
                if (us < best_us) { best_us = us; best = cfg; }
            }
        const double us_b = time_batched([&](int i) { launch(best, i); }, K, c.o.reps, 5);
        const double us_s = time_single([&](int i) { launch(best, i); }, copies, c.o.reps, 5);
        Result r{sh.label, sh.t, sh.rows, sh.cols, n, best, double(bytes), us_b, us_s, copies, real};
        c.results.push_back(r);
        std::printf("%-34s %-8s %6dx%-5d N=%d  r%dk%d  batched %8.2f us  %6.1f GB/s (%5.1f%%)  single %8.2f us  [%s, %d copies]\n",
                    sh.label, ti.name, sh.rows, sh.cols, n, best.rpw, best.ks, us_b, bytes / (us_b * 1e-6) / 1e9,
                    bytes / (us_b * 1e-6) / 1e9 / kRoofline * 100.0, us_s, real ? "real" : "synthetic", copies);
        std::fflush(stdout);
    }
}

void quantize_bench(Ctx& c) {
    std::printf("\nquantize_x (F32 -> int8 + meta), batched per call:\n");
    for (int cols : {2048, 4096, 8192})
        for (int n : {1, 4, 8}) {
            std::vector<float> x(std::size_t(n) * cols, 0.5f);
            DeviceBuffer dx(x.size() * 4), dxq(xq_bytes(n, cols)), dxm(xmeta_bytes(n, cols));
            dx.upload(x.data(), x.size() * 4);
            const double us = time_batched([&](int) { c.K.quantize_x(dx.as<float>(), dxq.data(), dxm.data(), cols, n); }, 32, 50, 3);
            const double us1 = time_single([&](int) { c.K.quantize_x(dx.as<float>(), dxq.data(), dxm.data(), cols, n); }, 1, 50, 3);
            std::printf("  cols=%d N=%d: %.2f us batched, %.2f us single\n", cols, n, us, us1);
            Result r{"quantize_x", WType::Q8_0, 0, cols, n, {}, double(x.size() * 4), us, us1, 1, false};
            c.results.push_back(r);
        }
}

void write_json(const Ctx& c, const DeviceInfo& d, double roof_measured) {
    fs::create_directories(c.o.out);
    const std::string path = c.o.out + "/gemv_results.json";
    FILE* f = std::fopen(path.c_str(), "w");
    if (!f) { std::fprintf(stderr, "cannot write %s\n", path.c_str()); return; }
    std::fprintf(f, "{\n \"device\": \"%s\", \"arch\": \"%s\", \"roofline_gbps_m02\": %.1f, \"bw_read_gbps_this_run\": %.1f,\n", d.name.c_str(),
                 d.arch.c_str(), kRoofline, roof_measured);
    std::fprintf(f, " \"model\": \"%s\", \"footprint_mib\": %d, \"reps\": %d, \"act_terms\": %d,\n \"results\": [\n", c.o.model.c_str(), c.o.footprint_mib, c.o.reps, c.o.terms);
    for (std::size_t i = 0; i < c.results.size(); ++i) {
        const Result& r = c.results[i];
        std::fprintf(f,
                     "  {\"label\": \"%s\", \"type\": \"%s\", \"rows\": %d, \"cols\": %d, \"n\": %d, \"rpw\": %d, \"ks\": %d, \"bytes\": %.0f, "
                     "\"us_batched\": %.3f, \"us_single\": %.3f, \"gbps_batched\": %.2f, \"pct_roofline\": %.2f, \"copies\": %d, \"real_data\": %s}%s\n",
                     r.label.c_str(), wtype_info(r.t).name, r.rows, r.cols, r.n, r.cfg.rpw, r.cfg.ks, r.bytes, r.us_batched, r.us_single,
                     r.bytes / (r.us_batched * 1e-6) / 1e9, r.bytes / (r.us_batched * 1e-6) / 1e9 / kRoofline * 100.0, r.copies,
                     r.real_data ? "true" : "false", i + 1 < c.results.size() ? "," : "");
    }
    std::fprintf(f, " ]\n}\n");
    std::fclose(f);
    std::printf("\nwrote %s\n", path.c_str());
}

} // namespace

int main(int argc, char** argv) {
    Opts o;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", a.c_str()); std::exit(2); } return argv[++i]; };
        if (a == "--model") o.model = next();
        else if (a == "--out") o.out = next();
        else if (a == "--only") o.only = next();
        else if (a == "--reps") o.reps = std::atoi(next().c_str());
        else if (a == "--footprint-mib") o.footprint_mib = std::atoi(next().c_str());
        else if (a == "--quick") o.quick = true;
        else if (a == "--terms") o.terms = std::atoi(next().c_str());
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    if (o.model.empty()) o.model = find_model();
    try {
        DeviceInfo d = select_gfx1101();
        std::size_t fr = 0, tot = 0;
        vram_info(fr, tot);
        if (tot - fr > (std::size_t(1) << 30)) {
            std::fprintf(stderr, "unavailable: %zu MiB of VRAM in use (> 1024 MiB); refusing to benchmark\n", (tot - fr) >> 20);
            return 3;
        }
        Ctx c{GemvKernels(), Module("bench_kernels"), nullptr, o, {}};
        if (!o.model.empty()) {
            std::string err;
            c.gguf = maavo::gguf::GgufFile::open(o.model, err);
            if (!c.gguf) std::fprintf(stderr, "warning: cannot open model (%s); using synthetic weights\n", err.c_str());
        } else {
            std::fprintf(stderr, "warning: no model found; using synthetic weights\n");
        }
        std::printf("device %s %s, %d WGPs reported, VRAM used %zu MiB\nmodel: %s\n", d.name.c_str(), d.arch.c_str(), d.compute_units,
                    (tot - fr) >> 20, o.model.c_str());
        c.K.set_act_terms(o.terms);
        std::printf("activation terms: %d\n", o.terms);
        gpu_warm(c);
        const double roof = measure_roofline(c);
        std::printf("plain streaming read (bw_read, 1 GiB): %.1f GB/s (reference roofline 616 GB/s from M0.2)\n\n", roof);
        for (const Shape& sh : kShapes) {
            if (!o.only.empty() && std::string(sh.label).find(o.only) == std::string::npos) continue;
            run_shape(c, sh);
        }
        if (o.only.empty()) quantize_bench(c);
        write_json(c, d, roof);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
