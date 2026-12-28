// MoE decode kernel benchmark (M3.1): 8 experts per token, N = 1, 2, 4, 8 tokens, real UD-IQ4_XS experts.
// Method: 4 consecutive layers (1.7 GB of experts, >> the 64 MiB Infinity Cache) are uploaded; every call uses
// a different layer and a different random expert set, so consecutive calls do not share cached experts.
// "random": each token draws 8 distinct experts of 256. "overlap": the N tokens of the window share 6 of their
// 8 experts (the union is read once). batched = K calls back to back between two events / K; single = one call.
// Bytes counted = unique expert bytes actually read (union x 1.70 MB) -- see the JSON "bytes" field.
#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "core/gguf/gguf.h"
#include "gpu/device.h"
#include "models/qwen4/engine/moe.h"

namespace fs = std::filesystem;
using namespace maavo::gpu;

static std::string find_model() {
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

static double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

int main(int argc, char** argv) {
    std::string out = "bench/results/m3.1";
    int reps = 60;
    std::string model = find_model();
    int terms = 2;   // activation terms: 2 (M2.4 default) or 1 (single-term A/B)
    for (int i = 1; i + 1 < argc; i += 2) {
        std::string a = argv[i];
        if (a == "--out") out = argv[i + 1];
        else if (a == "--reps") reps = std::atoi(argv[i + 1]);
        else if (a == "--model") model = argv[i + 1];
        else if (a == "--terms") terms = std::atoi(argv[i + 1]);
    }
    try {
        DeviceInfo d = select_gfx1101();
        std::size_t fr, tot;
        vram_info(fr, tot);
        if (tot - fr > (std::size_t(1) << 30)) { std::fprintf(stderr, "unavailable: %zu MiB VRAM in use\n", (tot - fr) >> 20); return 3; }
        if (model.empty()) { std::fprintf(stderr, "unavailable: no UD-IQ4_XS model file\n"); return 3; }
        std::string err;
        auto g = maavo::gguf::GgufFile::open(model, err);
        if (!g) { std::fprintf(stderr, "cannot open model: %s\n", err.c_str()); return 3; }
        const int L = 4;
        const std::size_t gb = 142606336 / 256, db = 150994944 / 256;
        std::vector<DeviceBuffer> gate(L), up(L), down(L);
        for (int l = 0; l < L; ++l) {
            auto up_t = [&](const char* nm, DeviceBuffer& b) {
                const auto* t = g->find_tensor("blk." + std::to_string(l) + ".ffn_" + nm + "_exps.weight");
                b.alloc(t->n_bytes);
                b.upload(t->data, t->n_bytes);
            };
            up_t("gate", gate[l]); up_t("up", up[l]); up_t("down", down[l]);
        }
        std::vector<DeviceBuffer> tabs(L);
        for (int l = 0; l < L; ++l) {
            std::vector<ExpertPtrsHost> t(256);
            for (int e = 0; e < 256; ++e)
                t[e] = {static_cast<char*>(gate[l].data()) + e * gb, static_cast<char*>(up[l].data()) + e * gb, static_cast<char*>(down[l].data()) + e * db};
            tabs[l].alloc(sizeof(ExpertPtrsHost) * 256);
            tabs[l].upload(t.data(), sizeof(ExpertPtrsHost) * 256);
        }
        GemvKernels K;
        MoeKernels M;
        K.set_act_terms(terms);
        M.set_act_terms(terms);
        std::mt19937 rng(3);
        FILE* f = std::fopen((out + "/moe_results.json").c_str(), "w");
        std::fprintf(f, "{\"device\": \"%s\", \"layers_rotated\": %d, \"act_terms\": %d, \"results\": [\n", d.name.c_str(), L, terms);
        bool first = true;
        for (const char* mode : {"random", "overlap"})
            for (int n : {1, 2, 4, 8}) {
                if (n == 1 && std::string(mode) == "overlap") continue;
                const int KC = 16;
                std::vector<int> ids(std::size_t(KC) * n * 8);
                std::vector<float> w(ids.size(), 0.125f);
                double union_sum = 0;
                for (int c = 0; c < KC; ++c) {
                    std::vector<int> base;
                    {
                        std::set<int> s;
                        while (s.size() < 8) s.insert(rng() % 256);
                        base.assign(s.begin(), s.end());
                    }
                    std::set<int> uni;
                    for (int t = 0; t < n; ++t) {
                        std::set<int> sel;
                        if (std::string(mode) == "overlap")
                            for (int j = 0; j < 6; ++j) sel.insert(base[j]);
                        while (sel.size() < 8) sel.insert(rng() % 256);
                        std::vector<int> v(sel.begin(), sel.end());
                        std::shuffle(v.begin(), v.end(), rng);
                        for (int k = 0; k < 8; ++k) { ids[(std::size_t(c) * n + t) * 8 + k] = v[k]; uni.insert(v[k]); }
                    }
                    union_sum += uni.size();
                }
                const double uni_avg = union_sum / KC;
                DeviceBuffer dids(ids.size() * 4), dw(w.size() * 4), dx(std::size_t(n) * 2048 * 4), dxq(xq_bytes(n, 2048)), dxm(xmeta_bytes(n, 2048)),
                    dout(std::size_t(n) * 2048 * 4), dh(MoeKernels::h_bytes(n)), dpart(MoeKernels::part_bytes(n));
                dids.upload(ids.data(), ids.size() * 4);
                dw.upload(w.data(), w.size() * 4);
                std::vector<float> x(std::size_t(n) * 2048);
                std::normal_distribution<float> nd;
                for (auto& v : x) v = nd(rng);
                dx.upload(x.data(), x.size() * 4);
                K.quantize_x(dx.as<float>(), dxq.data(), dxm.data(), 2048, n);
                int best_rg = 1, best_rd = 1;
                double best = 1e30;
                auto call = [&](int c, int rg, int rd) {
                    M.run(MoeKind::IQ4XS_Q4K, reinterpret_cast<const ExpertPtrsHost*>(tabs[c % L].data()), dids.as<int>() + std::size_t(c) * n * 8,
                          dw.as<float>() + std::size_t(c) * n * 8, dxq.data(), dxm.data(), dh.as<float>(), dpart.as<float>(), dout.as<float>(), n, nullptr, rg, rd);
                };
                auto tb = [&](int rg, int rd, int nrep) {
                    Event a, b;
                    for (int c = 0; c < KC; ++c) call(c, rg, rd);
                    MAAVO_HIP(hipDeviceSynchronize());
                    std::vector<double> t;
                    for (int r = 0; r < nrep; ++r) {
                        a.record();
                        for (int c = 0; c < KC; ++c) call(c, rg, rd);
                        b.record();
                        b.sync();
                        t.push_back(b.since(a) * 1000.0 / KC);
                    }
                    return median(t);
                };
                for (int rg : {1, 2}) for (int rd : {1, 2}) { double t = tb(rg, rd, 10); if (t < best) { best = t; best_rg = rg; best_rd = rd; } }
                const double us_b = tb(best_rg, best_rd, reps);
                std::vector<double> ts;
                Event a, b;
                for (int r = 0; r < reps; ++r) { a.record(); call(r % KC, best_rg, best_rd); b.record(); b.sync(); ts.push_back(b.since(a) * 1000.0); }
                const double us_s = median(ts);
                const double bytes = uni_avg * (2.0 * gb + db);
                std::printf("moe %-8s N=%d gu_r%d down_r%d  union %.1f experts  batched %7.2f us (%.1f GB/s on unique bytes)  single %7.2f us\n", mode, n, best_rg,
                            best_rd, uni_avg, us_b, bytes / (us_b * 1e-6) / 1e9, us_s);
                std::fprintf(f, "%s {\"kind\": \"iq4xs_q4k\", \"mode\": \"%s\", \"n\": %d, \"gu_rpw\": %d, \"down_rpw\": %d, \"avg_union_experts\": %.2f, \"bytes\": %.0f, \"us_batched\": %.3f, \"us_single\": %.3f, \"gbps_unique\": %.1f}\n",
                             first ? "" : ",", mode, n, best_rg, best_rd, uni_avg, bytes, us_b, us_s, bytes / (us_b * 1e-6) / 1e9);
                first = false;
            }
        std::fprintf(f, "]}\n");
        std::fclose(f);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
