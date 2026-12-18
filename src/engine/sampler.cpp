#include "engine/sampler.h"
#include "engine/sampler_history.h"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <string>

#include "kernels/hip/sampler_params.h"

namespace maavo::engine {

using namespace maavo_smp;

struct GpuSampler::Impl {
    Config c;
    gpu::Module mod{"sampler"};
    hipFunction_t fn = nullptr;
    gpu::DeviceBuffer scr, qst, qbuf, ent_d, inv_d, out_d;
    Ent* ent_h = nullptr;            // pinned [kMaxRows][ent_cap]
    int* out_h = nullptr;            // pinned [8]: out[0..2], [3] abort flag
    int ent_cap = 0;
    std::vector<std::int32_t> inv;   // token -> draft row or -1
    std::vector<std::int32_t> hist_ext;
    std::vector<sampling::Entry> tmp;
    int wgs = 60;

    explicit Impl(const Config& cfg) : c(cfg) {
        fn = mod.function("smp_run");
        wgs = std::min(std::max(c.wgs, 1), kMaxWg);
        if (c.n_vocab % 4 != 0) throw std::runtime_error("sampler: n_vocab must be a multiple of 4");
        if (c.draft_rows % 4 != 0) throw std::runtime_error("sampler: draft_rows must be a multiple of 4");
        scr.alloc(sizeof(Scr));
        scr.zero();
        qst.alloc(sizeof(State) * 4);
        qst.zero();
        if (c.draft_rows > 0) {
            qbuf.alloc(std::size_t(4) * c.draft_rows * 4);
            qbuf.zero();
            inv.assign(static_cast<std::size_t>(c.n_vocab), -1);
            for (int i = 0; i < c.draft_rows; ++i) {
                const int tok = c.idmap ? c.idmap[i] : i;
                if (tok < 0 || tok >= c.n_vocab) throw std::runtime_error("sampler: draft vocabulary id out of range");
                inv[static_cast<std::size_t>(tok)] = i;
            }
            inv_d.alloc(inv.size() * 4);
            inv_d.upload(inv.data(), inv.size() * 4);
        }
        ent_cap = c.max_ctx + 16;
        ent_d.alloc(std::size_t(kMaxRows) * ent_cap * sizeof(Ent));
        MAAVO_HIP(hipHostMalloc(reinterpret_cast<void**>(&ent_h), std::size_t(kMaxRows) * ent_cap * sizeof(Ent), hipHostMallocDefault));
        MAAVO_HIP(hipHostMalloc(reinterpret_cast<void**>(&out_h), 8 * sizeof(int), hipHostMallocDefault));
        out_d.alloc(8 * sizeof(int));
        out_d.zero();
    }
    ~Impl() {
        if (ent_h) (void)hipHostFree(ent_h);
        if (out_h) (void)hipHostFree(out_h);
    }

    static Prm make_prm(const sampling::Params& p) {
        Prm q{};
        q.greedy = p.greedy();
        q.invT = p.greedy() ? 1.f : 1.0f / p.temperature;
        q.min_p = std::min(std::max(p.min_p, 0.f), 1.f);
        q.top_p = p.top_p;
        q.top_k = p.top_k;
        q.tlast = p.temperature_last;
        q.has_pen = p.has_penalties();
        q.rep = p.repeat_penalty;
        q.pres = p.presence_penalty;
        q.freq = p.frequency_penalty;
        return q;
    }

    // Builds the penalty entries of one row into slot `slot` of the pinned staging area; draft rows map tokens to head rows. Returns the entry count.
    int build(int slot, const std::int32_t* hist, int end, const sampling::Params& p, bool draft_row, int n_row) {
        if (!p.has_penalties()) return 0;
        sampling::build_entries(hist, end, p.penalty_last_n, c.n_vocab, tmp);
        Ent* dst = ent_h + std::size_t(slot) * ent_cap;
        int n = 0;
        for (const sampling::Entry& e : tmp) {
            int idx = e.idx;
            if (draft_row) { idx = inv[static_cast<std::size_t>(idx)]; if (idx < 0) continue; }
            if (idx >= n_row) continue;
            if (n >= ent_cap) throw std::runtime_error("sampler: more penalty entries than the context holds");
            dst[n++] = {idx, e.count};
        }
        return n;
    }
    void upload_entries(const int* counts, int nslots) {
        for (int s = 0; s < nslots; ++s)
            if (counts[s] > 0)
                MAAVO_HIP(hipMemcpyAsync(ent_d.as<Ent>() + std::size_t(s) * ent_cap, ent_h + std::size_t(s) * ent_cap, std::size_t(counts[s]) * sizeof(Ent), hipMemcpyHostToDevice, c.stream));
    }
    void launch(SmpArgs& a) {
        void* argv[1] = {&a};
        if (c.coop) MAAVO_HIP(hipModuleLaunchCooperativeKernel(fn, wgs, 1, 1, 256, 1, 1, 0, c.stream, argv));
        else MAAVO_HIP(hipModuleLaunchKernel(fn, wgs, 1, 1, 256, 1, 1, 0, c.stream, argv, nullptr));
    }
    void check_abort() {
        unsigned ab = 0;
        MAAVO_HIP(hipMemcpyAsync(&ab, static_cast<char*>(scr.data()) + offsetof(Scr, abort), 4, hipMemcpyDeviceToHost, c.stream));
        MAAVO_HIP(hipStreamSynchronize(c.stream));
        if (ab) {
            MAAVO_HIP(hipMemset(scr.data(), 0, sizeof(Scr)));
            throw std::runtime_error("sampler kernel: grid barrier timed out (abort flag set)");
        }
    }
};

GpuSampler::GpuSampler(const Config& c) : impl_(new Impl(c)) {}
GpuSampler::~GpuSampler() = default;

std::int32_t GpuSampler::sample_row(float* z, const sampling::Params& p, const std::int32_t* hist, int n_hist, std::uint64_t seed, std::uint64_t index) {
    Impl& I = *impl_;
    SmpArgs a{};
    a.mode = 0;
    a.nrows = 1;
    a.prm = Impl::make_prm(p);
    int cnt[1];
    cnt[0] = I.build(0, hist, n_hist, p, false, I.c.n_vocab);
    I.upload_entries(cnt, 1);
    RowDesc& r = a.rows[0];
    r.z = z;
    r.zcopy = nullptr;
    r.n = I.c.n_vocab;
    r.n_ent = cnt[0];
    r.ent = I.ent_d.as<Ent>();
    r.st = nullptr;
    r.sample = 1;
    r.rng_index = index;
    r.rng_role = 0;
    r.out_tok = I.out_d.as<int>();
    r.out_row = nullptr;
    r.idmap = nullptr;
    a.seed = seed;
    a.scr = reinterpret_cast<Scr*>(I.scr.data());
    I.launch(a);
    MAAVO_HIP(hipMemcpyAsync(I.out_h, I.out_d.data(), 4, hipMemcpyDeviceToHost, I.c.stream));
    I.check_abort();
    return I.out_h[0];
}

void GpuSampler::sample_rows(const Row* rows, int n, std::int32_t* out) {
    Impl& I = *impl_;
    if (n < 1 || n > 4) throw std::runtime_error("sampler: sample_rows takes 1..4 rows");
    SmpArgs a{};
    a.mode = 0;
    a.nrows = n;
    a.per_row = 1;
    a.prm = Impl::make_prm(*rows[0].p);   // unused with per_row
    int cnt[kMaxRows] = {};
    for (int i = 0; i < n; ++i) cnt[i] = I.build(i, rows[i].hist, rows[i].n_hist, *rows[i].p, false, I.c.n_vocab);
    I.upload_entries(cnt, n);
    for (int i = 0; i < n; ++i) {
        RowDesc& r = a.rows[i];
        r.z = rows[i].z;
        r.zcopy = nullptr;
        r.n = I.c.n_vocab;
        r.n_ent = cnt[i];
        r.ent = I.ent_d.as<Ent>() + std::size_t(i) * I.ent_cap;
        r.st = nullptr;
        r.sample = 1;
        r.rng_index = rows[i].index;
        r.rng_role = 0;
        r.out_tok = I.out_d.as<int>() + i;
        r.out_row = nullptr;
        r.idmap = nullptr;
        r.prm = Impl::make_prm(*rows[i].p);
        r.seed = rows[i].seed;
    }
    a.seed = rows[0].seed;
    a.scr = reinterpret_cast<Scr*>(I.scr.data());
    I.launch(a);
    MAAVO_HIP(hipMemcpyAsync(I.out_h, I.out_d.data(), std::size_t(n) * 4, hipMemcpyDeviceToHost, I.c.stream));
    I.check_abort();
    for (int i = 0; i < n; ++i) out[i] = I.out_h[i];
}

void GpuSampler::draft_step(int di, float* z, const sampling::Params& p, const std::int32_t* hist, int n_hist, std::uint64_t seed, std::uint64_t index) {
    Impl& I = *impl_;
    if (I.c.draft_rows <= 0) throw std::runtime_error("sampler: no draft vocabulary");
    if (di < 0 || di >= 4) throw std::runtime_error("sampler: draft step out of range");
    SmpArgs a{};
    a.mode = 0;
    a.nrows = 1;
    a.prm = Impl::make_prm(p);
    int cnt[kMaxRows] = {};
    cnt[di] = I.build(di, hist, n_hist, p, true, I.c.draft_rows);
    I.upload_entries(cnt, di + 1);
    RowDesc& r = a.rows[0];
    r.z = z;
    r.zcopy = I.qbuf.as<float>() + std::size_t(di) * I.c.draft_rows;
    r.n = I.c.draft_rows;
    r.n_ent = cnt[di];
    r.ent = I.ent_d.as<Ent>() + std::size_t(di) * I.ent_cap;
    r.st = I.qst.as<State>() + di;
    r.sample = 1;
    r.rng_index = index;
    r.rng_role = 1;
    r.out_tok = I.c.d_tok + di;
    r.out_row = I.c.d_row + di;
    r.idmap = I.c.idmap_dev;
    a.seed = seed;
    a.scr = reinterpret_cast<Scr*>(I.scr.data());
    I.launch(a);
}

GpuSampler::Verify GpuSampler::verify(int k, float* z, const sampling::Params& p, const std::int32_t* hist, int n_hist, const std::int32_t* drafts, std::uint64_t seed, std::uint64_t index0) {
    Impl& I = *impl_;
    if (k < 1 || k > 3) throw std::runtime_error("sampler: verify needs 1..3 drafts");
    SmpArgs a{};
    a.mode = 1;
    a.nrows = k + 1;
    a.prm = Impl::make_prm(p);
    int cnt[kMaxRows] = {};
    if (p.has_penalties()) {
        prepare_penalty_history(I.hist_ext, p, hist, n_hist, k);
        for (int j = 0; j <= k; ++j) {
            if (j) I.hist_ext.push_back(drafts[j - 1]);
            cnt[j] = I.build(j, I.hist_ext.data(), static_cast<int>(I.hist_ext.size()), p, false, I.c.n_vocab);
        }
        I.upload_entries(cnt, k + 1);
    }
    for (int j = 0; j <= k; ++j) {
        RowDesc& r = a.rows[j];
        r.z = z + std::size_t(j) * I.c.n_vocab;
        r.zcopy = nullptr;
        r.n = I.c.n_vocab;
        r.n_ent = cnt[j];
        r.ent = I.ent_d.as<Ent>() + std::size_t(j) * I.ent_cap;
        r.st = nullptr;
        r.sample = 0;
    }
    a.k = k;
    a.dtok = I.c.d_tok;
    a.drow = I.c.d_row;
    a.qst = I.qst.as<State>();
    a.inv_map = I.inv_d.as<int>();
    a.seed = seed;
    a.index0 = index0;
    a.out = I.out_d.as<int>();
    a.scr = reinterpret_cast<Scr*>(I.scr.data());
    I.launch(a);
    MAAVO_HIP(hipMemcpyAsync(I.out_h, I.out_d.data(), 12, hipMemcpyDeviceToHost, I.c.stream));
    I.check_abort();
    Verify v;
    v.accepted = I.out_h[0];
    v.token = I.out_h[1];
    v.residual_empty = I.out_h[2] != 0;
    if (v.residual_empty) ++resid_empty_;
    return v;
}

} // namespace maavo::engine
