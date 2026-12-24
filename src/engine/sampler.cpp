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
    gpu::DeviceBuffer scr, qst, qbuf, ent_d, inv_d;
    Ent* ent_h = nullptr;            // pinned [kMaxRows][ent_cap]
    Reply* reply_h = nullptr;       // pinned
    unsigned long long* w_h = nullptr;   // pinned [4]: State::W of the draft steps (read_draft_weight)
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
        MAAVO_HIP(hipHostMalloc(reinterpret_cast<void**>(&reply_h), sizeof(Reply), hipHostMallocDefault));
        MAAVO_HIP(hipHostMalloc(reinterpret_cast<void**>(&w_h), sizeof(*w_h) * 4, hipHostMallocDefault));
    }
    ~Impl() {
        if (ent_h) (void)hipHostFree(ent_h);
        if (reply_h) (void)hipHostFree(reply_h);
        if (w_h) (void)hipHostFree(w_h);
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

    // Pack synchronous rows consecutively. Asynchronous drafts keep a private range per step.
    int build(std::size_t offset, const std::int32_t* hist, int end, const sampling::Params& p, bool draft_row, int n_row) {
        if (!p.has_penalties()) return 0;
        sampling::build_entries(hist, end, p.penalty_last_n, c.n_vocab, tmp);
        Ent* dst = ent_h + offset;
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
    void upload_entries(std::size_t offset, std::size_t count) {
        if (count)
            MAAVO_HIP(hipMemcpyAsync(ent_d.as<Ent>() + offset, ent_h + offset, count * sizeof(Ent), hipMemcpyHostToDevice, c.stream));
    }
    void launch(SmpArgs& a) {
        void* argv[1] = {&a};
        if (c.coop) MAAVO_HIP(hipModuleLaunchCooperativeKernel(fn, wgs, 1, 1, 256, 1, 1, 0, c.stream, argv));
        else MAAVO_HIP(hipModuleLaunchKernel(fn, wgs, 1, 1, 256, 1, 1, 0, c.stream, argv, nullptr));
    }
    Reply* reply_d() { return &scr.as<Scr>()->reply; }
    void read_reply() {
        MAAVO_HIP(hipMemcpyAsync(reply_h, reply_d(), sizeof(Reply), hipMemcpyDeviceToHost, c.stream));
        MAAVO_HIP(hipStreamSynchronize(c.stream));
        if (reply_h->abort) {
            MAAVO_HIP(hipMemset(scr.data(), 0, sizeof(Scr)));
            throw std::runtime_error("sampler kernel: grid barrier timed out (abort flag set)");
        }
    }
};

GpuSampler::GpuSampler(const Config& c) : impl_(new Impl(c)) {}
GpuSampler::~GpuSampler() = default;
void GpuSampler::set_coop(bool on) { impl_->c.coop = on; }
GpuSampler::DraftBuffers GpuSampler::draft_buffers() const { return {impl_->qst.as<State>(), impl_->qbuf.as<float>(), impl_->inv_d.as<int>()}; }
void GpuSampler::fill_params(const sampling::Params& p, Prm& out) { out = Impl::make_prm(p); }

std::int32_t GpuSampler::sample_row(float* z, const sampling::Params& p, const std::int32_t* hist, int n_hist, std::uint64_t seed, std::uint64_t index) {
    Impl& I = *impl_;
    SmpArgs a{};
    a.mode = 0;
    a.nrows = 1;
    a.prm = Impl::make_prm(p);
    const int count = I.build(0, hist, n_hist, p, false, I.c.n_vocab);
    I.upload_entries(0, count);
    RowDesc& r = a.rows[0];
    r.z = z;
    r.zcopy = nullptr;
    r.n = I.c.n_vocab;
    r.n_ent = count;
    r.ent = I.ent_d.as<Ent>();
    r.st = nullptr;
    r.sample = 1;
    r.rng_index = index;
    r.rng_role = 0;
    r.out_tok = I.reply_d()->values;
    r.out_row = nullptr;
    r.idmap = nullptr;
    a.seed = seed;
    a.scr = reinterpret_cast<Scr*>(I.scr.data());
    I.launch(a);
    I.read_reply();
    return I.reply_h->values[0];
}

void GpuSampler::sample_rows(const Row* rows, int n, std::int32_t* out) {
    Impl& I = *impl_;
    if (n < 1 || n > 4) throw std::runtime_error("sampler: sample_rows takes 1..4 rows");
    SmpArgs a{};
    a.mode = 0;
    a.nrows = n;
    a.per_row = 1;
    a.prm = Impl::make_prm(*rows[0].p);   // unused with per_row
    std::size_t total = 0;
    for (int i = 0; i < n; ++i) {
        RowDesc& r = a.rows[i];
        r.z = rows[i].z;
        r.zcopy = nullptr;
        r.n = I.c.n_vocab;
        r.ent = I.ent_d.as<Ent>() + total;
        r.n_ent = I.build(total, rows[i].hist, rows[i].n_hist, *rows[i].p, false, I.c.n_vocab);
        total += r.n_ent;
        r.st = nullptr;
        r.sample = 1;
        r.rng_index = rows[i].index;
        r.rng_role = 0;
        r.out_tok = I.reply_d()->values + i;
        r.out_row = nullptr;
        r.idmap = nullptr;
        r.prm = Impl::make_prm(*rows[i].p);
        r.seed = rows[i].seed;
    }
    I.upload_entries(0, total);
    a.seed = rows[0].seed;
    a.scr = reinterpret_cast<Scr*>(I.scr.data());
    I.launch(a);
    I.read_reply();
    for (int i = 0; i < n; ++i) out[i] = I.reply_h->values[i];
}

std::int32_t* GpuSampler::remap_rows(const int* gone, int n_gone, const int* id, const int* row, int n) {
    Impl& I = *impl_;
    if (I.c.draft_rows <= 0) throw std::runtime_error("sampler: no draft vocabulary");
    for (int i = 0; i < n_gone; ++i) I.inv[static_cast<std::size_t>(gone[i])] = -1;
    for (int i = 0; i < n; ++i) I.inv[static_cast<std::size_t>(id[i])] = row[i];
    return I.inv_d.as<std::int32_t>();
}

long GpuSampler::audit_rows(const std::int32_t* want) {
    Impl& I = *impl_;
    std::vector<std::int32_t> d(I.inv.size());
    I.inv_d.download(d.data(), d.size() * 4);
    long bad = 0;
    for (std::size_t i = 0; i < d.size(); ++i) bad += (d[i] != want[i]) + (I.inv[i] != want[i]);
    return bad;
}

void GpuSampler::draft_step(int di, float* z, const sampling::Params& p, const std::int32_t* hist, int n_hist, std::uint64_t seed, std::uint64_t index) {
    Impl& I = *impl_;
    if (I.c.draft_rows <= 0) throw std::runtime_error("sampler: no draft vocabulary");
    if (di < 0 || di >= 4) throw std::runtime_error("sampler: draft step out of range");
    SmpArgs a{};
    a.mode = 0;
    a.nrows = 1;
    a.prm = Impl::make_prm(p);
    const auto offset = std::size_t(di) * I.ent_cap;
    const int count = I.build(offset, hist, n_hist, p, true, I.c.draft_rows);
    I.upload_entries(offset, count);
    RowDesc& r = a.rows[0];
    r.z = z;
    r.zcopy = I.qbuf.as<float>() + std::size_t(di) * I.c.draft_rows;
    r.n = I.c.draft_rows;
    r.n_ent = count;
    r.ent = I.ent_d.as<Ent>() + offset;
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

void GpuSampler::read_draft_weight(int di) {
    if (di < 0 || di >= 4) throw std::runtime_error("sampler: draft step out of range");
    Impl& I = *impl_;
    MAAVO_HIP(hipMemcpyAsync(I.w_h + di, reinterpret_cast<const std::uint8_t*>(I.qst.data()) + sizeof(State) * std::size_t(di) + offsetof(State, W), sizeof(*I.w_h), hipMemcpyDeviceToHost, I.c.stream));
}
double GpuSampler::draft_max_prob(int di) const {
    const unsigned long long w = impl_->w_h[di];   // greedy: 1
    return w <= 1 ? 1.0 : static_cast<double>(sampling::weight_of(1.f)) / static_cast<double>(w);
}

GpuSampler::Verify GpuSampler::verify(int k, float* z, const sampling::Params& p, const std::int32_t* hist, int n_hist, const std::int32_t* drafts, std::uint64_t seed, std::uint64_t index0) {
    Impl& I = *impl_;
    if (k < 1 || k > 3) throw std::runtime_error("sampler: verify needs 1..3 drafts");
    SmpArgs a{};
    a.mode = 1;
    a.nrows = k + 1;
    a.prm = Impl::make_prm(p);
    if (p.has_penalties()) {
        std::size_t total = 0;
        prepare_penalty_history(I.hist_ext, p, hist, n_hist, k);
        for (int j = 0; j <= k; ++j) {
            if (j) I.hist_ext.push_back(drafts[j - 1]);
            RowDesc& r = a.rows[j];
            r.ent = I.ent_d.as<Ent>() + total;
            r.n_ent = I.build(total, I.hist_ext.data(), static_cast<int>(I.hist_ext.size()), p, false, I.c.n_vocab);
            total += r.n_ent;
        }
        I.upload_entries(0, total);
    }
    for (int j = 0; j <= k; ++j) {
        RowDesc& r = a.rows[j];
        r.z = z + std::size_t(j) * I.c.n_vocab;
        r.zcopy = nullptr;
        r.n = I.c.n_vocab;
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
    a.out = I.reply_d()->values;
    a.scr = reinterpret_cast<Scr*>(I.scr.data());
    I.launch(a);
    I.read_reply();
    Verify v;
    v.accepted = I.reply_h->values[0];
    v.token = I.reply_h->values[1];
    v.residual_empty = I.reply_h->values[2] != 0;
    if (v.residual_empty) ++resid_empty_;
    return v;
}

} // namespace maavo::engine
