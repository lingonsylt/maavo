// Several sessions in one window pass.
#include "models/qwen4/engine/engine_impl.h"

namespace maavo::engine {

// ---- multi-session window ------------------------------------------------------------------------------------------------------------------------------------
// Descriptor slot 0 is the live sequence: its recurrent state is the engine's (kRing slots) and its KV view is flat (the per-layer regions, row = position). Slots 1..S are the
// secondaries: recurrent states with R slots in ms.rings, KV in pages of the pool. A page is [K 1024 rows | V 1024 rows | idx 1024 x 256 B | pooled 256 x 256 B] (rows of 512 x esz bytes;
// the page size is a whole number of rows), the int8 scales of a K / V row live in two side arrays indexed by the row's pool-wide index (decode_params.h, PKv).
void Engine::Impl::ms_setup(int S, int R, std::size_t pool_bytes) {
    using namespace maavo_pk;
    const int n_bind = static_cast<int>(layers.size());
    const bool i8 = opt.kv_int8 != 0;
    const std::size_t esz = i8 ? 1 : 2;
    ms.rowb = 512 * esz;
    ms.page_bytes = 2048 * ms.rowb + std::size_t(kMsPage) * 256 + std::size_t(kMsPage / 4) * 256;
    ms.page_bytes = (ms.page_bytes + ms.rowb - 1) / ms.rowb * ms.rowb;
    ms.npages = static_cast<int>(pool_bytes / ms.page_bytes);
    if (ms.npages < 1) throw std::runtime_error("unavailable: ms_configure: the pool holds no page (" + std::to_string(ms.page_bytes) + " bytes per page)");
    ms.nq = static_cast<int>(kv_layer.size());
    ms.maxpg = (opt.max_ctx + kMsPage - 1) / kMsPage;
    const std::size_t rec_bytes = Recurrent::bytes(rec.blocks(), R, true);   // of a session
    ms.ring_bytes = S * rec_bytes;
    const std::size_t mK = ms.page_bytes / ms.rowb;
    std::size_t free_b = 0, tot = 0;
    gpu::vram_info(free_b, tot);
    const std::size_t need = ms.ring_bytes + std::size_t(ms.npages) * ms.page_bytes + (i8 ? std::size_t(ms.npages) * mK * 8 : 0) + (64ull << 20);
    if (need > free_b)
        throw std::runtime_error("unavailable: ms_configure needs " + std::to_string(need >> 20) + " MiB of VRAM (rings " + std::to_string(ms.ring_bytes >> 20) + " MiB, pool " +
                                 std::to_string((std::size_t(ms.npages) * ms.page_bytes) >> 20) + " MiB), " + std::to_string(free_b >> 20) + " MiB free");
    for (int n = 1; n <= kMsTokens; ++n)
        if (!ms.window[n - 1]) ms.window[n - 1] = std::make_unique<DecodeObject>("decode_window_ms" + std::to_string(n), "decode_window_ms", trunk.g);
    ms.rings.alloc(ms.ring_bytes);
    MAAVO_HIP(hipMemset(ms.rings.data(), 0, ms.ring_bytes));
    ms.pool.alloc(std::size_t(ms.npages) * ms.page_bytes);
    MAAVO_HIP(hipMemset(ms.pool.data(), 0, ms.pool.size()));
    if (i8) {
        ms.scales.alloc(std::size_t(ms.npages) * mK * 8);   // Ks then Vs: [rows][2] F16 each
        MAAVO_HIP(hipMemset(ms.scales.data(), 0, ms.scales.size()));
    } else {
        ms.scales.release();
    }
    ms.pt_host.assign(std::size_t(kMsSlots) * ms.nq * ms.maxpg, 0);
    ms.pt.alloc(ms.pt_host.size() * 4);
    MAAVO_HIP(hipMemset(ms.pt.data(), 0, ms.pt.size()));
    ms.hprev.alloc(std::size_t(kMsSlots) * HD * 4);
    MAAVO_HIP(hipMemset(ms.hprev.data(), 0, ms.hprev.size()));
    ms.desc.alloc(sizeof(PSessDesc) * kMsSlots + sizeof(PState) * std::size_t(kMsSlots) * n_bind);
    ms.free_pages.clear();
    for (int p = ms.npages - 1; p >= 0; --p) ms.free_pages.push_back(p);
    ms.sess.assign(kMsSlots, MsSess{});
    for (MsSess& m : ms.sess) m.pages.assign(ms.nq, {});
    for (int s = 1; s <= S; ++s) ms.sess[s].rec.place(ms.rings.as<std::uint8_t>() + (s - 1) * rec_bytes, rec.blocks(), R, true);
    ms.S = S;
    ms.R = R;
    ms.on = true;
    ms_desc_upload();
    if (opt.verbose)
        std::fprintf(stderr, "engine: multi-session window: %d secondaries, ring %d (%.1f MiB), page pool %d pages of %zu B (%.1f MiB, %s KV)\n", S, R, ms.ring_bytes / 1048576.0, ms.npages,
                     ms.page_bytes, std::size_t(ms.npages) * ms.page_bytes / 1048576.0, i8 ? "int8" : "F16");
}
void Engine::Impl::ms_desc_upload() {
    using namespace maavo_pk;
    const int n_bind = static_cast<int>(layers.size());
    std::vector<std::uint8_t> blob(ms.desc.size(), 0);
    PSessDesc* d = reinterpret_cast<PSessDesc*>(blob.data());
    PState* sl = reinterpret_cast<PState*>(blob.data() + sizeof(PSessDesc) * kMsSlots);
    PState* sl_dev = reinterpret_cast<PState*>(ms.desc.as<std::uint8_t>() + sizeof(PSessDesc) * kMsSlots);
    std::uint8_t* pool = ms.pool.as<std::uint8_t>();
    const std::size_t mK = ms.page_bytes / ms.rowb, mI = ms.page_bytes / 256;
    for (int s = 0; s <= ms.S; ++s) {
        const Recurrent& r = s == 0 ? rec : ms.sess[s].rec;
        d[s].R = s == 0 ? kRing : ms.R;
        d[s].ple_hist = r.history();
        d[s].L = sl_dev + std::size_t(s) * n_bind;
        int qi = 0;
        for (int il = 0; il < n_bind; ++il) {
            const LayerW& Lw = layers[il];
            PState& e = sl[std::size_t(s) * n_bind + il];
            if (Lw.gdn) {
                e = r.of_block(Lw.gdn_index);
                continue;
            }
            PKv& v = e.kv;
            if (s == 0) {
                v = flat_kv(Lw);
            } else {
                v.pt = ms.pt.as<int>() + (std::size_t(s) * ms.nq + qi) * ms.maxpg;
                v.K = pool;
                v.V = pool + 1024 * ms.rowb;
                v.idx = reinterpret_cast<std::uint16_t*>(pool + 2048 * ms.rowb);
                v.pooled = reinterpret_cast<std::uint16_t*>(pool + 2048 * ms.rowb + std::size_t(kMsPage) * 256);
                if (ms.scales.data()) {
                    v.Ks = ms.scales.as<std::uint16_t>();
                    v.Vs = ms.scales.as<std::uint16_t>() + std::size_t(ms.npages) * mK * 2;
                }
                v.mK = static_cast<int>(mK);
                v.mI = static_cast<int>(mI);
                v.mP = static_cast<int>(mI);
            }
            ++qi;
        }
    }
    MAAVO_HIP(hipMemcpy(ms.desc.data(), blob.data(), blob.size(), hipMemcpyHostToDevice));
}
int Engine::ms_append_pages(int sid, int n) const {
    return impl_->ms_append_pages(sid, n);
}

int Engine::Impl::ms_append_pages(int sid, int n) const {
    if (!ms.on || sid < 0 || sid > ms.S || (sid && !ms.sess[sid].used))
        throw std::runtime_error("eval_ms: invalid session");
    const int start = sid ? ms.sess[sid].n_past : n_past;
    if (n < 1 || n > opt.max_ctx - start) throw std::runtime_error("eval_ms: run exceeds max_ctx " + std::to_string(opt.max_ctx));
    if (!sid) return 0;
    const int want = (start + n + maavo_pk::kMsPage - 1) / maavo_pk::kMsPage;
    int pages = 0;
    for (int qi = 0; qi < ms.nq; ++qi)
        if (kv_layer[qi] != static_cast<int>(cfg.n_layer))
            pages += std::max(0, want - static_cast<int>(ms.sess[sid].pages[qi].size()));
    return pages;
}

// pages of KV layer qi of session sid for positions [0, npos): taken from the free list and zeroed (the attention pads a tile with a written cell, but nothing reads stale bytes this way)
void Engine::Impl::ms_pages_ensure(int sid, int qi, int npos) {
    std::vector<int>& pg = ms.sess[sid].pages[qi];
    const int want = (npos + maavo_pk::kMsPage - 1) / maavo_pk::kMsPage;
    if (want > ms.maxpg) throw std::runtime_error("positions up to " + std::to_string(npos - 1) + " exceed max_ctx " + std::to_string(opt.max_ctx));
    while (static_cast<int>(pg.size()) < want) {
        if (ms.free_pages.empty())
            throw std::runtime_error("unavailable: the multi-session page pool is full (" + std::to_string(ms.npages) + " pages of " + std::to_string(ms.page_bytes) + " bytes)");
        const int p = ms.free_pages.back();
        dev_zero(ms.pool.as<std::uint8_t>() + std::size_t(p) * ms.page_bytes, ms.page_bytes);
        if (ms.scales.data()) {
            const std::size_t mK = ms.page_bytes / ms.rowb;
            MAAVO_HIP(hipMemsetAsync(ms.scales.as<std::uint16_t>() + std::size_t(p) * mK * 2, 0, mK * 4, stream));
            MAAVO_HIP(hipMemsetAsync(ms.scales.as<std::uint16_t>() + (std::size_t(ms.npages) + std::size_t(p)) * mK * 2, 0, mK * 4, stream));
        }
        pg.push_back(p);
        ms.free_pages.pop_back();
        ms.pt_host[(std::size_t(sid) * ms.nq + qi) * ms.maxpg + pg.size() - 1] = p;
        ms.sess[sid].pt_dirty = true;
    }
}
void Engine::Impl::ms_pt_upload(int sid) {
    const std::size_t off = std::size_t(sid) * ms.nq * ms.maxpg;
    MAAVO_HIP(hipMemcpy(ms.pt.as<int>() + off, ms.pt_host.data() + off, std::size_t(ms.nq) * ms.maxpg * 4, hipMemcpyHostToDevice));
    ms.sess[sid].pt_dirty = false;
}
void Engine::Impl::ms_free_pages(int sid) {
    MsSess& m = ms.sess[sid];
    for (std::vector<int>& pg : m.pages) {
        for (int p : pg) ms.free_pages.push_back(p);
        pg.clear();
    }
    std::fill(ms.pt_host.begin() + std::ptrdiff_t(sid) * ms.nq * ms.maxpg, ms.pt_host.begin() + std::ptrdiff_t(sid + 1) * ms.nq * ms.maxpg, 0);
}
// rows [0, rows) of KV layer qi between the live sequence's flat regions and the pages of session sid (async on the stream; the caller syncs). Pooled keys: the complete blocks only.
void Engine::Impl::ms_copy_kv(int sid, int qi, int rows, bool to_sess) {
    using namespace maavo_pk;
    const LayerW& Lw = layers[kv_layer[qi]];
    const std::vector<int>& pg = ms.sess[sid].pages[qi];
    const std::size_t mK = ms.page_bytes / ms.rowb;
    auto cp = [&](void* flat, std::uint8_t* paged, std::size_t n) {
        if (n == 0) return;
        if (to_sess) MAAVO_HIP(hipMemcpyAsync(paged, flat, n, hipMemcpyDeviceToDevice, stream));
        else MAAVO_HIP(hipMemcpyAsync(flat, paged, n, hipMemcpyDeviceToDevice, stream));
    };
    for (int k = 0; k * kMsPage < rows; ++k) {
        if (k >= static_cast<int>(pg.size())) throw std::logic_error("ms_copy_kv: page missing");
        const int r0 = k * kMsPage, nr = std::min(kMsPage, rows - r0);
        std::uint8_t* P = ms.pool.as<std::uint8_t>() + std::size_t(pg[k]) * ms.page_bytes;
        cp(reinterpret_cast<std::uint8_t*>(Lw.Kc) + std::size_t(r0) * ms.rowb, P, std::size_t(nr) * ms.rowb);
        cp(reinterpret_cast<std::uint8_t*>(Lw.Vc) + std::size_t(r0) * ms.rowb, P + 1024 * ms.rowb, std::size_t(nr) * ms.rowb);
        const int b0 = r0 / 4, b1 = (r0 + nr) / 4;   // complete pooled blocks of this page. The rows behind them still need their raw keys
        cp(reinterpret_cast<std::uint8_t*>(Lw.idxraw) + std::size_t(b1) * 1024, P + 2048 * ms.rowb + std::size_t(b1 - b0) * 1024, std::size_t(r0 + nr - b1 * 4) * 256);
        cp(reinterpret_cast<std::uint8_t*>(Lw.pooled) + std::size_t(b0) * 256, P + 2048 * ms.rowb + std::size_t(kMsPage) * 256, std::size_t(b1 - b0) * 256);
        if (ms.scales.data()) {
            std::uint8_t* ks = ms.scales.as<std::uint8_t>() + std::size_t(pg[k]) * mK * 4;
            std::uint8_t* vs = ms.scales.as<std::uint8_t>() + (std::size_t(ms.npages) * mK + std::size_t(pg[k]) * mK) * 4;
            cp(reinterpret_cast<std::uint8_t*>(Lw.Ks) + std::size_t(r0) * 4, ks, std::size_t(nr) * 4);
            cp(reinterpret_cast<std::uint8_t*>(Lw.Vs) + std::size_t(r0) * 4, vs, std::size_t(nr) * 4);
        }
    }
}

bool Engine::ms_configure(int sessions, int ring, std::size_t pool_bytes, std::string& error) {
    Impl& I = *impl_;
    try {
        if (I.opt.exec != ExecMode::Window) throw std::runtime_error("unavailable: the multi-session window needs the window exec mode");
        if (sessions < 1 || sessions >= maavo_pk::kMsSlots) throw std::runtime_error("ms_configure: sessions 1.." + std::to_string(maavo_pk::kMsSlots - 1));
        if (ring < 2 || ring > maavo_pk::kRing) throw std::runtime_error("ms_configure: ring 2.." + std::to_string(maavo_pk::kRing));
        if (I.ms.on && I.ms.S == sessions && I.ms.R == ring && std::size_t(I.ms.npages) * I.ms.page_bytes == pool_bytes / I.ms.page_bytes * I.ms.page_bytes) return true;
        if (I.ms.on)
            for (int s = 1; s <= I.ms.S; ++s)
                if (I.ms.sess[s].used) throw std::runtime_error("ms_configure: secondary " + std::to_string(s) + " is in use (ms_drop it first)");
        MAAVO_HIP(hipStreamSynchronize(I.stream));
        I.ms.on = false;
        I.ms.rings.release(); I.ms.pool.release(); I.ms.scales.release();
        I.ms_setup(sessions, ring, pool_bytes);
        return true;
    } catch (const std::exception& e) {
        error = e.what();
        return false;
    }
}

void Engine::ms_release() {
    Impl& I = *impl_;
    if (!I.ms.on) return;
    MAAVO_HIP(hipStreamSynchronize(I.stream));
    for (int s = 1; s <= I.ms.S; ++s) I.ms.sess[s] = Impl::MsSess{};
    I.ms.on = false;
    I.ms.rings.release(); I.ms.pool.release(); I.ms.scales.release(); I.ms.pt.release(); I.ms.desc.release(); I.ms.hprev.release();
    I.ms.free_pages.clear();
    I.ms.npages = 0;
    I.ms.S = 0;
    I.ms.R = 0;
}

Engine::MsInfo Engine::ms_info() const {
    const Impl& I = *impl_;
    MsInfo r;
    r.on = I.ms.on;
    r.sessions = I.ms.S;
    r.ring = I.ms.R;
    r.page_bytes = I.ms.page_bytes;
    r.ring_bytes = I.ms.ring_bytes;
    r.pool_bytes = std::size_t(I.ms.npages) * I.ms.page_bytes;
    r.pages = I.ms.npages;
    r.pages_free = static_cast<int>(I.ms.free_pages.size());
    r.int8 = I.opt.kv_int8 != 0;
    r.passes = I.ms.passes;
    r.copy_ms_last = I.ms.copy_ms;
    return r;
}

bool Engine::ms_store(int sid, std::string& error) {
    Impl& I = *impl_;
    bool replacing = false;
    try {
        if (!I.ms.on) throw std::runtime_error("ms_store: ms_configure first");
        if (sid < 1 || sid > I.ms.S) throw std::runtime_error("ms_store: session " + std::to_string(sid) + " outside 1.." + std::to_string(I.ms.S));
        const int np = I.n_past;
        if (np < 1 || static_cast<int>(I.history.size()) != np) throw std::runtime_error("ms_store: no live sequence");
        if (!I.images.empty()) throw std::runtime_error("unavailable: ms_store: a sequence with images");
        const auto t0 = std::chrono::steady_clock::now();
        Impl::MsSess& m = I.ms.sess[sid];
        const int mtp_n = I.mtp.on ? I.mtp.n : 0;
        int available = static_cast<int>(I.ms.free_pages.size());
        for (int qi = 0; qi < I.ms.nq; ++qi) {
            const int rows = I.kv_layer[qi] == static_cast<int>(I.cfg.n_layer) ? mtp_n : np;
            available += static_cast<int>(m.pages[qi].size()) - (rows + maavo_pk::kMsPage - 1) / maavo_pk::kMsPage;
        }
        if (available < 0) throw std::runtime_error("unavailable: ms_store: insufficient multi-session pages");
        replacing = true;
        I.ms_free_pages(sid);
        m.used = false;
        for (int qi = 0; qi < I.ms.nq; ++qi) {
            const int rows = I.kv_layer[qi] == static_cast<int>(I.cfg.n_layer) ? mtp_n : np;
            if (rows > 0) I.ms_pages_ensure(sid, qi, rows);
            I.ms_copy_kv(sid, qi, rows, true);
        }
        I.ms_pt_upload(sid);
        I.copy_state(I.rec, m.rec, np);
        if (I.mtp.on) MAAVO_HIP(hipMemcpyAsync(I.ms.hprev.as<float>() + std::size_t(sid) * HD, I.mtp.hprev, std::size_t(HD) * 4, hipMemcpyDeviceToDevice, I.stream));
        MAAVO_HIP(hipStreamSynchronize(I.stream));
        m.used = true;
        m.n_past = np;
        m.win_start = np;
        m.mtp_n = mtp_n;
        m.history = I.history;
        I.ms.copy_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return true;
    } catch (const std::exception& e) {
        if (replacing) {
            I.ms_free_pages(sid);
            I.ms.sess[sid].used = false;
        }
        error = e.what();
        return false;
    }
}

bool Engine::ms_load(int sid, std::string& error) {
    Impl& I = *impl_;
    bool replacing = false;
    try {
        if (!I.ms.on) throw std::runtime_error("ms_load: ms_configure first");
        if (sid < 1 || sid > I.ms.S || !I.ms.sess[sid].used) throw std::runtime_error("ms_load: session " + std::to_string(sid) + " holds no sequence");
        const auto t0 = std::chrono::steady_clock::now();
        const Impl::MsSess& m = I.ms.sess[sid];
        const int np = m.n_past;
        replacing = true;
        I.reset_state();
        I.kv_ensure(np);
        I.kv_check(0, np, "ms_load");
        for (int qi = 0; qi < I.ms.nq; ++qi) I.ms_copy_kv(sid, qi, I.kv_layer[qi] == static_cast<int>(I.cfg.n_layer) ? m.mtp_n : np, false);
        I.copy_state(m.rec, I.rec, np);
        if (I.mtp.on) MAAVO_HIP(hipMemcpyAsync(I.mtp.hprev, I.ms.hprev.as<float>() + std::size_t(sid) * HD, std::size_t(HD) * 4, hipMemcpyDeviceToDevice, I.stream));
        MAAVO_HIP(hipStreamSynchronize(I.stream));
        I.history = m.history;
        I.n_past = np;
        I.no_window();
        I.mtp.n = I.mtp.on ? m.mtp_n : 0;
        I.ms.copy_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return true;
    } catch (const std::exception& e) {
        error = e.what();
        if (replacing) try { I.reset_state(); } catch (...) {}   // never leave a half-loaded sequence behind
        return false;
    }
}

void Engine::ms_drop(int sid) {
    Impl& I = *impl_;
    if (!I.ms.on || sid < 1 || sid > I.ms.S) return;
    I.ms_free_pages(sid);
    I.ms_pt_upload(sid);
    Impl::MsSess& m = I.ms.sess[sid];
    m.used = false;
    m.n_past = m.win_start = m.mtp_n = 0;
    m.history.clear();
}

int Engine::ms_n_past(int sid) const {
    const Impl& I = *impl_;
    if (sid == 0) return I.n_past;
    if (!I.ms.on || sid < 1 || sid > I.ms.S) throw std::runtime_error("ms_n_past: no session " + std::to_string(sid));
    return I.ms.sess[sid].n_past;
}
std::vector<std::int32_t> Engine::ms_sequence(int sid) const {
    const Impl& I = *impl_;
    if (sid == 0) return I.history;
    if (!I.ms.on || sid < 1 || sid > I.ms.S) throw std::runtime_error("ms_sequence: no session " + std::to_string(sid));
    return I.ms.sess[sid].history;
}

void Engine::ms_rollback(int sid, int to_pos) {
    Impl& I = *impl_;
    if (sid == 0) { rollback(to_pos); return; }
    if (!I.ms.on || sid < 1 || sid > I.ms.S || !I.ms.sess[sid].used) throw std::runtime_error("ms_rollback: no session " + std::to_string(sid));
    Impl::MsSess& m = I.ms.sess[sid];
    const int lowest = std::max(m.win_start, m.rec.base());
    if (to_pos < lowest || to_pos > m.n_past)
        throw std::runtime_error("ms_rollback: position " + std::to_string(to_pos) + " is outside the last run [" + std::to_string(lowest) + ", " + std::to_string(m.n_past) +
                                 "] of session " + std::to_string(sid) + "; older recurrent-state snapshots are gone");
    m.n_past = to_pos;
    m.history.resize(to_pos);
}

void Engine::eval_ms(const MsRun* runs, int nruns, std::int32_t* argmax, float* logits) {
    if (impl_->opt.exec != ExecMode::Window) throw std::runtime_error("eval_ms needs the window exec mode");
    impl_->eval_ms(runs, nruns, argmax, logits);
}
void Engine::eval_ms_keep(const MsRun* runs, int nruns, std::int32_t* argmax) {
    Impl& I = *impl_;
    if (I.opt.exec != ExecMode::Window) throw std::runtime_error("eval_ms_keep needs the window exec mode");
    int keep = 1;   // as many as the run that needs most
    for (int r = 0; r < nruns; ++r) {
        const int k = runs[r].sampling ? Impl::best_needed(*runs[r].sampling) : 1;
        keep = keep == Impl::kAllLogits || k == Impl::kAllLogits ? Impl::kAllLogits : std::max(keep, k);
    }
    I.eval_ms(runs, nruns, argmax, nullptr, keep);
}

void Engine::Impl::eval_ms(const Engine::MsRun* runs, int nruns, std::int32_t* argmax, float* host_logits, int keep) {
    using namespace maavo_pk;
    if (!ms.on) throw std::runtime_error("eval_ms: ms_configure first");
    if (nruns < 1 || nruns > kMsTokens) throw std::runtime_error("eval_ms: 1.." + std::to_string(kMsTokens) + " runs");
    int N = 0;
    int needed = 0;
    bool seen[kMsSlots] = {};
    for (int r = 0; r < nruns; ++r) {
        const MsRun& x = runs[r];
        if (x.sid < 0 || x.sid > ms.S) throw std::runtime_error("eval_ms: session " + std::to_string(x.sid) + " outside 0.." + std::to_string(ms.S));
        if (x.sid == 0 && !images.empty()) throw std::runtime_error("unavailable: eval_ms: a sequence with images");
        if (seen[x.sid]) throw std::runtime_error("eval_ms: session " + std::to_string(x.sid) + " appears twice");
        seen[x.sid] = true;
        if (x.sid > 0 && !ms.sess[x.sid].used) throw std::runtime_error("eval_ms: session " + std::to_string(x.sid) + " holds no sequence");
        if (x.n < 1 || !x.tokens) throw std::runtime_error("eval_ms: empty run");
        needed += ms_append_pages(x.sid, x.n);
        if (x.sid > 0 && x.n > ms.R - 1) throw std::runtime_error("eval_ms: a secondary run takes at most ring - 1 = " + std::to_string(ms.R - 1) + " tokens");
        for (int i = 0; i < x.n; ++i)
            if (x.tokens[i] < 0 || static_cast<std::uint32_t>(x.tokens[i]) >= cfg.n_vocab) throw std::runtime_error("eval_ms: token id outside the vocabulary");
        N += x.n;
    }
    if (N > kMsTokens) throw std::runtime_error("eval_ms: " + std::to_string(N) + " tokens (at most " + std::to_string(kMsTokens) + " per pass)");
    if (needed > static_cast<int>(ms.free_pages.size()))
        throw std::runtime_error("unavailable: eval_ms: insufficient multi-session pages");
    // Reserve the entire pass before uploading any new page table. A failed
    // zero or upload returns every new page and forces a refresh on retry.
    struct Growth { int sid, qi; std::size_t old; };
    std::vector<Growth> growth;
    growth.reserve(static_cast<std::size_t>(needed));
    const auto t0 = std::chrono::steady_clock::now();
    // capacity: the live sequence through kv_ensure / kv_check, the secondaries through their pages (every trunk QSA layer; the MTP block's pages grow with its own positions)
    PTokMs tm{};
    int maxp1 = 0;
    const auto state_of = [&](int sid) -> Recurrent& { return sid == 0 ? rec : ms.sess[sid].rec; };
    try {
        for (int r = 0, i = 0; r < nruns; ++r) {
            const MsRun& x = runs[r];
            const int start = x.sid == 0 ? n_past : ms.sess[x.sid].n_past;
            if (x.sid == 0) {
                try { kv_ensure(start + x.n); } catch (const std::runtime_error& e) { throw std::runtime_error("eval_ms: " + std::string(e.what())); }
                kv_check(start, x.n, "eval_ms");
            } else {
                for (int qi = 0; qi < ms.nq; ++qi) {
                    if (kv_layer[qi] == static_cast<int>(cfg.n_layer)) continue;
                    const auto old = ms.sess[x.sid].pages[qi].size();
                    if (start + x.n <= static_cast<int>(old) * kMsPage) continue;
                    growth.push_back({x.sid, qi, old});
                    ms_pages_ensure(x.sid, qi, start + x.n);
                }
                if (ms.sess[x.sid].pt_dirty) ms_pt_upload(x.sid);
            }
            tm.run_b[r] = i;
            tm.run_w[r] = x.n;
            tm.fold[r] = state_of(x.sid).pass(start, x.n);
            for (int j = 0; j < x.n; ++j, ++i) {
                tm.pos[i] = start + j;
                tm.sid[i] = x.sid;
            }
            maxp1 = std::max(maxp1, start + x.n);
        }
    } catch (...) {
        for (const auto& g : growth) {
            auto& pg = ms.sess[g.sid].pages[g.qi];
            while (pg.size() > g.old) {
                ms.free_pages.push_back(pg.back());
                pg.pop_back();
                ms.pt_host[(std::size_t(g.sid) * ms.nq + g.qi) * ms.maxpg + pg.size()] = 0;
            }
            ms.sess[g.sid].pt_dirty = true;
        }
        throw;
    }
    tm.nrun = nruns;
    tm.sess = ms.desc_dev();
    Position t[kMsTokens];
    for (int r = 0, i = 0; r < nruns; ++r) {
        const MsRun& x = runs[r];
        Position at = before(x.sid == 0 ? history : ms.sess[x.sid].history, tm.pos[i]);   // the predecessors of a token are those of its own session
        for (int j = 0; j < x.n; ++j, ++i) {
            t[i] = at = behind(at, x.tokens[j]);
            put_embedding(i, x.tokens[j]);
        }
    }
    PTokenW tk{};
    tk.pos0 = maxp1 - N;   // decides whether a token has more blocks than it attends to: the kernel looks at the last position, pos0 + N - 1
    head_args(tk, argmax != nullptr, host_logits ? kAllLogits : keep);
    tk.img = kNoImages;
    for (int r = 0; r < nruns; ++r) state_of(runs[r].sid).begin(tm.fold[r]);
    run_window("eval_ms", *ms.window[N - 1], tk, t, N, 0, host_logits, &tm);
    if (argmax) std::copy_n(trunk.reply->tokens, N, argmax);
    bool primary = false;
    for (int r = 0; r < nruns; ++r) {
        const MsRun& x = runs[r];
        state_of(x.sid).end(tm.fold[r], tm.pos[tm.run_b[r]]);
        if (x.sid == 0) {
            primary = true;
            const int start = n_past;
            history.resize(start);
            history.insert(history.end(), x.tokens, x.tokens + x.n);
            note_write(start);
            n_past = start + x.n;
            win_start = start;
        } else {
            MsSess& m = ms.sess[x.sid];
            m.history.resize(m.n_past);
            m.history.insert(m.history.end(), x.tokens, x.tokens + x.n);
            m.win_start = m.n_past;
            m.n_past += x.n;
        }
    }
    // the hidden states and logits rows of the pass belong to the pass rows; the live sequence's MTP / sampler calls may use them only after a pass that contains it
    win_n = win_rows = N;
    prefill_end = false;
    win_head_valid = primary && tk.want_head != 0;   // the MTP calls of the live sequence (hsel, mtp_keep_hidden) may read the hidden states of its pass rows
    win_logits = tk.want_logits ? tk.top : kNoLogits;   // of every pass row: sample_row(row) samples any session's row
    win_was_ms = true;
    ++ms.passes;
    st.ms_last_eval = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    st.win_total_ms += st.ms_last_eval;
}

void Engine::Impl::ms_copy_kv_range(int sid, int qi, int r0, int r1, bool to_sess) {
    using namespace maavo_pk;
    if (r1 <= r0) return;
    const LayerW& Lw = layers[kv_layer[qi]];
    const std::vector<int>& pg = ms.sess[sid].pages[qi];
    const std::size_t mK = ms.page_bytes / ms.rowb;
    auto cp = [&](void* flat, std::uint8_t* paged, std::size_t n) {
        if (n == 0) return;
        if (to_sess) MAAVO_HIP(hipMemcpyAsync(paged, flat, n, hipMemcpyDeviceToDevice, stream));
        else MAAVO_HIP(hipMemcpyAsync(flat, paged, n, hipMemcpyDeviceToDevice, stream));
    };
    for (int k = r0 / kMsPage; k * kMsPage < r1; ++k) {
        if (k >= static_cast<int>(pg.size())) throw std::logic_error("ms_copy_kv_range: page missing");
        const int a = std::max(r0, k * kMsPage), b = std::min(r1, (k + 1) * kMsPage);   // absolute rows of this page
        const int o = a - k * kMsPage, nr = b - a;
        std::uint8_t* P = ms.pool.as<std::uint8_t>() + std::size_t(pg[k]) * ms.page_bytes;
        cp(reinterpret_cast<std::uint8_t*>(Lw.Kc) + std::size_t(a) * ms.rowb, P + std::size_t(o) * ms.rowb, std::size_t(nr) * ms.rowb);
        cp(reinterpret_cast<std::uint8_t*>(Lw.Vc) + std::size_t(a) * ms.rowb, P + (1024 + std::size_t(o)) * ms.rowb, std::size_t(nr) * ms.rowb);
        const int g0 = a / 4, g1 = b / 4;   // pooled groups complete within [.., b) that contain a row >= a: the group of a (it may have been partial before) up to the last complete one
        const int q = std::max(a, g1 * 4);   // the rows behind them still need their raw keys
        cp(reinterpret_cast<std::uint8_t*>(Lw.idxraw) + std::size_t(q) * 256, P + 2048 * ms.rowb + std::size_t(q - k * kMsPage) * 256, std::size_t(b - q) * 256);
        if (g1 > g0) cp(reinterpret_cast<std::uint8_t*>(Lw.pooled) + std::size_t(g0) * 256, P + 2048 * ms.rowb + std::size_t(kMsPage) * 256 + std::size_t(g0 - k * (kMsPage / 4)) * 256,
                        std::size_t(g1 - g0) * 256);
        if (ms.scales.data()) {
            std::uint8_t* ks = ms.scales.as<std::uint8_t>() + (std::size_t(pg[k]) * mK + std::size_t(o)) * 4;
            std::uint8_t* vs = ms.scales.as<std::uint8_t>() + (std::size_t(ms.npages) * mK + std::size_t(pg[k]) * mK + std::size_t(o)) * 4;
            cp(reinterpret_cast<std::uint8_t*>(Lw.Ks) + std::size_t(a) * 4, ks, std::size_t(nr) * 4);
            cp(reinterpret_cast<std::uint8_t*>(Lw.Vs) + std::size_t(a) * 4, vs, std::size_t(nr) * 4);
        }
    }
}

bool Engine::ms_load_extend(int sid, std::string& error) {
    Impl& I = *impl_;
    if (I.n_past == 0) return ms_load(sid, error);
    try {
        if (!I.ms.on) throw std::runtime_error("ms_load_extend: ms_configure first");
        if (sid < 1 || sid > I.ms.S || !I.ms.sess[sid].used) throw std::runtime_error("ms_load_extend: session " + std::to_string(sid) + " holds no sequence");
        const Impl::MsSess& m = I.ms.sess[sid];
        const int n0 = I.n_past, np = m.n_past;
        if (np < n0 || static_cast<int>(I.history.size()) != n0 || !std::equal(I.history.begin(), I.history.end(), m.history.begin()))
            throw std::runtime_error("ms_load_extend: the live sequence (" + std::to_string(n0) + " positions) is not a prefix of secondary " + std::to_string(sid) + " (" + std::to_string(np) + ")");
        const int mtp0 = I.mtp.on ? I.mtp.n : 0;
        if (I.mtp.on && m.mtp_n < std::min(mtp0, n0)) throw std::runtime_error("ms_load_extend: the secondary's MTP cache is behind the live sequence's");
        const auto t0 = std::chrono::steady_clock::now();
        I.kv_ensure(np);
        I.kv_check(0, np, "ms_load_extend");
        I.note_write(n0);
        for (int qi = 0; qi < I.ms.nq; ++qi) {
            const bool mtp_layer = I.kv_layer[qi] == static_cast<int>(I.cfg.n_layer);
            if (mtp_layer) I.ms_copy_kv_range(sid, qi, std::min(mtp0, m.mtp_n), m.mtp_n, false);
            else I.ms_copy_kv_range(sid, qi, n0, np, false);
        }
        I.copy_state(m.rec, I.rec, np);
        if (I.mtp.on) MAAVO_HIP(hipMemcpyAsync(I.mtp.hprev, I.ms.hprev.as<float>() + std::size_t(sid) * HD, std::size_t(HD) * 4, hipMemcpyDeviceToDevice, I.stream));
        MAAVO_HIP(hipStreamSynchronize(I.stream));
        I.history = m.history;
        I.n_past = np;
        I.no_window();
        I.mtp.n = I.mtp.on ? m.mtp_n : 0;
        I.ms.copy_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return true;
    } catch (const std::exception& e) {
        error = e.what();
        return false;
    }
}

int Engine::hidden_size() const { return HD; }

void Engine::window_hidden_to_host(int row, float* dst) {
    Impl& I = *impl_;
    if (row < 0 || row >= I.win_n || !(I.win_head_valid || I.win_was_ms)) throw std::runtime_error("window_hidden_to_host: row " + std::to_string(row) + " of the last pass has no hidden state");
    MAAVO_HIP(hipMemcpyAsync(dst, I.win_hidden(row), std::size_t(HD) * 4, hipMemcpyDeviceToHost, I.stream));
    MAAVO_HIP(hipStreamSynchronize(I.stream));
}

void Engine::mtp_catchup(const float* const* rows, int n) {
    using namespace maavo_pk;
    Impl& I = *impl_;
    if (!I.mtp.on) throw std::runtime_error("mtp_catchup: the engine was opened without EngineOptions::mtp");
    const int p0 = I.mtp.n;
    if (n != I.n_past - p0 || n < 0) throw std::runtime_error("mtp_catchup: " + std::to_string(n) + " rows for MTP positions " + std::to_string(p0) + ".." + std::to_string(I.n_past));
    if (n == 0) return;
    if (!I.catch_h.data()) I.catch_h.alloc(std::size_t(kMaxCatch) * HD * 4);
    float* stage = I.catch_h.as<float>();
    const float* hs[kMaxCatch];
    struct Clear { const float* const*& p; ~Clear() { p = nullptr; } } clear{I.hsrc_ovr};
    for (int b = 0; b < n; b += kMaxCatch) {
        const int c = std::min(kMaxCatch, n - b);
        for (int i = 0; i < c; ++i) {   // position p0 + b + i takes h_{p0 + b + i - 1}
            const int j = b + i - 1;
            if (j < 0) { hs[i] = I.mtp.hprev; continue; }
            MAAVO_HIP(hipMemcpyAsync(stage + std::size_t(i) * HD, rows[j], std::size_t(HD) * 4, hipMemcpyHostToDevice, I.stream));
            hs[i] = stage + std::size_t(i) * HD;
        }
        I.hsrc_ovr = hs;
        int hsel[kMaxCatch] = {};
        I.mtp_draft(p0 + b, I.history.data() + p0 + b, hsel, c, 0, nullptr);   // synchronises the stream (the staging rows are free again)
    }
    I.hsrc_ovr = nullptr;
    MAAVO_HIP(hipMemcpyAsync(I.mtp.hprev, rows[n - 1], std::size_t(HD) * 4, hipMemcpyHostToDevice, I.stream));
    MAAVO_HIP(hipStreamSynchronize(I.stream));
}

} // namespace maavo::engine
