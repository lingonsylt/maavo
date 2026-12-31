// Parked sessions: images of a sequence in pinned host memory.
#include "models/qwen4/engine/engine_impl.h"

namespace maavo::engine {

std::size_t Engine::Impl::park_kv_bytes(std::size_t r, int np, int mtp_n) const {
    const int b = static_cast<int>(r % 6);
    return !kvr[r].reserved() || b == kRawKeys ? 0 : kv_buf_bytes(b, std::size_t(rows_of(r / 6, np, mtp_n)));
}

std::size_t Engine::Impl::park_kv_valid(std::size_t r, int L) const {
    const int b = static_cast<int>(r % 6);
    return b == 5 ? std::size_t(L / 4) * 128 * 2 : kv_buf_bytes(b, std::size_t(L));
}

void Engine::Impl::park_span(const std::vector<std::uint8_t*>& pages, std::size_t off, std::uint8_t* dev, std::size_t len, bool to_host) {
    std::size_t o = 0;
    while (o < len) {
        const std::size_t pg = (off + o) / ParkPool::kPage, in = (off + o) % ParkPool::kPage;
        if (pg >= pages.size()) throw std::logic_error("park_span: image larger than its pages");
        const std::size_t n = std::min(len - o, ParkPool::kPage - in);
        if (to_host) MAAVO_HIP(hipMemcpyAsync(pages[pg] + in, dev + o, n, hipMemcpyDeviceToHost, stream));
        else MAAVO_HIP(hipMemcpyAsync(dev + o, pages[pg] + in, n, hipMemcpyHostToDevice, stream));
        o += n;
    }
}

Engine::Impl::Ckpt Engine::Impl::ckpt_dup(const Ckpt& c) {
    Ckpt d;
    d.pos = c.pos;
    d.hash = c.hash;
    if (!blob_pool.empty()) { d.blob = std::move(blob_pool.back()); blob_pool.pop_back(); }
    else d.blob = std::unique_ptr<std::uint8_t[]>(new std::uint8_t[ckpt_bytes_one]);
    std::memcpy(d.blob.get(), c.blob.get(), ckpt_bytes_one);
    return d;
}

void Engine::Impl::blob_pool_trim() {
    if (ckpt_bytes_one == 0) return;
    const std::size_t cap = std::size_t(opt.prefix_cache_mib) << 20;
    while (!blob_pool.empty() && (ckpts.size() + blob_pool.size()) * ckpt_bytes_one > cap) blob_pool.pop_back();
}

namespace {
constexpr int kParkMaxSegs = 8;   // a region with more segments than this is rebuilt by a full park (unpark issues one copy per segment)
}

const std::vector<std::int32_t>& Engine::parked_history(const ParkedState& s) { return s.history; }
std::size_t Engine::parked_pinned_bytes(const ParkedState& s) { return s.pages.size() * ParkPool::kPage; }
int Engine::parked_ckpts(const ParkedState& s) { return static_cast<int>(s.ckpts.size()); }

bool Engine::park_configure(std::size_t budget_bytes, bool prealloc, std::string& error) {
    Impl& I = *impl_;
    try {
        if (I.opt.exec != ExecMode::Window) throw std::runtime_error("unavailable: parking needs the window exec mode");
        if (I.opt.prefix_cache_mib <= 0) throw std::runtime_error("unavailable: parking needs the prefix cache (EngineOptions::prefix_cache_mib > 0)");
        if (I.park_pool && I.park_pool->images > 0) throw std::runtime_error("park_configure: images are still parked");
        // The layout fingerprint must be stable even if the first spill predates any checkpoint.
        I.ckpt_bytes_one = I.fixed_bytes();
        if ((std::size_t(I.opt.prefix_cache_mib) << 20) < 2 * I.ckpt_bytes_one)
            throw std::runtime_error("unavailable: prefix cache must hold both prompt and decode checkpoints");
        if (budget_bytes < ParkPool::kBlock) throw std::runtime_error("park budget " + std::to_string(budget_bytes >> 20) + " MiB is below one block (" + std::to_string(ParkPool::kBlock >> 20) + " MiB)");
        I.park_pool = std::make_shared<ParkPool>();
        I.park_pool->budget = budget_bytes / ParkPool::kBlock * ParkPool::kBlock;
        if (prealloc) {
            double ms = 0;
            auto pages = I.park_pool->take(I.park_pool->budget, ms);
            I.park_pool->give(pages);
        }
        return true;
    } catch (const std::exception& e) {
        error = e.what();
        I.park_pool.reset();
        return false;
    }
}

Engine::ParkPoolInfo Engine::park_pool_info() const {
    ParkPoolInfo r;
    const auto& P = impl_->park_pool;
    if (!P) return r;
    r.budget = P->budget;
    r.page = ParkPool::kPage;
    r.allocated = P->allocated;
    r.used = P->used;
    r.images = P->images;
    r.alloc_ms_total = P->alloc_ms_total;
    return r;
}

Engine::Impl::ParkPlan Engine::Impl::park_plan(const Engine::ParkedState* prev) const {
    Impl& I = const_cast<Impl&>(*this);
    const void* self = this;
    ParkPlan P;
    P.fixed = I.fixed_bytes();
    const int mtp_n = I.mtp.on ? I.mtp.n : 0;
    const std::size_t nr = I.kv_layer.size() * 6;
    P.now.assign(nr, 0);
    P.keep.assign(nr, 0);
    for (std::size_t r = 0; r < nr; ++r) { P.now[r] = I.park_kv_bytes(r, I.n_past, mtp_n); P.total += P.now[r]; }
    P.total += P.fixed;
    P.tail = P.total;
    P.extra_pages = (P.total + ParkPool::kPage - 1) / ParkPool::kPage;
    if (prev && prev->owner == self && I.link_uid != 0 && prev->uid == I.link_uid && prev->segs.size() == nr && prev->fixed == P.fixed) {
        std::size_t dead = prev->dead, delta = 0;
        bool ok = true;
        for (std::size_t r = 0; r < nr && ok; ++r) {
            std::size_t have = 0;
            for (const auto& g : prev->segs[r]) have += g.len;
            const bool mtp_r = I.kv_layer[r / 6] == static_cast<int>(I.cfg.n_layer);
            const int img_n = mtp_r ? prev->mtp_n : prev->n_past;
            const int L = std::min({mtp_r ? I.lw_mtp : I.lw_np, img_n, mtp_r ? mtp_n : I.n_past});
            std::size_t v = std::min({I.park_kv_valid(r, L), have, P.now[r]});
            if (have != I.park_kv_bytes(r, prev->n_past, prev->mtp_n)) ok = false;   // the image does not hold what it says
            P.keep[r] = v;
            dead += have - v;
            delta += P.now[r] - v;
            std::size_t nseg = 0;   // segments left after the cut, plus the new one
            for (const auto& g : prev->segs[r]) if (g.dev_off < v) ++nseg;
            if (nseg + (P.now[r] > v ? 1 : 0) > std::size_t(kParkMaxSegs)) ok = false;
        }
        const std::size_t tail = prev->tail + delta;
        if (ok && dead * 4 <= tail) {
            P.incr = true;
            P.delta = delta;
            P.tail = tail;
            const std::size_t np = (tail + ParkPool::kPage - 1) / ParkPool::kPage;
            P.extra_pages = np > prev->pages.size() ? np - prev->pages.size() : 0;
        }
    }
    return P;
}

std::size_t Engine::park_need(const ParkedState* prev) const {
    Impl& I = *impl_;
    if (I.n_past < 1 || static_cast<int>(I.history.size()) != I.n_past) return 0;
    return I.park_plan(prev).extra_pages * ParkPool::kPage;
}

bool Engine::park_reserve(const ParkedState* prev) {
    const auto& pool = impl_->park_pool;
    const std::size_t need = pool ? park_need(prev) : 0, back = prev && !park_is_incremental(prev) ? parked_pinned_bytes(*prev) : 0;
    const auto short_of = [&] { return pool->free_pages.size() * ParkPool::kPage + back < need && pool->can_grow(); };
    if (!need || !short_of()) return false;
    pool->grow();
    return short_of();
}

bool Engine::park_is_incremental(const ParkedState* prev) const {
    Impl& I = *impl_;
    if (I.n_past < 1 || static_cast<int>(I.history.size()) != I.n_past) return false;
    return I.park_plan(prev).incr;
}

Engine::ParkedPtr Engine::park(bool keep_live, int keep_ckpts, ParkIo& io, std::string& error, ParkedPtr prev) {
    Impl& I = *impl_;
    io = ParkIo{};
    const auto t0 = std::chrono::steady_clock::now();
    try {
        if (!I.park_pool) throw std::runtime_error("unavailable: no park pool (park_configure was not called or failed)");
        if (I.n_past < 1 || static_cast<int>(I.history.size()) != I.n_past) throw std::runtime_error("nothing to park (n_past " + std::to_string(I.n_past) + ", history " + std::to_string(I.history.size()) + ")");
        I.settle();
        MAAVO_HIP(hipStreamSynchronize(I.stream));
        const int mtp_n = I.mtp.on ? I.mtp.n : 0;
        const Impl::ParkPlan P = I.park_plan(prev.get());
        std::shared_ptr<ParkedState> st;
        const std::size_t nr = I.kv_layer.size() * 6;
        const auto tc = std::chrono::steady_clock::now();
        if (P.incr) {
            st = prev;
            // the pages first: a budget failure leaves the image as it was (the caller drops it)
            if (P.extra_pages) { auto more = I.park_pool->take(P.extra_pages * ParkPool::kPage, io.alloc_ms, false); st->pages.insert(st->pages.end(), more.begin(), more.end()); }
            std::size_t host = st->tail;
            for (std::size_t r = 0; r < nr; ++r) {
                auto& sg = st->segs[r];
                while (!sg.empty() && sg.back().dev_off >= P.keep[r]) { st->dead += sg.back().len; sg.pop_back(); }
                if (!sg.empty() && sg.back().dev_off + sg.back().len > P.keep[r]) {
                    const std::size_t cut = sg.back().dev_off + sg.back().len - P.keep[r];
                    st->dead += cut;
                    sg.back().len -= cut;
                }
                if (P.now[r] > P.keep[r]) {
                    const std::size_t len = P.now[r] - P.keep[r];
                    I.park_span(st->pages, host, static_cast<std::uint8_t*>(I.kvr[r].base()) + P.keep[r], len, true);
                    sg.push_back({P.keep[r], len, host});
                    host += len;
                }
            }
            st->tail = host;
        } else {
            prev.reset();   // a full park replaces it (its pages go back to the pool first)
            st = std::make_shared<ParkedState>();
            st->pages = I.park_pool->take(P.total, io.alloc_ms);
            st->pool = I.park_pool;
            st->fixed = P.fixed;
            st->segs.assign(nr, {});
            std::size_t host = P.fixed;
            for (std::size_t r = 0; r < nr; ++r)
                if (P.now[r]) {
                    I.park_span(st->pages, host, static_cast<std::uint8_t*>(I.kvr[r].base()), P.now[r], true);
                    st->segs[r].push_back({0, P.now[r], host});
                    host += P.now[r];
                }
            st->tail = host;
            st->dead = 0;
        }
        {   // the fixed part, in place
            std::size_t host = 0;
            for (const auto& [dev, n] : I.fixed_ranges(I.n_past, mtp_n)) { I.park_span(st->pages, host, dev, n, true); host += n; }
        }
        MAAVO_HIP(hipStreamSynchronize(I.stream));
        io.copy_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc).count();
        io.incremental = P.incr;
        st->bytes = P.total;
        st->uid = g_park_uid++;
        st->history = I.history;
        st->images = I.images;
        st->dirty_tail = I.tail_dirty();
        st->n_past = I.n_past;
        st->mtp_n = mtp_n;
        st->owner = &I;
        st->ckpts.clear();
        const std::size_t keep = static_cast<std::size_t>(std::max(0, keep_ckpts));
        const std::size_t first = I.ckpts.size() > keep ? I.ckpts.size() - keep : 0;   // the highest positions
        for (std::size_t k = first; k < I.ckpts.size(); ++k) st->ckpts.push_back(keep_live ? I.ckpt_dup(I.ckpts[k]) : std::move(I.ckpts[k]));
        if (!keep_live) {
            I.ckpts.resize(first);
            I.reset_state();   // also unlinks
        } else {
            I.link_uid = 0;    // the engine goes on as another session than the one the image belongs to
        }
        io.bytes = P.incr ? P.delta + P.fixed : P.total;
        io.pinned_bytes = st->pages.size() * ParkPool::kPage;
        io.n_past = st->n_past;
        io.n_ckpt = static_cast<int>(st->ckpts.size());
        io.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return st;
    } catch (const std::exception& e) {
        error = e.what();
        I.link_uid = 0;
        io.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return nullptr;
    }
}

bool Engine::unpark(ParkedState& s, bool keep_image, ParkIo& io, std::string& error, bool link) {
    Impl& I = *impl_;
    io = ParkIo{};
    const auto t0 = std::chrono::steady_clock::now();
    try {
        if (s.owner != &I) throw std::runtime_error("unpark: the image was parked by another engine");
        if (s.pages.empty() || s.n_past < 1) throw std::runtime_error("unpark: empty image (already moved back?)");
        if (link && keep_image) throw std::logic_error("unpark: link and keep_image are exclusive (a fork's rows belong to a new session)");
        I.reset_state();
        I.kv_ensure(s.n_past + 1);   // addressable (and zeroed by the hand-over) before the rows are written
        const auto tc = std::chrono::steady_clock::now();
        io.kv_ms = std::chrono::duration<double, std::milli>(tc - t0).count();
        std::size_t host = 0, bytes = 0;
        for (const auto& [dev, n] : I.fixed_ranges(s.n_past, s.mtp_n)) { I.park_span(s.pages, host, dev, n, false); host += n; bytes += n; }
        if (bytes != s.fixed) throw std::logic_error("unpark: image layout mismatch");
        for (std::size_t r = 0; r < s.segs.size(); ++r) {
            std::size_t have = 0;
            for (const auto& g : s.segs[r]) {
                I.park_span(s.pages, g.host_off, static_cast<std::uint8_t*>(I.kvr[r].base()) + g.dev_off, g.len, false);
                have += g.len;
            }
            if (have != I.park_kv_bytes(r, s.n_past, s.mtp_n)) throw std::logic_error("unpark: image layout mismatch");
            bytes += have;
        }
        MAAVO_HIP(hipStreamSynchronize(I.stream));
        io.copy_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc).count();
        I.n_past = s.n_past;
        I.rec.rebase(I.n_past);
        I.history = s.history;
        I.images = s.images;
        if (s.dirty_tail) { I.tail_pos = s.n_past; I.tail_hash = Impl::fnv(I.history.data(), s.n_past); }
        if (I.mtp.on) I.mtp.n = s.mtp_n;
        I.no_window();
        for (Impl::Ckpt& c : s.ckpts) I.ckpts.push_back(keep_image ? I.ckpt_dup(c) : std::move(c));
        if (!keep_image) s.ckpts.clear();
        I.blob_pool_trim();
        if (link) { I.link_uid = s.uid; I.lw_np = s.n_past; I.lw_mtp = s.mtp_n; }
        io.bytes = bytes;
        io.pinned_bytes = s.pages.size() * ParkPool::kPage;
        io.n_past = s.n_past;
        io.n_ckpt = static_cast<int>(I.ckpts.size());
        io.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return true;
    } catch (const std::exception& e) {
        error = e.what();
        try { I.reset_state(); } catch (...) {}   // never leave a half-restored sequence behind
        io.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return false;
    }
}

int Engine::prefix_probe(const std::int32_t* tokens, int n, int* lcp) const {
    const Impl& I = *impl_;
    if (n < 1) return 0;
    const Impl::Ckpt* best = nullptr;
    const char* how = nullptr;
    return Impl::restore_plan(I.history, I.n_past, I.can_continue(), I.ckpts, tokens, n, &best, &how, lcp);
}

int Engine::park_probe(const ParkedState& s, const std::int32_t* tokens, int n, int* lcp) const {
    const Impl& I = *impl_;
    if (n < 1) return 0;
    const Impl::Ckpt* best = nullptr;
    const char* how = nullptr;
    return Impl::restore_plan(s.history, s.n_past, !I.mtp.on || s.mtp_n == s.n_past, s.ckpts, tokens, n, &best, &how, lcp);
}

} // namespace maavo::engine
