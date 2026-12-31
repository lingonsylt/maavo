// The KV cache and the expert cache, which share the VRAM: the KV cache grows into the topmost rows of the expert cache, and that follows the free VRAM of the card.
#include "models/qwen4/engine/engine_impl.h"

namespace maavo::engine {

// ---- static KV / indexer storage ----------------------------------------------------------------------------------------------------
// Buffer b of one QSA layer: 0 K, 1 V, 2 Ks, 3 Vs (int8 scales), 4 idxraw, 5 pooled keys. n positions.
std::size_t Engine::Impl::kv_buf_bytes(int b, std::size_t n) const {
    switch (b) {
        case 0: case 1: return n * 512 * (opt.kv_int8 ? 1 : 2);
        case 2: case 3: return opt.kv_int8 ? n * 2 * 2 : 0;
        case 4: return n * 128 * 2;
        default: return (n / 4 + 4) * 128 * 2;
    }
}
int Engine::Impl::kv_chunks_for(int b, int n) const {
    static const std::size_t g = gpu::VmmRegion::granularity();
    const auto chunks = [&](int m) { return int((kv_buf_bytes(b, std::size_t(std::min(m, opt.max_ctx))) + g - 1) / g); };
    return b == kRawKeys ? std::min(chunks(n), raw_ring()) : chunks(n);
}
// A pass writes the raw keys of its tokens and reads up to three in front of them
int Engine::Impl::raw_ring() const {
    static const std::size_t g = gpu::VmmRegion::granularity();
    return int((kv_buf_bytes(kRawKeys, std::size_t(std::min(std::max(opt.prefill_chunk, 64) + 4, opt.max_ctx))) + g - 1) / g);
}
int Engine::Impl::kv_first_pos(int b, int c) const {
    int lo = 0, hi = opt.max_ctx;   // kv_chunks_for(b, hi) > c is the caller's precondition
    while (lo < hi) {
        const int mid = lo + (hi - lo) / 2;
        if (kv_chunks_for(b, mid) > c) hi = mid; else lo = mid + 1;
    }
    return lo;
}
std::size_t Engine::Impl::kv_bytes_for(int target) const {   // physical bytes (chunk-rounded) of all QSA layers for `target` positions
    std::size_t t = 0, n_qsa = 0;
    for (const LayerW& L : layers) n_qsa += L.gdn ? 0 : 1;
    for (int b = 0; b < 6; ++b) t += std::size_t(kv_chunks_for(b, target)) * gpu::VmmRegion::granularity();
    return t * n_qsa;
}
void Engine::Impl::dev_zero(void* p, std::size_t n) {
    if (!cache_ops) cache_ops = std::make_unique<gpu::Launcher>("cache_ops");
    const unsigned grid = static_cast<unsigned>(std::min<std::size_t>(1024, (n + 4095) / 4096));
    cache_ops->launch("cache_zero", grid, 256, stream, p, static_cast<unsigned long long>(n / 16));
}
void Engine::Impl::kv_update_stats() {
    std::size_t t = 0;
    for (std::size_t qi = 0; qi < kv_layer.size(); ++qi)
        for (int b = 0; b < 6; ++b)
            if (kvr[qi * 6 + b].reserved()) t += std::size_t(kv_chunks_for(b, kv_pos)) * kvr[qi * 6 + b].chunk();
    st.kv_mapped_bytes = t;
    st.kv_positions = kv_pos;
}
// allocate(): maps the first chunks of every region (positions [0, target)) to the region's own physical memory.
void Engine::Impl::kv_map_dedicated(int target) {
    kv_zeroed.assign(kvr.size(), 0);
    kv_nded.assign(kvr.size(), 0);
    for (std::size_t qi = 0; qi < kv_layer.size(); ++qi)
        for (int b = 0; b < 6; ++b) {
            const std::size_t i = qi * 6 + b;
            if (!kvr[i].reserved()) continue;
            const int n = b == kRawKeys ? raw_ring() : kv_chunks_for(b, target), all = int(kvr[i].chunks());
            kvr[i].map_new(0, std::size_t(n));
            kv_nded[i] = n;
            if (b != kRawKeys || n == all) continue;
            for (int c = n; c < all; ++c) kvr[i].map_alias(std::size_t(c), kvr[i].handle(std::size_t(c % n)));
            kvr[i].set_access(std::size_t(n), std::size_t(all - n));
        }
    kv_pos = target;
    kv_cap_pos = target;
    st.kv_capacity_positions = target;
    st.kv_dedicated_bytes = 0;
    for (std::size_t i = 0; i < kvr.size(); ++i) st.kv_dedicated_bytes += std::size_t(kv_nded[i]) * kvr[i].chunk();
    kv_update_stats();
}
// Open, cache mode, after setup_cache(): the rest of every KV range is mapped now. In the order the KV grows (the position at which each chunk is first needed, ties by region), the first
// chunks go to dedicated memory as far as the free VRAM above cache_reserve_mib reaches, all later ones to the physical chunks of the arena's top end (the first aliased chunk to the very last
// arena chunk, and so on downwards). hipMemMap of one handle into two ranges is legal. A chunk past the number the arena can give (the
// slot rows below lend + 4 are never retired) stays unmapped: kv_cap_pos is the last position count that needs none of them.
void Engine::Impl::kv_static_map() {
    const std::size_t g = slot_vmm.chunk();
    struct Ent { int first, region, chunk; };
    std::vector<Ent> sched;
    for (std::size_t qi = 0; qi < kv_layer.size(); ++qi)
        for (int b = 0; b < 6; ++b) {
            const std::size_t i = qi * 6 + b;
            if (!kvr[i].reserved() || b == kRawKeys) continue;
            for (int c = kv_nded[i]; c < int(kvr[i].chunks()); ++c) sched.push_back({kv_first_pos(b, c), int(i), c});
        }
    std::sort(sched.begin(), sched.end(), [](const Ent& x, const Ent& y) { return x.first != y.first ? x.first < y.first : x.region != y.region ? x.region < y.region : x.chunk < y.chunk; });
    // dedicated extras from the free VRAM above the reserve
    std::size_t free_b = 0, tot = 0;
    gpu::vram_info(free_b, tot);
    const std::size_t reserve = std::size_t(opt.cache_reserve_mib) << 20;
    const std::size_t extra = std::min<std::size_t>(sched.size(), free_b > reserve && !free_vram ? (free_b - reserve) / g : 0);
    {
        std::vector<int> add(kvr.size(), 0);
        for (std::size_t k = 0; k < extra; ++k) ++add[sched[k].region];
        for (std::size_t i = 0; i < kvr.size(); ++i)
            if (add[i]) { kvr[i].map_new(std::size_t(kv_nded[i]), std::size_t(add[i])); kv_nded[i] += add[i]; }
    }
    // the rest: arena chunks from the top
    const std::size_t A = slot_vmm.chunks();
    const std::size_t keep_rows = std::size_t(cache_lend) + 4;   // ExpertCache::retire keeps at least lend + 4 slot rows
    const std::size_t first_ok = (cache_head + keep_rows * cache_pitch + g - 1) / g;   // lowest arena chunk that lies entirely above the kept rows
    const std::size_t k_cap = A > first_ok ? A - first_ok : 0;
    const std::size_t n_alias = sched.size() - extra, k_map = std::min(n_alias, k_cap);
    kv_alias_first.clear();
    std::vector<int> first_c(kvr.size(), -1), cnt(kvr.size(), 0);
    for (std::size_t a = 0; a < k_map; ++a) {
        const Ent& e = sched[extra + a];
        if (first_c[e.region] < 0) first_c[e.region] = e.chunk;
        if (e.chunk != first_c[e.region] + cnt[e.region]) throw std::logic_error("kv_static_map: the chunks of a region are not handed over in order");
        kvr[e.region].map_alias(std::size_t(e.chunk), slot_vmm.handle(A - 1 - a));
        ++cnt[e.region];
        kv_alias_first.push_back(e.first);
    }
    for (std::size_t i = 0; i < kvr.size(); ++i) if (cnt[i]) kvr[i].set_access(std::size_t(first_c[i]), std::size_t(cnt[i]));
    kv_cap_pos = k_map == n_alias ? opt.max_ctx : sched[extra + k_map].first - 1;
    st.kv_capacity_positions = kv_cap_pos;
    st.kv_dedicated_bytes = 0;
    for (std::size_t i = 0; i < kvr.size(); ++i) st.kv_dedicated_bytes += std::size_t(kv_nded[i]) * g;
    st.kv_aliased_bytes = k_map * g;
    if (opt.verbose)
        std::fprintf(stderr, "engine: KV mapped for %d positions: %.0f MiB dedicated (%zu chunks beyond the initial %d positions from free VRAM), %.0f MiB aliased to the top of the expert cache arena%s\n",
                     opt.max_ctx, st.kv_dedicated_bytes / 1048576.0, extra, std::min(opt.max_ctx, std::max(opt.kv_initial_positions, 1)), st.kv_aliased_bytes / 1048576.0,
                     kv_cap_pos < opt.max_ctx ? (", capacity limited to " + std::to_string(kv_cap_pos) + " positions").c_str() : "");
}
int Engine::Impl::kv_rows_for(int alias_chunks) const {
    if (alias_chunks <= 0) return 0;
    const std::size_t g = slot_vmm.chunk();
    const std::size_t j = slot_vmm.chunks() - std::size_t(alias_chunks);   // lowest arena chunk in use
    const int keep = j * g > cache_head ? int((j * g - cache_head) / cache_pitch) : 0;   // rows that lie entirely below it stay active
    return std::max(0, st.cache_slots_initial - keep);
}
// Zeroes (shader fill) the addressable bytes of every region that were not zeroed yet (chunk-rounded) and waits for it.
void Engine::Impl::kv_zero_active() {
    bool any = false;
    for (std::size_t qi = 0; qi < kv_layer.size(); ++qi)
        for (int b = 0; b < 6; ++b) {
            const std::size_t i = qi * 6 + b;
            const gpu::VmmRegion& r = kvr[i];
            if (!r.reserved()) continue;
            const std::size_t want = std::size_t(kv_chunks_for(b, kv_pos)) * r.chunk();
            if (want > kv_zeroed[i]) { dev_zero(r.base() + kv_zeroed[i], want - kv_zeroed[i]); kv_zeroed[i] = want; any = true; }
        }
    if (any) MAAVO_HIP(hipStreamSynchronize(stream));
}
// Makes positions [0, npos) addressable in every KV / indexer region; the one range check before any kernel touches a KV address (throws beyond max_ctx). Purely logical: the
// memory is mapped. Growing hands slot rows to the KV (retire) and zeroes the chunks that come into use.
void Engine::Impl::kv_ensure(int npos) {
    if (npos > opt.max_ctx) throw std::runtime_error("positions up to " + std::to_string(npos - 1) + " exceed max_ctx " + std::to_string(opt.max_ctx));
    if (dbg_skip_kv_ensure) return;
    if (npos <= kv_pos) return;
    if (!kv_grow) throw std::logic_error("kv_ensure: positions beyond the mapped range without a growable KV cache");
    if (npos > kv_cap_pos)
        throw std::runtime_error("unavailable: " + std::to_string(npos) + " positions need more KV memory than the expert cache can give (capacity " + std::to_string(kv_cap_pos) + " positions, at least " +
                                 std::to_string(cache_lend + 4) + " slot rows stay in the cache)");
    kv_grow_to(std::min(kv_cap_pos, std::max(npos, kv_pos + std::max(opt.kv_grow_step, 1))));
}

void Engine::Impl::kv_check(int first, int n, const char* who) const {
    if (first < 0 || n < 0 || first + n > kv_pos || kv_pos > opt.max_ctx)
        throw std::logic_error(std::string("KV overrun guard: ") + who + " uses KV positions [" + std::to_string(first) + ", " + std::to_string(first + n) + ") but only " + std::to_string(kv_pos) +
                               " are addressable (max_ctx " + std::to_string(opt.max_ctx) + "): beyond that the KV range aliases live expert slots");
    if (kv_grow && cache) {
        const int need = kv_rows_for(kv_alias_count(kv_pos));
        if (cache->retired_slots() < need)
            throw std::logic_error(std::string("KV overrun guard: ") + who + ": " + std::to_string(kv_pos) + " KV positions are addressable but only " + std::to_string(cache->retired_slots()) +
                                   " slot rows are retired (" + std::to_string(need) + " needed): the KV would overlap live expert slots");
    }
}

void Engine::Impl::kvg_push() {
    if (!kvg_device) return;
    const int lim = dbg_kvg_limit >= 0 ? dbg_kvg_limit : kv_pos;
    each_decode_module([&](const gpu::Module& m) { gpu::kv_guard_set_limit(m, lim); });
    if (pf) pf->kv_guard_set_limit(lim);
}

void Engine::Impl::kvg_poll(const char* who) {
    if (!kvg_device) return;
    gpu::KvGuardHit h;
    each_decode_module([&](const gpu::Module& m) { if (!h.count) h = gpu::kv_guard_take(m); });
    if (!h.count && pf) h = pf->kv_guard_take();
    if (h.count)
        throw std::logic_error(std::string("KV overrun guard (device): ") + who + ": " + std::to_string(h.count) + " KV access(es) beyond the addressable range; first: kind " + std::to_string(h.kind) +
                               " (1 K/V write, 2 idx key write, 3 pooled write, 4 K/V read, 5 pooled read, 6 idx key read), position " + std::to_string(h.value) + ", limit " + std::to_string(h.limit) +
                               ", workgroup " + std::to_string(h.block));
}

void Engine::Impl::kv_grow_to(int target) {
    const int slots_before = st.cache_slots;
    const int rows = kv_rows_for(kv_alias_count(target));
    if (rows > cache->retired_slots()) {
        MAAVO_HIP(hipStreamSynchronize(stream));
        drop_matrix();
        cache->retire(rows - cache->retired_slots());   // logical: drain, demote, range-check records. Throws "unavailable" when too few slots would remain
        cache_changed();
    }
    kv_pos = target;
    kv_zero_active();   // hand-over: the chunks that come into use hold expert slots (or stale KV) and are zeroed before any kernel reads them
    kv_update_stats();
    kvg_push();
    if (opt.verbose)
        std::fprintf(stderr, "engine: KV addressable for %d positions (%.0f MiB), expert cache slots per layer %d -> %d\n", target, st.kv_mapped_bytes / 1048576.0, slots_before, st.cache_slots);
}

// reset(): the context is gone, so the KV above the initial positions is handed back and every retired slot row returns to the cache. Purely logical. Nothing is in flight (the
// engine is between passes) and nothing is lent.
void Engine::Impl::kv_shrink() {
    if (!kv_grow) return;
    const int keep = std::min(opt.max_ctx, std::max(opt.kv_initial_positions, 1));
    const int retired = cache ? cache->retired_slots() : 0;
    if (kv_pos <= keep && retired == 0) return;
    MAAVO_HIP(hipStreamSynchronize(stream));
    if (kv_pos > keep) {
        kv_pos = keep;
        // chunks backed by the arena hold other data from now on: they are zeroed again when they next come into use
        for (std::size_t i = 0; i < kvr.size(); ++i) kv_zeroed[i] = std::min(kv_zeroed[i], std::size_t(kv_nded[i]) * kvr[i].chunk());
        kv_update_stats();
        kvg_push();
    }
    if (retired > 0) {
        drop_matrix();
        const int s0 = cache->active_slots();
        dev_zero(cache->row(s0), std::size_t(retired) * cache_pitch);   // the rows held KV: zeroed before the cache refills them
        MAAVO_HIP(hipStreamSynchronize(stream));
        cache->unretire(retired);
        cache_changed();
        st.cache_slots_returned += retired;
        if (opt.verbose) std::fprintf(stderr, "engine: reset gave back %d slot rows, expert cache slots per layer %d\n", retired, st.cache_slots);
    }
}

// The expert cache takes the VRAM that is left after everything else is allocated; seeds it from the usage profile.
void Engine::Impl::setup_cache() {
    // a row: one cell per trunk layer. They share their cells, so each of these holds the largest trunk expert.
    std::size_t cell = 0;
    for (std::size_t il = 0; il < cfg.n_layer; ++il) cell = std::max(cell, experts[il].g.stride);
    const std::size_t pitch = cfg.n_layer * cell, mtp_cell = experts.size() > cfg.n_layer ? experts[cfg.n_layer].g.stride : 0;
    std::size_t free_b = 0, total_b = 0;
    gpu::vram_info(free_b, total_b);
    std::size_t reserve = std::size_t(opt.cache_reserve_mib) << 20;
    if (opt.vram_room_mib > 0 && opt.cache_slots <= 0) {
        try {
            free_vram = opt.free_vram ? opt.free_vram : gpu::FreeVram(device);
            free_b = free_vram();
            reserve = std::size_t(opt.vram_room_mib) << 20;
        } catch (const std::exception& e) {
            free_vram = nullptr;
            std::fprintf(stderr, "engine: the expert cache cannot follow the free VRAM and leaves %d MiB at open: %s\n", opt.cache_reserve_mib, e.what());
        }
    }
    if (free_b <= reserve) throw std::runtime_error("unavailable: no VRAM left for the expert cache (" + std::to_string(free_b >> 20) + " MiB free, reserve " + std::to_string(reserve >> 20) + " MiB)");
    const auto rows_in = [&](std::size_t bytes, std::size_t row) { return static_cast<int>(std::min<std::size_t>(256, bytes / row)); };
    int slots = opt.cache_slots > 0 ? std::min(opt.cache_slots, 256) : rows_in(free_b - reserve, pitch + mtp_cell);
    // The MTP block gets more cells than a trunk layer: its experts are missed three times as dearly (0.12 ms each: every step of the draft chain waits for the whole of them), and the gain per cell
    // falls to that of the trunk's at about 160 (docs/reports/task_read_ahead_report.md)
    const int mtp_slots = mtp_cell == 0 ? 0 : opt.mtp_slots > 0 ? std::min(opt.mtp_slots, 256) : opt.cache_slots > 0 ? slots : std::max(slots, std::min(160, 2 * slots));
    if (opt.cache_slots <= 0) slots = rows_in(free_b - reserve - std::min(free_b - reserve, std::size_t(mtp_slots) * mtp_cell), pitch);
    if (slots < 4) throw std::runtime_error("unavailable: the expert cache would get fewer than 4 slots per layer (" + std::to_string(free_b >> 20) + " MiB free)");
    cache_head = std::size_t(mtp_slots) * mtp_cell;
    cache_pitch = pitch;
    if (cache_head + std::size_t(slots) * pitch + reserve > free_b && opt.cache_slots > 0) throw std::runtime_error("unavailable: " + std::to_string(slots) + " slots per layer need " + std::to_string((cache_head + std::size_t(slots) * pitch) >> 20) + " MiB, only " + std::to_string(free_b >> 20) + " MiB free");
    // The prefill borrows its scratch memory from the topmost rows
    int lend = 0;
    if (pf) {
        lend = static_cast<int>((pf->memory() + pitch - 1) / pitch);
        if (lend > slots - 4)
            throw std::runtime_error("unavailable: the scratch memory of the batched prefill (" + std::to_string(pf->memory() >> 20) + " MiB) takes " + std::to_string(lend) + " of the " + std::to_string(slots) +
                                     " slots per layer; lower --prefill-chunk");
    }
    cache_lend = lend;
    int loose = 0;
    if (free_vram) {   // what the KV cache takes at most, what the prefill borrows, four rows that always stay, and one for the rounding
        loose = std::max(0, slots - (static_cast<int>((kv_bytes_for(opt.max_ctx) - kv_bytes_for(kv_pos) + pitch - 1) / pitch) + lend + 4 + 1));
        slots -= loose;
    }
    const std::size_t arena_b = cache_head + std::size_t(slots) * pitch;
    ph("cache: sizing");
    slot_vmm.reserve(arena_b, gpu::VmmRegion::granularity());   // 2 MiB chunks, the same size as the KV chunks that alias the top ones
    slot_vmm.map_new(0, slot_vmm.chunks());                       // mapped once, here; retire / unretire never touch the driver
    ph("cache: VMM arena create + map");
    std::vector<ExpertCacheLayer> cl;
    for (std::size_t il = 0; il < experts.size(); ++il) {
        ExpertCacheLayer L;
        L.host_dev = experts[il].at;
        L.table = const_cast<ExpertPtrsHost*>(layers[il].experts);
        L.rng_dev = cache_rng.as<std::uint8_t>() + il * sizeof(maavo_pk::PCacheRng);
        L.geom = experts[il].g;
        L.pool = il < cfg.n_layer ? 0 : 1;
        cl.push_back(L);
    }
    ExpertCacheCfg cc;
    cc.arena = slot_vmm.base();
    cc.mtp_slots = mtp_slots;
    cc.pitch = pitch;
    cc.slots = slots;
    cc.lend_slots = lend;
    cc.halflife = opt.cache_halflife;
    cc.admit_margin = opt.cache_admit_margin;
    if (h_sched && h_sched->lanes > 0) cc.land_cells = 80;   // a window misses about 30 distinct experts, after a prefill more; every free cell is one resident expert less
    cc.audit = opt.cache_audit;
    cc.profile = opt.cache_profile;
    cc.verbose = opt.verbose;
    cache = std::make_unique<ExpertCache>(cc, std::move(cl));
    ph("cache: controller ctor (module, zero arena)");
    st.cache_slots_initial = slots;
    grow_cache(loose);
    cache->seed();
    ph("cache: seed (shader copy of resident experts)");
    if (pf) pf->bind_cache(cache.get());
    cache_changed();
    st.mtp_slots = mtp_slots;
    st.vram_free_before_cache = free_b;
    if (opt.verbose)
        std::fprintf(stderr, "engine: expert cache %.0f MiB = %d slots x %d layers%s + %d for the MTP block (free VRAM was %.0f MiB, reserve %zu MiB, %.1f%% of the trunk's experts resident)%s\n", st.vram_cache_bytes / 1048576.0,
                     st.cache_slots, static_cast<int>(cfg.n_layer), free_vram ? (", " + std::to_string(cache->loose_rows()) + " of them follow the free VRAM,").c_str() : "", mtp_slots, free_b / 1048576.0, reserve >> 20,
                     100.0 * st.cache_slots / 256.0, lend > 0 ? (", up to " + std::to_string(lend) + " slots per layer lent to the batched prefill").c_str() : "");
}

void Engine::Impl::cache_changed() {
    st.cache_slots = cache->active_slots() + cache->loose_rows();
    st.cache_slots_retired = cache->retired_slots();
    st.vram_cache_bytes = cache_head + std::size_t(st.cache_slots_initial + cache->loose_rows()) * cache_pitch;
}
// Up to `rows` rows more, as many as the card gives. Returns their number
int Engine::Impl::grow_cache(int rows) {
    const std::size_t had = more_rows.size();
    std::vector<std::uint8_t*> at;
    MAAVO_HIP(hipSetDevice(device));   // every thread has a device of its own
    try {
        while (static_cast<int>(at.size()) < rows) at.push_back(more_rows.emplace_back(cache_pitch).as<std::uint8_t>());
    } catch (const std::exception&) {}   // no more to be had
    if (!cache->add_rows(at)) {
        more_rows.resize(had);
        at.clear();
        vram_grow = 1e300;
        std::fprintf(stderr, "engine: the expert cache cannot grow: the new memory lies too far from the old\n");
    }
    cache_changed();
    return static_cast<int>(at.size());
}
// Other programs share the card. What they need comes out of the cache, and what they leave goes into it.
void Engine::Impl::follow_vram() {
    constexpr std::size_t kSlack = std::size_t(64) << 20;    // the free memory may move by this much either way before the cache answers
    const double now = now_ms(), ms = opt.free_vram ? 0 : 1;
    if (!free_vram || now < vram_look) return;
    vram_look = now + 50 * ms;
    const std::size_t room = std::size_t(opt.vram_room_mib) << 20;
    std::size_t free_b = 0;
    try { free_b = free_vram(); } catch (const std::exception& e) {
        free_vram = nullptr;
        std::fprintf(stderr, "engine: the expert cache keeps its size from now on: %s\n", e.what());
        return;
    }
    if (free_b + kSlack < room) {
        const int n = static_cast<int>(std::min<std::size_t>(more_rows.size(), (room - free_b + cache_pitch - 1) / cache_pitch));
        vram_grow = now + 30000 * ms;                        // whoever starts a game does not stop at the first allocation
        if (n == 0) return;
        MAAVO_HIP(hipStreamSynchronize(stream));
        cache->drop_rows(n);
        more_rows.resize(more_rows.size() - static_cast<std::size_t>(n));
        st.cache_rows_given += n;
        vram_look = now_ms() + 150 * ms;                     // the counter shows it a little later
        cache_changed();
        if (opt.verbose) std::fprintf(stderr, "engine: %zu MiB of VRAM were free: the expert cache gives back %d rows, %d slots per layer\n", free_b >> 20, n, st.cache_slots);
    } else if (free_b >= room + kSlack + cache_pitch && now >= vram_grow && st.cache_slots < 256) {
        vram_grow = now + 250 * ms;                          // a few rows at a time: a pass waits until they are filled, 2.5 ms each
        const int n = grow_cache(static_cast<int>(std::min({std::size_t(8), static_cast<std::size_t>(256 - st.cache_slots), (free_b - room - kSlack) / cache_pitch})));
        st.cache_rows_taken += n;
        if (opt.verbose && n > 0) std::fprintf(stderr, "engine: %zu MiB of VRAM were free: the expert cache takes %d rows, %d slots per layer\n", free_b >> 20, n, st.cache_slots);
    }
}
void Engine::follow_vram() { impl_->follow_vram(); }

bool Engine::has_expert_cache() const { return impl_->cache != nullptr; }
ExpertCacheStats Engine::cache_stats() const {
    if (!impl_->cache) throw std::runtime_error("cache_stats: the engine runs without the expert cache");
    return impl_->cache->stats();
}
void Engine::cache_reset_stats() { if (impl_->cache) impl_->cache->reset_stats(); }
void Engine::cache_sync() { if (impl_->cache) impl_->cache->sync(); }

int Engine::cache_verify() { return impl_->cache ? impl_->cache->verify() : 0; }

} // namespace maavo::engine
