// The state of a sequence: checkpoints of the prefix cache, snapshots, files.
#include "models/qwen4/engine/engine_impl.h"

#include <fstream>

namespace maavo::engine {

void Engine::Impl::reset_state() {
    tail_pos = -1;
    tail_hash = 0;
    kv_shrink();   // a new context starts with the initial KV mapping and gets the retired slot rows back
    MAAVO_HIP(hipMemsetAsync(state.data(), 0, state.size(), stream));
    MAAVO_HIP(hipStreamSynchronize(stream));
    rec.rebase(0);
    history.clear();
    images.clear();
    link_uid = 0;
    n_past = 0;
    no_window();
    mtp.n = 0;
    if (mtp.on) {
        MAAVO_HIP(hipMemsetAsync(mtp.hprev, 0, HD * 4, stream));   // position 0 of the MTP is paired with a zero hidden state
        MAAVO_HIP(hipStreamSynchronize(stream));
    }
    ckpt_drop_after(-1);
}

void Engine::Impl::settle() {
    if (rec.behind(n_past) == 0) return;
    launch_fold(rec.fold(n_past));
    rec.rebase(n_past);
}

void Engine::Impl::no_window() {
    win_start = n_past;
    win_n = win_rows = 0;
    win_head_valid = prefill_end = false;
    win_logits = kNoLogits;
}

void Engine::Impl::stand_at(int pos) {
    note_write(pos);
    n_past = pos;
    history.resize(static_cast<std::size_t>(pos));
    trim_images(images, pos);
    if (mtp.on) mtp.n = pos;
    no_window();
    ckpt_drop_after(pos);
}

void Engine::Impl::copy_state(const Recurrent& from, Recurrent& to, int pos) {
    const maavo_pk::PFoldJob f = from.fold(pos, to);
    to.lose();
    launch_fold(f);
    MAAVO_HIP(hipMemcpyAsync(to.history(to.slot(pos - 1)), from.history(from.slot(pos - 1)), std::size_t(maavo_pk::kHistSlot) * 4, hipMemcpyDeviceToDevice, stream));
    to.rebase(pos);
}

float* Engine::Impl::image_buffer() {
    if (!h_image) {
        h_image.alloc((fixed_bytes() + 3) / 4);
    }
    return h_image;
}

void Engine::Impl::write_image(int pos) {
    launch_fold(rec.fold(pos, image_buffer()));
    float* const history = h_image + StateImage::history(rec.blocks());
    MAAVO_HIP(hipMemcpyAsync(history, rec.history(rec.slot(pos - 1)), std::size_t(maavo_pk::kHistSlot) * 4, hipMemcpyDeviceToHost, stream));
    if (mtp.on) MAAVO_HIP(hipMemcpyAsync(history + maavo_pk::kHistSlot, mtp.hprev, std::size_t(HD) * 4, hipMemcpyDeviceToHost, stream));
}

Engine::Impl::Ranges Engine::Impl::state_ranges(int pos) const {
    Ranges r;
    const auto add = [&](float* p, std::size_t n) { r.emplace_back(reinterpret_cast<std::uint8_t*>(p), n * 4); };
    const int slot = rec.slot(pos - 1);
    for (int g = 0; g < rec.blocks(); ++g) {
        add(rec.S(g), maavo_pk::kSSlot);
        add(rec.conv(g, slot), maavo_pk::kCSlot);
    }
    add(rec.history(slot), maavo_pk::kHistSlot);
    if (mtp.on) add(mtp.hprev, HD);
    return r;
}

Engine::Impl::Ranges Engine::Impl::raw_ranges(int np, int mtp_n) const {
    Ranges r;
    for (std::size_t qi = 0; qi < kv_layer.size(); ++qi)
        r.emplace_back(kvr[qi * 6 + kRawKeys].base() + kv_buf_bytes(kRawKeys, std::size_t(std::max(0, std::min(rows_of(qi, np, mtp_n) / 4 * 4, opt.max_ctx - 4)))), kv_buf_bytes(kRawKeys, 4));
    return r;
}

Engine::Impl::Ranges Engine::Impl::fixed_ranges(int np, int mtp_n) const {
    Ranges r = state_ranges(np), raw = raw_ranges(np, mtp_n);
    r.insert(r.end(), raw.begin(), raw.end());
    return r;
}

int Engine::Impl::restore_plan(const std::vector<std::int32_t>& hist, int np, bool can_go_on, const std::vector<Ckpt>& ck, const std::int32_t* tokens, int n, const Ckpt** best,
                        const char** how, int* lcp_out) {
    const int cap = n - 1;
    const int hs = static_cast<int>(hist.size());
    int lcp = 0;
    while (lcp < hs && lcp < n && hist[lcp] == tokens[lcp]) ++lcp;
    if (lcp_out) *lcp_out = lcp;
    *best = nullptr;
    *how = "reset";
    // the whole timeline is a prefix of the prompt: continue it. Only from an even position: the paired attention kernels make a run that starts on an odd position round
    // differently from one uninterrupted run; the checkpoint one token earlier (taken at the end of an odd-length prefill) serves instead.
    if (lcp == hs && hs == np && hs >= 1 && hs <= cap && (hs & 1) == 0 && can_go_on) { *how = "continue"; return hs; }
    const int lim = std::min(lcp, cap);
    for (const Ckpt& c : ck)
        if (c.pos <= lim && (!*best || c.pos > (*best)->pos) && c.hash == fnv(tokens, c.pos)) *best = &c;
    if (*best) { *how = "checkpoint"; return (*best)->pos; }
    return 0;
}

std::uint64_t Engine::Impl::fnv(const std::int32_t* t, int n) {
    std::uint64_t h = 1469598103934665603ull;
    for (int i = 0; i < n; ++i) { h ^= static_cast<std::uint32_t>(t[i]); h *= 1099511628211ull; }
    return h;
}

std::uint64_t Engine::Impl::state_fingerprint() const {
    std::uint64_t h = 1469598103934665603ull;
    auto mix = [&](std::uint64_t v) { h ^= v; h *= 1099511628211ull; };
    mix(cfg.n_layer); mix(cfg.n_vocab); mix(cfg.n_embd); mix(cfg.n_expert); mix(cfg.kv_total());
    mix(tok_embd->type_id); mix(tok_embd->n_bytes);
    for (const ExpertSrc& e : expert_src) { mix(e.g->type_id); mix(e.g->n_bytes); mix(e.d->type_id); }
    for (const LayerW& L : layers) mix(L.gdn ? 1 : 2);
    return h;
}

std::unique_ptr<std::uint8_t[]> Engine::Impl::blob_take_fresh() {
    if (blob_spare.valid()) return std::unique_ptr<std::uint8_t[]>(blob_spare.get());
    return std::unique_ptr<std::uint8_t[]>(new std::uint8_t[ckpt_bytes_one]);
}

void Engine::Impl::blob_refill() {
    if (!blob_pool.empty() || blob_spare.valid()) return;
    if ((ckpts.size() + 1) * ckpt_bytes_one > (std::size_t(opt.prefix_cache_mib) << 20)) return;   // the next take evicts and recycles a buffer
    const std::size_t n = ckpt_bytes_one;
    blob_spare = std::async(std::launch::async, [n] { auto* p = new std::uint8_t[n]; std::memset(p, 0, n); return p; });
}   // recycled snapshot buffers: first touch of fresh pages is slow on a loaded host (measured 450 ms per 63 MiB), reuse is not

void Engine::Impl::ckpt_drop_after(int pos) {
    std::size_t k = 0;
    while (k < ckpts.size() && ckpts[k].pos <= pos) ++k;
    for (std::size_t i = k; i < ckpts.size(); ++i) blob_pool.push_back(std::move(ckpts[i].blob));
    ckpts.resize(k);
}

bool Engine::Impl::tail_dirty() const {
    return tail_pos > 0 && tail_pos == n_past && (n_past & 63) != 0 && static_cast<int>(history.size()) == n_past && tail_hash == fnv(history.data(), n_past);
}

bool Engine::Impl::pf_ckpt_due(int pos) const {
    if ((pf_end & 63) != 0 && pos == (pf_end & ~63)) return true;
    return pf_cuts.at(pos) && pos / opt.prefix_interval > (pos - pf_cuts.step) / opt.prefix_interval;
}

void Engine::Impl::ckpt_take(int pos, bool in_image) {
    if (opt.prefix_cache_mib <= 0) return;
    if (pos < 1 || (in_image ? pos > static_cast<int>(history.size()) : pos != static_cast<int>(history.size()))) return;
    for (const Ckpt& c : ckpts) if (c.pos == pos) return;
    const auto t0 = std::chrono::steady_clock::now();
    if (ckpt_bytes_one == 0) ckpt_bytes_one = fixed_bytes();
    const std::size_t cap = std::size_t(opt.prefix_cache_mib) << 20;
    if (ckpt_bytes_one > cap) return;
    // evict until one more fits: the checkpoint closest to its lower neighbour goes first (cheapest to lose); the newest one and the one at the largest position stay
    while ((ckpts.size() + 1) * ckpt_bytes_one > cap) {
        if (ckpts.empty()) return;
        std::size_t v = 0;
        int best = 1 << 30;
        for (std::size_t i = 0; i < ckpts.size(); ++i) {
            if (i + 1 == ckpts.size()) continue;   // keep the highest position
            const int gap = ckpts[i].pos - (i ? ckpts[i - 1].pos : 0);
            if (gap < best) { best = gap; v = i; }
        }
        if (best == (1 << 30)) v = 0;
        blob_pool.push_back(std::move(ckpts[v].blob));
        ckpts.erase(ckpts.begin() + static_cast<std::ptrdiff_t>(v));
        ++pfx.evicted;
    }
    if (!in_image) write_image(pos);
    if (pos % 4 != 0) {
        std::uint8_t* to = reinterpret_cast<std::uint8_t*>(image_buffer()) + image_bytes();
        for (const auto& [dev, n] : raw_ranges(pos, pos)) {
            MAAVO_HIP(hipMemcpyAsync(to, dev, n, hipMemcpyDeviceToHost, stream));
            to += n;
        }
    }
    Ckpt c;
    c.pos = pos;
    c.hash = fnv(history.data(), pos);
    const auto ta = std::chrono::steady_clock::now();
    if (!blob_pool.empty()) { c.blob = std::move(blob_pool.back()); blob_pool.pop_back(); }
    else c.blob = blob_take_fresh();
    pfx.alloc_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ta).count();
    MAAVO_HIP(hipStreamSynchronize(stream));
    std::memcpy(c.blob.get(), h_image, ckpt_bytes_one);
    auto it = ckpts.begin();
    while (it != ckpts.end() && it->pos < pos) ++it;
    ckpts.insert(it, std::move(c));
    ++pfx.taken;
    pfx.take_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    blob_refill();
}

void Engine::Impl::ckpt_load(const Ckpt& c) {
    const std::uint8_t* d = c.blob.get();
    rec.lose();
    for (const auto& [dev, n] : fixed_ranges(c.pos, c.pos)) {
        MAAVO_HIP(hipMemcpyAsync(dev, d, n, hipMemcpyHostToDevice, stream));
        d += n;
    }
    MAAVO_HIP(hipStreamSynchronize(stream));   // the pageable source must stay valid until the copies are done
    rec.rebase(c.pos);
}

// ---- prefix cache -------------------------------------------------------------------------------------------------------------------------
bool Engine::prefix_cache_enabled() const { return impl_->opt.prefix_cache_mib > 0; }

void Engine::limit_session_checkpoints(int keep) {
    auto& cs = impl_->ckpts;
    if (keep < 2) throw std::runtime_error("sessions need at least two checkpoints");
    if (cs.size() > static_cast<std::size_t>(keep)) cs.erase(cs.begin(), cs.end() - keep);
}

bool Engine::prefix_checkpoint() {
    Impl& I = *impl_;
    if (I.opt.prefix_cache_mib <= 0 || I.n_past < 1) return false;
    if (I.mtp.on && I.mtp.n != I.n_past) return false;
    if (static_cast<int>(I.history.size()) != I.n_past) return false;
    if (I.tail_dirty()) return false;   // the unaligned end of a prefill run is not a resume point (the checkpoint at the last multiple of 64 serves)
    I.ckpt_take(I.n_past);
    return true;
}

int Engine::prefix_restore(const std::int32_t* tokens, int n) {
    Impl& I = *impl_;
    if (I.opt.prefix_cache_mib <= 0) throw std::runtime_error("prefix_restore: the engine was opened without a prefix cache (EngineOptions::prefix_cache_mib = 0)");
    if (n < 1) throw std::runtime_error("prefix_restore: empty prompt");
    const auto t0 = std::chrono::steady_clock::now();
    const Impl::Ckpt* best = nullptr;
    const char* how = "reset";
    int lcp = 0;
    int kept = Impl::restore_plan(I.history, I.n_past, I.can_continue(), I.ckpts, tokens, n, &best, &how, &lcp);
    I.pfx.lcp = lcp;
    if (best) { I.tail_pos = -1; I.tail_hash = 0; I.ckpt_load(*best); }
    if (kept == 0) {
        I.reset_state();
    } else {
        I.stand_at(kept);
    }
    I.pfx.kept = kept;
    I.pfx.how = how;
    I.pfx.restore_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return kept;
}

Engine::PrefixInfo Engine::prefix_info() const {
    const Impl& I = *impl_;
    PrefixInfo r;
    r.n_ckpt = static_cast<int>(I.ckpts.size());
    r.ckpt_bytes = I.fixed_bytes();
    r.bytes = r.n_ckpt * r.ckpt_bytes;
    for (const Impl::Ckpt& c : I.ckpts) r.positions.push_back(c.pos);
    r.lcp = I.pfx.lcp;
    r.kept = I.pfx.kept;
    r.how = I.pfx.how;
    r.restore_ms = I.pfx.restore_ms;
    r.take_ms_total = I.pfx.take_ms;
    r.alloc_ms_total = I.pfx.alloc_ms;
    r.taken = I.pfx.taken;
    r.evicted = I.pfx.evicted;
    return r;
}

std::vector<Engine::StateTensor> Engine::state_snapshot(bool mtp) const {
    Impl& I = *impl_;
    MAAVO_HIP(hipStreamSynchronize(I.stream));
    if (I.n_past < 1) throw std::runtime_error("state_snapshot: no tokens evaluated");
    int n = I.n_past;
    I.write_image(n);
    MAAVO_HIP(hipStreamSynchronize(I.stream));
    std::vector<StateTensor> out;
    const auto of_image = [&](std::size_t at, std::size_t cnt) { return std::vector<float>(I.h_image + at, I.h_image + at + cnt); };
    auto dl_f16 = [&](const void* dev, std::size_t cnt) {
        std::vector<_Float16> h(cnt);
        MAAVO_HIP(hipMemcpy(h.data(), dev, cnt * 2, hipMemcpyDeviceToHost));
        std::vector<float> v(cnt);
        for (std::size_t i = 0; i < cnt; ++i) v[i] = static_cast<float>(h[i]);
        return v;
    };
    for (int il = 0; il < static_cast<int>(I.cfg.n_layer) + (mtp && I.mtp.on ? 1 : 0); ++il) {
        const LayerW& L = I.layers[il];
        if (il == static_cast<int>(I.cfg.n_layer)) n = I.mtp.n;
        if (L.gdn) {
            out.push_back({"gdn_S", il, of_image(L.gdn_index * StateImage::kBlock, maavo_pk::kSSlot)});
            out.push_back({"gdn_conv", il, of_image(StateImage::conv(L.gdn_index), maavo_pk::kCSlot)});
        } else {
            if (I.opt.kv_int8) {   // dequantized: int8 x F16 scale per (position, group)
                auto dl_q = [&](const void* q, const void* sc) {
                    std::vector<std::int8_t> qq(std::size_t(n) * 512);
                    MAAVO_HIP(hipMemcpy(qq.data(), q, qq.size(), hipMemcpyDeviceToHost));
                    std::vector<_Float16> ss(std::size_t(n) * 2);
                    MAAVO_HIP(hipMemcpy(ss.data(), sc, ss.size() * 2, hipMemcpyDeviceToHost));
                    std::vector<float> v(qq.size());
                    for (std::size_t i = 0; i < qq.size(); ++i) v[i] = float(qq[i]) * float(ss[(i / 512) * 2 + (i % 512) / 256]);
                    return v;
                };
                out.push_back({"K", il, dl_q(L.Kc, L.Ks)});
                out.push_back({"V", il, dl_q(L.Vc, L.Vs)});
            } else {
            out.push_back({"K", il, dl_f16(L.Kc, std::size_t(n) * 512)});
            out.push_back({"V", il, dl_f16(L.Vc, std::size_t(n) * 512)});
            }
            out.push_back({"idxraw", il, dl_f16(L.idxraw + std::size_t(n / 4 * 4) * 128, std::size_t(n % 4) * 128)});
            out.push_back({"pooled", il, dl_f16(L.pooled, std::size_t(n / 4) * 128)});
        }
    }
    out.push_back({"ple_hist", -1, of_image(StateImage::history(I.rec.blocks()), maavo_pk::kHistSlot)});
    return out;
}

// ---- save / restore of a prefilled sequence -------------------------------------------------------------------------------------------------------
namespace {
constexpr char kStateMagic[8] = {'M', 'A', 'A', 'V', 'O', 'S', 'T', '1'};
constexpr std::uint32_t kStateVersion = 2;   // 2: only the last raw keys of the indexer
struct StateHeader {
    char magic[8];
    std::uint32_t version, n_past, kv_int8, mtp_on, n_gdn, n_qsa, ring, n_note, mtp_n;
    std::uint64_t fingerprint;
};
}   // namespace

std::vector<std::int32_t> Engine::sequence() const { return impl_->history; }

bool Engine::save_state(const std::string& path, const std::vector<std::int32_t>& note, std::string& error) {
    Impl& I = *impl_;
    try {
        if (I.opt.exec != ExecMode::Window) throw std::runtime_error("unavailable: save_state needs the window exec mode");
        if (I.n_past < 1 || static_cast<int>(I.history.size()) != I.n_past) throw std::runtime_error("unavailable: save_state: no sequence (n_past " + std::to_string(I.n_past) + ", history " + std::to_string(I.history.size()) + ")");
        if (!I.images.empty()) throw std::runtime_error("unavailable: save_state: a sequence with images");
        I.settle();
        MAAVO_HIP(hipStreamSynchronize(I.stream));
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        if (!f) throw std::runtime_error("cannot write " + path);
        StateHeader h{};
        std::memcpy(h.magic, kStateMagic, 8);
        h.version = kStateVersion;
        h.n_past = static_cast<std::uint32_t>(I.n_past);
        h.kv_int8 = I.opt.kv_int8 ? 1 : 0;
        h.mtp_on = I.mtp.on ? 1 : 0;
        h.mtp_n = static_cast<std::uint32_t>(I.mtp.on ? I.mtp.n : 0);   // the MTP block's KV holds positions [0, mtp_n) (= n_past after a prefill, less after plain window passes)
        h.n_gdn = static_cast<std::uint32_t>(I.rec.blocks());
        h.n_qsa = static_cast<std::uint32_t>(I.kv_layer.size());
        h.ring = static_cast<std::uint32_t>(I.ring_n());
        h.n_note = static_cast<std::uint32_t>(note.size());
        h.fingerprint = I.state_fingerprint();
        f.write(reinterpret_cast<const char*>(&h), sizeof h);
        f.write(reinterpret_cast<const char*>(note.data()), static_cast<std::streamsize>(note.size() * 4));
        f.write(reinterpret_cast<const char*>(I.history.data()), static_cast<std::streamsize>(I.history.size() * 4));
        std::vector<std::uint8_t> buf;
        auto put = [&](const void* dev, std::size_t bytes) {   // device -> file in 64 MiB pieces
            constexpr std::size_t kPiece = 64u << 20;
            for (std::size_t o = 0; o < bytes; o += kPiece) {
                const std::size_t n = std::min(kPiece, bytes - o);
                buf.resize(n);
                MAAVO_HIP(hipMemcpy(buf.data(), static_cast<const std::uint8_t*>(dev) + o, n, hipMemcpyDeviceToHost));
                f.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(n));
            }
        };
        const int mtp_n = I.mtp.on ? I.mtp.n : 0;
        for (const auto& [dev, bytes] : I.fixed_ranges(I.n_past, mtp_n)) put(dev, bytes);
        for (std::size_t r = 0; r < I.kvr.size(); ++r) put(I.kvr[r].base(), I.park_kv_bytes(r, I.n_past, mtp_n));
        f.flush();
        if (!f) throw std::runtime_error("write error on " + path);
        return true;
    } catch (const std::exception& e) {
        error = e.what();
        return false;
    }
}

bool Engine::load_state(const std::string& path, std::vector<std::int32_t>& note, std::string& error) {
    Impl& I = *impl_;
    try {
        if (I.opt.exec != ExecMode::Window) throw std::runtime_error("unavailable: load_state needs the window exec mode");
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("cannot read " + path);
        StateHeader h{};
        f.read(reinterpret_cast<char*>(&h), sizeof h);
        if (!f || std::memcmp(h.magic, kStateMagic, 8) != 0 || h.version != kStateVersion) throw std::runtime_error(path + " is not a maavo state file (version " + std::to_string(kStateVersion) + ")");
        if (h.kv_int8 != (I.opt.kv_int8 ? 1u : 0u)) throw std::runtime_error("state file was saved with kv_int8 " + std::to_string(h.kv_int8) + ", this engine runs " + std::to_string(I.opt.kv_int8));
        if (h.mtp_on != (I.mtp.on ? 1u : 0u)) throw std::runtime_error("state file was saved with MTP " + std::string(h.mtp_on ? "on" : "off") + ", this engine runs it " + (I.mtp.on ? "on" : "off"));
        if (h.n_gdn != static_cast<std::uint32_t>(I.rec.blocks()) || h.n_qsa != I.kv_layer.size() || h.ring != I.ring_n() || h.fingerprint != I.state_fingerprint())
            throw std::runtime_error("state file was saved by an engine with a different model or layer layout (fingerprint mismatch)");
        if (h.mtp_n > h.n_past) throw std::runtime_error("state file is corrupt (mtp_n > n_past)");
        if (h.n_past < 1 || static_cast<int>(h.n_past) > I.opt.max_ctx) throw std::runtime_error("state file holds " + std::to_string(h.n_past) + " positions, this engine's max_ctx is " + std::to_string(I.opt.max_ctx));
        note.assign(h.n_note, 0);
        f.read(reinterpret_cast<char*>(note.data()), static_cast<std::streamsize>(h.n_note * 4));
        std::vector<std::int32_t> hist(h.n_past);
        f.read(reinterpret_cast<char*>(hist.data()), static_cast<std::streamsize>(hist.size() * 4));
        if (!f) throw std::runtime_error("state file is truncated");
        I.reset_state();
        I.kv_ensure(static_cast<int>(h.n_past) + 1);   // addressable (and zeroed by the hand-over) before the rows are written
        std::vector<std::uint8_t> buf;
        auto get = [&](void* dev, std::size_t bytes) {   // file -> device in 64 MiB pieces
            constexpr std::size_t kPiece = 64u << 20;
            for (std::size_t o = 0; o < bytes; o += kPiece) {
                const std::size_t n = std::min(kPiece, bytes - o);
                buf.resize(n);
                f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(n));
                if (!f) throw std::runtime_error("state file is truncated");
                MAAVO_HIP(hipMemcpy(static_cast<std::uint8_t*>(dev) + o, buf.data(), n, hipMemcpyHostToDevice));
            }
        };
        const int np = static_cast<int>(h.n_past), mtp_n = static_cast<int>(h.mtp_n);
        for (const auto& [dev, bytes] : I.fixed_ranges(np, mtp_n)) get(dev, bytes);
        for (std::size_t r = 0; r < I.kvr.size(); ++r) get(I.kvr[r].base(), I.park_kv_bytes(r, np, mtp_n));
        f.peek();
        if (!f.eof()) throw std::runtime_error("state file has trailing bytes");
        I.n_past = static_cast<int>(h.n_past);
        I.rec.rebase(I.n_past);
        I.history = std::move(hist);
        if (I.mtp.on) I.mtp.n = static_cast<int>(h.mtp_n);
        I.no_window();
        return true;
    } catch (const std::exception& e) {
        error = e.what();
        I.reset_state();   // never leave a half-loaded sequence behind
        return false;
    }
}

} // namespace maavo::engine
