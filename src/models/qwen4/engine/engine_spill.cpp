// The NVMe tier of parked sessions.
#include "models/qwen4/engine/engine_impl.h"

#include <condition_variable>
#include <deque>
#include <immintrin.h>
#include <mutex>
#include <thread>

#include "platform/platform_spill.h"

namespace maavo::engine {

// ---- NVMe tier of parked sessions ------------------------------------------------------------------------------------------------------------------
// File: [header, padded to 4 KiB][image stream, chunks of 16 MiB (chunk k = pool page k), the last one padded to 4 KiB][checkpoints, each padded to 4 KiB, in pieces of 16 MiB].
// Header: SpillHeader, then int32 history[n_hist], uint32 segs per region[n_regions], {dev_off, len, host_off} u64 x 3 [n_segs], {pos, hash} u64 x 2 [n_ckpt], {first, nx << 32 | ny, hash} u64 x 3
// [n_images], u64 chunk hash[n_chunks].
namespace {
constexpr char kSpillMagic[8] = {'M', 'A', 'A', 'V', 'O', 'P', 'K', '1'};
constexpr std::uint32_t kSpillVersion = 3;   // 3: images
constexpr std::size_t kSpillChunk = ParkPool::kPage;
constexpr std::size_t kSpillAl = platform::kSpillAlignment;
struct SpillHeader {
    char magic[8];
    std::uint32_t version, n_past, mtp_n, n_hist, n_regions, n_segs, n_ckpt, n_chunks;
    std::uint64_t build, model_fp, layout_fp, tag;
    std::uint64_t header_bytes, tail, image_bytes, fixed, dead, ckpt_bytes, ckpt_off, file_bytes;
    std::uint64_t dirty_tail;  // position and hash reconstructed from checked history
    std::uint64_t n_images;
    std::uint64_t header_hash;   // spill_hash of the header bytes with this field 0
};
std::uint64_t spill_hash(const void* p, std::size_t n) {   // 4 independent multiply chains over 64-bit words (n: multiple of 32 bytes), then the tail; not cryptographic
    const auto* w = static_cast<const std::uint64_t*>(p);
    std::uint64_t a = 0x9E3779B97F4A7C15ull, b = 0xC2B2AE3D27D4EB4Full, c = 0x165667B19E3779F9ull, d = 0x27D4EB2F165667C5ull;
    constexpr std::uint64_t K = 0x100000001B3ull * 0x9E3779B1ull | 1;
    const std::size_t nw = n / 8, n4 = nw / 4 * 4;
    for (std::size_t i = 0; i < n4; i += 4) { a = (a ^ w[i]) * K; b = (b ^ w[i + 1]) * K; c = (c ^ w[i + 2]) * K; d = (d ^ w[i + 3]) * K; }
    for (std::size_t i = n4; i < nw; ++i) a = (a ^ w[i]) * K;
    const auto* t = static_cast<const std::uint8_t*>(p) + nw * 8;
    for (std::size_t i = 0; i < n % 8; ++i) b = (b ^ t[i]) * K;
    std::uint64_t h = a ^ (b << 1 | b >> 63) ^ (c << 7 | c >> 57) ^ (d << 17 | d >> 47) ^ n;
    h ^= h >> 33; h *= 0xFF51AFD7ED558CCDull; h ^= h >> 33;
    return h;
}
std::uint64_t spill_build_id() {
    static const std::uint64_t id = [] {
        const char* s = __DATE__ " " __TIME__;   // this file's build: a file of another build is stale
        std::uint64_t h = 1469598103934665603ull;
        for (; *s; ++s) { h ^= static_cast<unsigned char>(*s); h *= 1099511628211ull; }
        return h;
    }();
    return id;
}
struct SpillChunk {
    std::uint64_t file_off = 0;
    std::size_t len = 0;        // bytes moved (multiple of 4 KiB)
    std::size_t valid = 0;      // of which data (the rest is padding)
    int stream = -1;            // stream chunk index, or -1
    int ckpt = -1;              // checkpoint index, or -1
    std::size_t ck_off = 0;     // offset inside that checkpoint
};
std::vector<SpillChunk> spill_chunks(std::uint64_t header_bytes, std::size_t tail, std::size_t ckpt_bytes, int n_ckpt, std::uint64_t& ckpt_off, std::uint64_t& file_bytes) {
    std::vector<SpillChunk> out;
    const std::size_t st = align_up(tail, kSpillAl);
    for (std::size_t o = 0, k = 0; o < st; o += kSpillChunk, ++k) {
        SpillChunk c;
        c.file_off = header_bytes + o;
        c.len = std::min(kSpillChunk, st - o);
        c.valid = std::min(kSpillChunk, tail - o);
        c.stream = static_cast<int>(k);
        out.push_back(c);
    }
    ckpt_off = header_bytes + st;
    const std::size_t cb = align_up(ckpt_bytes, kSpillAl);
    for (int j = 0; j < n_ckpt; ++j)
        for (std::size_t o = 0; o < cb; o += kSpillChunk) {
            SpillChunk c;
            c.file_off = ckpt_off + static_cast<std::uint64_t>(j) * cb + o;
            c.len = std::min(kSpillChunk, cb - o);
            c.valid = std::min(kSpillChunk, ckpt_bytes - o);
            c.ckpt = j;
            c.ck_off = o;
            out.push_back(c);
        }
    file_bytes = ckpt_off + static_cast<std::uint64_t>(n_ckpt) * cb;
    return out;
}
}   // namespace

struct SpillStaging {
    std::uint8_t* slot[2 * Engine::kSpillSlots] = {};   // [0, kSpillSlots): writes, [kSpillSlots, 2 kSpillSlots): restores (a restore may read while a write runs)
    hipEvent_t ev[2 * Engine::kSpillSlots] = {};
    int threads = 4;
    std::atomic<int> fault{0};
    ~SpillStaging() {
        for (auto* p : slot) if (p) (void)hipHostFree(p);
        for (auto e : ev) if (e) (void)hipEventDestroy(e);
    }
};

void Engine::debug_spill_fault(int kind) { if (impl_->spill) impl_->spill->fault = kind; }

bool Engine::spill_configure(int threads, std::string& error) {
    Impl& I = *impl_;
    try {
        if (!I.park_pool) throw std::runtime_error("unavailable: the spill tier needs the park pool (park_configure)");
        if (threads < 1 || threads > 16) throw std::runtime_error("spill threads must be 1..16");
        if (!I.spill) {
            auto s = std::make_shared<SpillStaging>();
            for (int i = 0; i < 2 * kSpillSlots; ++i) {
                void* p = nullptr;
                const hipError_t e = hipHostMalloc(&p, kSpillChunk, hipHostMallocDefault);
                if (e != hipSuccess) throw std::runtime_error(std::string("unavailable: hipHostMalloc of a spill staging slot failed: ") + hipGetErrorString(e));
                s->slot[i] = static_cast<std::uint8_t*>(p);
                MAAVO_HIP(hipEventCreateWithFlags(&s->ev[i], hipEventDisableTiming));
            }
            I.spill = std::move(s);
        }
        I.spill->threads = threads;
        return true;
    } catch (const std::exception& e) {
        error = e.what();
        I.spill.reset();
        return false;
    }
}

namespace {
// identity of the image layout: a file written by an engine with other KV / MTP / ring options or other region sizes is not loaded
std::uint64_t spill_layout_fp(bool kv_int8, bool mtp_on, std::size_t ring, std::size_t fixed, std::size_t nr, std::size_t ckpt_bytes) {
    std::uint64_t h = 1469598103934665603ull;
    for (std::uint64_t v : {std::uint64_t(kv_int8), std::uint64_t(mtp_on), std::uint64_t(ring), std::uint64_t(fixed), std::uint64_t(nr), std::uint64_t(ckpt_bytes)}) { h ^= v; h *= 1099511628211ull; }
    return h;
}
double ms_since(std::chrono::steady_clock::time_point t) { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count(); }
}   // namespace

bool Engine::spill_write(const ParkedState* img, const std::string& path, std::uint64_t tag, int max_ckpts, SpillIo& io, std::string& error) {
    Impl& I = *impl_;
    io = SpillIo{};
    const auto t0 = std::chrono::steady_clock::now();
    platform::SpillFile f;
    bool created = false;
    hipError_t drained = hipSuccess;
    std::uint8_t* hbuf = nullptr;
    try {
        SpillStaging* S = I.spill.get();
        if (!S) throw std::runtime_error("unavailable: no spill tier (spill_configure was not called or failed)");
        // the source: a parked image (pool pages) or the live sequence (device ranges in the order of a full park)
        using Seg = ParkedState::Seg;
        std::vector<std::vector<Seg>> segs;
        std::vector<std::int32_t> hist;
        std::vector<ImageSpan> images;
        std::vector<const Impl::Ckpt*> ck_all;
        Impl::Ranges fx;
        std::size_t fixed = 0, tail = 0, dead = 0, image_bytes = 0;
        int np = 0, mtp_n = 0;
        const std::size_t nr = I.kv_layer.size() * 6;
        if (img) {
            if (img->owner != &I) throw std::runtime_error("spill_write: the image was parked by another engine");
            if (img->pages.empty() || img->n_past < 1) throw std::runtime_error("spill_write: empty image");
            segs = img->segs;
            hist = img->history;
            images = img->images;
            np = img->n_past;
            mtp_n = img->mtp_n;
            fixed = img->fixed;
            tail = img->tail;
            dead = img->dead;
            image_bytes = img->bytes;
            for (const auto& c : img->ckpts) ck_all.push_back(&c);
        } else {
            if (I.n_past < 1 || static_cast<int>(I.history.size()) != I.n_past) throw std::runtime_error("nothing to spill (n_past " + std::to_string(I.n_past) + ")");
            I.settle();
            MAAVO_HIP(hipStreamSynchronize(I.stream));
            const Impl::ParkPlan P = I.park_plan(nullptr);
            fx = I.fixed_ranges(I.n_past, I.mtp.on ? I.mtp.n : 0);
            segs.assign(nr, {});
            std::size_t host = P.fixed;
            for (std::size_t r = 0; r < nr; ++r)
                if (P.now[r]) { segs[r].push_back({0, P.now[r], host}); host += P.now[r]; }
            hist = I.history;
            images = I.images;
            np = I.n_past;
            mtp_n = I.mtp.on ? I.mtp.n : 0;
            fixed = P.fixed;
            tail = host;
            image_bytes = P.total;
            for (const auto& c : I.ckpts) ck_all.push_back(&c);
            io.from_device = true;
        }
        // Same ascending suffix as park(). The routing anchor is not a checkpoint cutoff.
        if (max_ckpts < 0) throw std::runtime_error("negative spill checkpoint count");
        if (ck_all.size() > static_cast<std::size_t>(max_ckpts)) ck_all.erase(ck_all.begin(), ck_all.end() - max_ckpts);
        const auto& ck = ck_all;
        std::size_t nseg = 0;
        for (const auto& v : segs) nseg += v.size();
        // header (its size first: the chunk table is part of it)
        const std::size_t meta = sizeof(SpillHeader) + hist.size() * 4 + nr * 4 + nseg * 24 + ck.size() * 16 + images.size() * 24;
        std::size_t n_chunks = 0;
        {
            std::uint64_t co = 0, fb = 0;
            n_chunks = spill_chunks(0, tail, I.ckpt_bytes_one, static_cast<int>(ck.size()), co, fb).size();
        }
        const std::size_t hb = align_up(meta + n_chunks * 8, kSpillAl);
        std::uint64_t ckpt_off = 0, file_bytes = 0;
        const std::vector<SpillChunk> chunks = spill_chunks(hb, tail, I.ckpt_bytes_one, static_cast<int>(ck.size()), ckpt_off, file_bytes);
        hbuf = static_cast<std::uint8_t*>(platform::aligned_alloc(hb));
        if (!hbuf) throw std::runtime_error("spill_write: cannot allocate the header buffer");
        std::memset(hbuf, 0, hb);
        if (!platform::spill_create(path, file_bytes, f, error)) throw std::runtime_error(error);
        created = true;
        // the chunks: writer threads take them from a queue; a chunk of a parked image is written straight from its pool page, the others go through a staging slot (filled by
        // device copies of the live sequence, or a copy of a checkpoint), freed when its write is done
        std::vector<std::uint64_t> hashes(chunks.size(), 0);
        struct Job { std::size_t ci; const std::uint8_t* buf; int slot; bool ev; };
        std::mutex m;
        std::condition_variable cv;
        std::deque<Job> q;
        bool closing = false;
        bool slot_busy[kSpillSlots] = {};
        std::atomic<bool> fail{false};
        std::string ferr;
        const bool inject = S->fault.load() == 1;
        if (inject) S->fault = 0;
        std::atomic<bool> injected{false};
        const auto tio = std::chrono::steady_clock::now();
        std::vector<std::thread> th;
        auto finish = [&] {
            if (closing) return;
            {
                std::lock_guard<std::mutex> lk(m);
                closing = true;
            }
            cv.notify_all();
            for (auto& t : th) t.join();
            // Includes DMA submitted before a failed event record or queue insertion.
            if (!img) drained = hipStreamSynchronize(I.stream);
        };
        struct WriterGuard {
            decltype(finish)& close;
            ~WriterGuard() { close(); }
        };
        std::exception_ptr worker_error;
        WriterGuard guard{finish};
        for (int t = 0; t < S->threads; ++t)
            th.emplace_back([&] { try {
                for (;;) {
                    Job j;
                    {
                        std::unique_lock<std::mutex> lk(m);
                        cv.wait(lk, [&] { return !q.empty() || closing; });
                        if (q.empty()) return;
                        j = q.front();
                        q.pop_front();
                    }
                    std::string e;
                    bool ok = true;
                    if (j.ev && hipEventSynchronize(S->ev[j.slot]) != hipSuccess) { ok = false; e = "hipEventSynchronize failed"; }
                    if (ok && !fail) {
                        hashes[j.ci] = spill_hash(j.buf, chunks[j.ci].len);
                        if (inject && !injected.exchange(true)) { ok = false; e = "pwrite: No space left on device (injected by debug_spill_fault)"; }
                        else ok = platform::spill_pwrite(f, chunks[j.ci].file_off, j.buf, chunks[j.ci].len, e);
                    }
                    std::lock_guard<std::mutex> lk(m);
                    if (!ok && !fail.exchange(true)) ferr = e;
                    if (j.slot >= 0) slot_busy[j.slot] = false;
                    cv.notify_all();
                }
            } catch (...) {
                std::lock_guard<std::mutex> lk(m);
                if (!fail.exchange(true)) worker_error = std::current_exception();
                cv.notify_all();
            } });
        // device ranges of the live stream, in stream order
        struct Span { std::size_t host; std::uint8_t* dev; std::size_t len; };
        std::vector<Span> spans;
        if (!img) {
            std::size_t h = 0;
            for (const auto& r : fx) { spans.push_back({h, r.first, r.second}); h += r.second; }
            for (std::size_t r = 0; r < nr; ++r)
                for (const auto& g : segs[r]) spans.push_back({g.host_off, static_cast<std::uint8_t*>(I.kvr[r].base()) + g.dev_off, g.len});
        }
        int next_slot = 0;
        for (std::size_t ci = 0; ci < chunks.size() && !fail; ++ci) {
            const SpillChunk& c = chunks[ci];
            Job j{ci, nullptr, -1, false};
            if (c.stream >= 0 && img) {
                j.buf = img->pages.at(static_cast<std::size_t>(c.stream));
            } else {
                {
                    std::unique_lock<std::mutex> lk(m);
                    cv.wait(lk, [&] { return !slot_busy[next_slot] || fail; });
                    if (fail) break;
                    slot_busy[next_slot] = true;
                }
                j.slot = next_slot;
                std::uint8_t* buf = S->slot[next_slot];
                next_slot = (next_slot + 1) % kSpillSlots;
                if (c.stream >= 0) {
                    const std::size_t a = static_cast<std::size_t>(c.stream) * kSpillChunk, b = a + c.valid;
                    for (const Span& s : spans) {
                        const std::size_t lo = std::max(a, s.host), hi = std::min(b, s.host + s.len);
                        if (lo < hi) MAAVO_HIP(hipMemcpyAsync(buf + (lo - a), s.dev + (lo - s.host), hi - lo, hipMemcpyDeviceToHost, I.stream));
                    }
                    if (S->fault.load() == 4) {
                        S->fault = 0;
                        throw std::runtime_error("spill producer failure after DMA submission (injected)");
                    }
                    MAAVO_HIP(hipEventRecord(S->ev[j.slot], I.stream));
                    j.ev = true;
                } else {
                    std::memcpy(buf, ck[static_cast<std::size_t>(c.ckpt)]->blob.get() + c.ck_off, c.valid);
                    if (c.len > c.valid) std::memset(buf + c.valid, 0, c.len - c.valid);
                }
                j.buf = buf;
            }
            std::lock_guard<std::mutex> lk(m);
            q.push_back(j);
            cv.notify_all();
        }
        finish();
        MAAVO_HIP(drained);
        if (worker_error) std::rethrow_exception(worker_error);
        if (fail) throw std::runtime_error(ferr);
        // the header, last
        SpillHeader h{};
        std::memcpy(h.magic, kSpillMagic, 8);
        h.version = kSpillVersion;
        h.dirty_tail = img ? img->dirty_tail : I.tail_dirty();
        h.n_images = images.size();
        h.n_past = static_cast<std::uint32_t>(np);
        h.mtp_n = static_cast<std::uint32_t>(mtp_n);
        h.n_hist = static_cast<std::uint32_t>(hist.size());
        h.n_regions = static_cast<std::uint32_t>(nr);
        h.n_segs = static_cast<std::uint32_t>(nseg);
        h.n_ckpt = static_cast<std::uint32_t>(ck.size());
        h.n_chunks = static_cast<std::uint32_t>(chunks.size());
        h.build = spill_build_id();
        h.model_fp = I.state_fingerprint();
        h.layout_fp = spill_layout_fp(I.opt.kv_int8, I.mtp.on, I.ring_n(), fixed, nr, I.ckpt_bytes_one);
        h.tag = tag;
        h.header_bytes = hb;
        h.tail = tail;
        h.image_bytes = image_bytes;
        h.fixed = fixed;
        h.dead = dead;
        h.ckpt_bytes = I.ckpt_bytes_one;
        h.ckpt_off = ckpt_off;
        h.file_bytes = file_bytes;
        std::uint8_t* w = hbuf + sizeof(SpillHeader);
        auto put = [&](const void* p, std::size_t n) { std::memcpy(w, p, n); w += n; };
        put(hist.data(), hist.size() * 4);
        for (const auto& v : segs) { const std::uint32_t n = static_cast<std::uint32_t>(v.size()); put(&n, 4); }
        for (const auto& v : segs) for (const auto& g : v) { const std::uint64_t x[3] = {g.dev_off, g.len, g.host_off}; put(x, 24); }
        for (const auto* c : ck) { const std::uint64_t x[2] = {static_cast<std::uint64_t>(c->pos), c->hash}; put(x, 16); }
        for (const ImageSpan& s : images) { const std::uint64_t x[3] = {static_cast<std::uint64_t>(s.first), static_cast<std::uint64_t>(s.nx) << 32 | static_cast<std::uint32_t>(s.ny), s.hash}; put(x, 24); }
        put(hashes.data(), hashes.size() * 8);
        std::memcpy(hbuf, &h, sizeof h);
        h.header_hash = spill_hash(hbuf, hb);
        std::memcpy(hbuf, &h, sizeof h);
        if (!platform::spill_pwrite(f, 0, hbuf, hb, error)) throw std::runtime_error(error);
        io.io_ms = ms_since(tio);
        platform::spill_close(f);
        platform::aligned_free(hbuf);
        io.bytes = file_bytes;
        io.image_bytes = image_bytes;
        io.n_past = np;
        io.n_ckpt = static_cast<int>(ck.size());
        io.ms = ms_since(t0);
        return true;
    } catch (const std::exception& e) {
        error = e.what();
        platform::spill_close(f);
        if (hbuf) platform::aligned_free(hbuf);
        std::string e2;
        if (drained != hipSuccess) error += std::string("; spill drain: ") + hipGetErrorString(drained);
        if (created && !platform::spill_remove(path, e2)) error += "; partial file cleanup: " + e2;
        io.ms = ms_since(t0);
        return false;
    }
}

struct Engine::SpillRestore {
    Impl* I = nullptr;
    SpillStaging* S = nullptr;
    platform::SpillFile f;
    SpillHeader h{};
    std::vector<std::int32_t> hist;
    std::vector<ImageSpan> images;
    std::vector<std::vector<ParkedState::Seg>> segs;
    std::vector<std::pair<int, std::uint64_t>> ck;   // pos, hash
    std::vector<std::uint64_t> hashes;
    std::vector<SpillChunk> chunks;
    std::vector<int> slot_of, prev_of;               // per chunk: staging slot (-1: a pool page) and the chunk that used the slot before (-1: none)
    bool into_pool = false;
    std::shared_ptr<ParkPool> pool;
    std::vector<std::uint8_t*> pages;                // into_pool: the image's pages (given back unless handed over)
    std::mutex m;
    std::condition_variable cv;
    std::vector<int> state;                          // 0 pending, 1 read and checked, 2 failed
    std::vector<char> issued, ev_used;
    std::string ferr;
    std::atomic<std::size_t> next{0};
    std::atomic<bool> stop{false};
    std::vector<std::thread> th;
    int fault = 0;
    std::chrono::steady_clock::time_point t_begin, t_io0, t_io1;
    std::mutex tm;
    double alloc_ms = 0;
    std::uint8_t* buf_of(std::size_t ci) const {
        return slot_of[ci] < 0 ? pages.at(static_cast<std::size_t>(chunks[ci].stream)) : S->slot[Engine::kSpillSlots + slot_of[ci]];
    }
    void reader() {
        for (;;) {
            const std::size_t ci = next++;
            if (ci >= chunks.size() || stop) return;
            std::string e;
            bool ok = true;
            if (prev_of[ci] >= 0) {   // the slot is free once the previous chunk's device copies are done
                std::unique_lock<std::mutex> lk(m);
                cv.wait(lk, [&] { return issued[static_cast<std::size_t>(prev_of[ci])] || stop; });
                if (stop) return;
                const bool ev = ev_used[static_cast<std::size_t>(prev_of[ci])];
                lk.unlock();
                if (ev && hipEventSynchronize(S->ev[Engine::kSpillSlots + slot_of[ci]]) != hipSuccess) { ok = false; e = "hipEventSynchronize failed"; }
            }
            std::uint8_t* buf = buf_of(ci);
            if (ok) {
                if (fault == 2 && ci == 0) { ok = false; e = "pread: Input/output error (injected by debug_spill_fault)"; }
                else ok = platform::spill_pread(f, chunks[ci].file_off, buf, chunks[ci].len, e);
            }
            {
                std::lock_guard<std::mutex> lk(tm);
                t_io1 = std::chrono::steady_clock::now();
            }
            if (ok) {
                if (fault == 3 && ci == 0) buf[100] ^= 0x5A;
                if (spill_hash(buf, chunks[ci].len) != hashes[ci]) { ok = false; e = "checksum mismatch in chunk " + std::to_string(ci) + " (file offset " + std::to_string(chunks[ci].file_off) + ")"; }
            }
            std::lock_guard<std::mutex> lk(m);
            state[ci] = ok ? 1 : 2;
            if (!ok && ferr.empty()) ferr = e;
            cv.notify_all();
        }
    }
    void halt() {
        stop = true;
        { std::lock_guard<std::mutex> lk(m); cv.notify_all(); }
        for (auto& t : th) t.join();
        th.clear();
        platform::spill_close(f);
        if (pool && !pages.empty()) pool->give(pages);
    }
    ~SpillRestore() { halt(); }
};

Engine::SpillRestorePtr Engine::spill_restore_begin(const std::string& path, std::uint64_t tag, bool into_pool, std::string& error) {
    Impl& I = *impl_;
    auto del = [](SpillRestore* p) { delete p; };
    SpillRestorePtr job(nullptr, del);
    std::uint8_t* hbuf = nullptr;
    try {
        if (!I.spill) throw std::runtime_error("unavailable: no spill tier (spill_configure was not called or failed)");
        job.reset(new SpillRestore());
        SpillRestore& J = *job;
        J.I = &I;
        J.S = I.spill.get();
        J.t_begin = std::chrono::steady_clock::now();
        J.fault = J.S->fault.exchange(0);
        if (J.fault == 1 || J.fault == 4) J.S->fault = J.fault;   // a write fault waits for the next write
        std::uint64_t fsize = 0;
        if (!platform::spill_open_read(path, J.f, fsize, error)) throw std::runtime_error(error);
        // header: the first 4 KiB, then the rest
        hbuf = static_cast<std::uint8_t*>(platform::aligned_alloc(kSpillAl));
        if (!hbuf) throw std::runtime_error("cannot allocate the header buffer");
        if (!platform::spill_pread(J.f, 0, hbuf, kSpillAl, error)) throw std::runtime_error(error);
        std::memcpy(&J.h, hbuf, sizeof J.h);
        const SpillHeader& h = J.h;
        auto stale = [&](const std::string& why) { return std::runtime_error("stale spill file (" + why + ")"); };
        if (std::memcmp(h.magic, kSpillMagic, 8) != 0) throw stale("not a spill file");
        if (h.version != kSpillVersion) throw stale("format version " + std::to_string(h.version) + ", this build reads " + std::to_string(kSpillVersion));
        if (h.build != spill_build_id()) throw stale("written by another build");
        if (h.model_fp != I.state_fingerprint()) throw stale("written for another model");
        const std::size_t nr = I.kv_layer.size() * 6;
        if (h.layout_fp != spill_layout_fp(I.opt.kv_int8, I.mtp.on, I.ring_n(), h.fixed, nr, I.ckpt_bytes_one) || h.n_regions != nr) throw stale("written with another KV / MTP / ring layout");
        if (h.tag != tag) throw stale("tag " + std::to_string(h.tag) + ", expected " + std::to_string(tag) + ": another session's file");
        if (h.file_bytes != fsize || h.header_bytes < kSpillAl || h.header_bytes % kSpillAl || h.header_bytes > fsize) throw stale("size " + std::to_string(fsize) + " does not match the header");
        if (h.n_past < 1 || h.n_hist != h.n_past || h.n_past > static_cast<std::uint32_t>(I.opt.max_ctx)) throw stale("n_past " + std::to_string(h.n_past));
        if (h.header_bytes > kSpillAl) {
            std::uint8_t* big = static_cast<std::uint8_t*>(platform::aligned_alloc(h.header_bytes));
            if (!big) throw std::runtime_error("cannot allocate the header buffer");
            std::memcpy(big, hbuf, kSpillAl);
            platform::aligned_free(hbuf);
            hbuf = big;
            if (!platform::spill_pread(J.f, kSpillAl, hbuf + kSpillAl, h.header_bytes - kSpillAl, error)) throw std::runtime_error(error);
        }
        {
            SpillHeader z = h;
            z.header_hash = 0;
            std::memcpy(hbuf, &z, sizeof z);
            if (spill_hash(hbuf, h.header_bytes) != h.header_hash) throw std::runtime_error("checksum mismatch in the spill file header");
        }
        if (h.n_images > h.n_past) throw stale("image table");
        const std::size_t meta = sizeof(SpillHeader) + std::size_t(h.n_hist) * 4 + nr * 4 + std::size_t(h.n_segs) * 24 + std::size_t(h.n_ckpt) * 16 + h.n_images * 24 + std::size_t(h.n_chunks) * 8;
        if (meta > h.header_bytes) throw stale("header tables larger than the header");
        const std::uint8_t* rp = hbuf + sizeof(SpillHeader);
        auto get = [&](void* p, std::size_t n) { std::memcpy(p, rp, n); rp += n; };
        J.hist.resize(h.n_hist);
        get(J.hist.data(), J.hist.size() * 4);
        std::vector<std::uint32_t> cnt(nr);
        get(cnt.data(), nr * 4);
        J.segs.assign(nr, {});
        std::size_t nseg = 0;
        for (std::size_t r = 0; r < nr; ++r) {
            nseg += cnt[r];
            if (nseg > h.n_segs) throw stale("segment table");
            for (std::uint32_t k = 0; k < cnt[r]; ++k) {
                std::uint64_t x[3];
                get(x, 24);
                if (x[2] + x[1] > h.tail) throw stale("segment beyond the stream");
                J.segs[r].push_back({x[0], x[1], x[2]});
            }
        }
        if (nseg != h.n_segs) throw stale("segment count");
        for (std::uint32_t k = 0; k < h.n_ckpt; ++k) {
            std::uint64_t x[2];
            get(x, 16);
            if (x[0] < 1 || x[0] > h.n_past || x[1] != Impl::fnv(J.hist.data(), static_cast<int>(x[0]))) throw stale("checkpoint " + std::to_string(k) + " does not belong to the history");
            J.ck.emplace_back(static_cast<int>(x[0]), x[1]);
        }
        for (std::uint64_t k = 0; k < h.n_images; ++k) {
            std::uint64_t x[3];
            get(x, 24);
            J.images.push_back({static_cast<int>(x[0]), static_cast<int>(x[1] >> 32), static_cast<int>(x[1] & 0xFFFFFFFFu), x[2]});
        }
        for (int p = 0; p < static_cast<int>(h.n_hist); ++p)
            if (!image_token_fits(J.images, p, J.hist[p])) throw stale("the images do not belong to the history");
        J.hashes.resize(h.n_chunks);
        get(J.hashes.data(), J.hashes.size() * 8);
        std::uint64_t co = 0, fb = 0;
        J.chunks = spill_chunks(h.header_bytes, h.tail, h.ckpt_bytes, static_cast<int>(h.n_ckpt), co, fb);
        if (J.chunks.size() != h.n_chunks || co != h.ckpt_off || fb != h.file_bytes) throw stale("chunk table");
        platform::aligned_free(hbuf);
        hbuf = nullptr;
        // destination: new pool pages for the stream when asked and the pool has room, staging slots otherwise (and for the checkpoints)
        const std::size_t n_stream = (h.tail + kSpillChunk - 1) / kSpillChunk;
        if (into_pool && I.park_pool && I.park_pool->can_take() >= n_stream * kSpillChunk) {
            J.pages = I.park_pool->take(n_stream * kSpillChunk, J.alloc_ms);
            J.pool = I.park_pool;
            J.into_pool = true;
        }
        J.slot_of.assign(J.chunks.size(), -1);
        J.prev_of.assign(J.chunks.size(), -1);
        int ring = 0;
        std::vector<int> last(kSpillSlots, -1);
        for (std::size_t ci = 0; ci < J.chunks.size(); ++ci) {
            if (J.into_pool && J.chunks[ci].stream >= 0) continue;
            const int s = ring++ % kSpillSlots;
            J.slot_of[ci] = s;
            J.prev_of[ci] = last[static_cast<std::size_t>(s)];
            last[static_cast<std::size_t>(s)] = static_cast<int>(ci);
        }
        J.state.assign(J.chunks.size(), 0);
        J.issued.assign(J.chunks.size(), 0);
        J.ev_used.assign(J.chunks.size(), 0);
        J.t_io0 = J.t_io1 = std::chrono::steady_clock::now();
        for (int t = 0; t < J.S->threads; ++t) J.th.emplace_back([&J] { J.reader(); });
        return job;
    } catch (const std::exception& e) {
        error = e.what();
        if (hbuf) platform::aligned_free(hbuf);
        return SpillRestorePtr(nullptr, del);
    }
}

bool Engine::spill_restore_finish(SpillRestorePtr job, ParkedPtr& image, SpillIo& io, std::string& error) {
    Impl& I = *impl_;
    io = SpillIo{};
    image.reset();
    const auto t0 = std::chrono::steady_clock::now();
    try {
        if (!job) throw std::logic_error("spill_restore_finish: no job");
        SpillRestore& J = *job;
        if (J.I != &I) throw std::logic_error("spill_restore_finish: the job belongs to another engine");
        const SpillHeader& h = J.h;
        io.begin_ms = std::chrono::duration<double, std::milli>(t0 - J.t_begin).count();
        I.reset_state();
        I.kv_ensure(static_cast<int>(h.n_past) + 1);
        io.kv_ms = ms_since(t0);
        // device ranges in stream order: the fixed part, then every segment
        struct Span { std::size_t host; std::uint8_t* dev; std::size_t len; };
        std::vector<Span> spans;
        std::size_t hpos = 0, live = 0;
        for (const auto& [dev, n] : I.fixed_ranges(static_cast<int>(h.n_past), static_cast<int>(h.mtp_n))) { spans.push_back({hpos, dev, n}); hpos += n; }
        if (hpos != h.fixed) throw std::logic_error("spill restore: image layout mismatch (fixed part)");
        live = hpos;
        for (std::size_t r = 0; r < J.segs.size(); ++r) {
            std::size_t have = 0;
            for (const auto& g : J.segs[r]) { spans.push_back({g.host_off, static_cast<std::uint8_t*>(I.kvr[r].base()) + g.dev_off, g.len}); have += g.len; }
            if (have != I.park_kv_bytes(r, static_cast<int>(h.n_past), static_cast<int>(h.mtp_n))) throw std::logic_error("spill restore: image layout mismatch (region " + std::to_string(r) + ")");
            live += have;
        }
        if (live != h.image_bytes) throw std::logic_error("spill restore: image size mismatch");
        std::sort(spans.begin(), spans.end(), [](const Span& a, const Span& b) { return a.host < b.host; });
        std::vector<Impl::Ckpt> cks(J.ck.size());
        for (std::size_t j = 0; j < cks.size(); ++j) {
            cks[j].pos = J.ck[j].first;
            cks[j].hash = J.ck[j].second;
            if (!I.blob_pool.empty()) { cks[j].blob = std::move(I.blob_pool.back()); I.blob_pool.pop_back(); }
            else cks[j].blob = std::unique_ptr<std::uint8_t[]>(new std::uint8_t[I.ckpt_bytes_one]);
        }
        std::size_t sp = 0;   // first span that can still overlap the next stream chunk
        for (std::size_t ci = 0; ci < J.chunks.size(); ++ci) {
            const SpillChunk& c = J.chunks[ci];
            {
                const auto tw = std::chrono::steady_clock::now();
                std::unique_lock<std::mutex> lk(J.m);
                J.cv.wait(lk, [&] { return J.state[ci] != 0; });
                io.wait_ms += ms_since(tw);
                if (J.state[ci] == 2) throw std::runtime_error(J.ferr.empty() ? std::string("spill read failed") : J.ferr);
            }
            std::uint8_t* buf = J.buf_of(ci);
            bool ev = false;
            if (c.stream >= 0) {
                const std::size_t a = static_cast<std::size_t>(c.stream) * kSpillChunk, b = a + c.valid;
                while (sp < spans.size() && spans[sp].host + spans[sp].len <= a) ++sp;
                for (std::size_t k = sp; k < spans.size() && spans[k].host < b; ++k) {
                    const Span& s = spans[k];
                    const std::size_t lo = std::max(a, s.host), hi = std::min(b, s.host + s.len);
                    if (lo < hi) MAAVO_HIP(hipMemcpyAsync(s.dev + (lo - s.host), buf + (lo - a), hi - lo, hipMemcpyHostToDevice, I.stream));
                }
                if (J.slot_of[ci] >= 0) { MAAVO_HIP(hipEventRecord(J.S->ev[kSpillSlots + J.slot_of[ci]], I.stream)); ev = true; }
            } else {
                std::memcpy(cks[static_cast<std::size_t>(c.ckpt)].blob.get() + c.ck_off, buf, c.valid);
            }
            std::lock_guard<std::mutex> lk(J.m);
            J.ev_used[ci] = ev;
            J.issued[ci] = 1;
            J.cv.notify_all();
        }
        MAAVO_HIP(hipStreamSynchronize(I.stream));
        for (auto& t : J.th) t.join();
        J.th.clear();
        io.io_ms = std::chrono::duration<double, std::milli>(J.t_io1 - J.t_io0).count();
        // the sequence is live (as after unpark)
        I.n_past = static_cast<int>(h.n_past);
        I.rec.rebase(I.n_past);
        I.history = J.hist;
        I.images = J.images;
        if (h.dirty_tail) { I.tail_pos = I.n_past; I.tail_hash = Impl::fnv(I.history.data(), I.n_past); }
        if (I.mtp.on) I.mtp.n = static_cast<int>(h.mtp_n);
        I.no_window();
        for (auto& c : cks) I.ckpts.push_back(std::move(c));
        I.blob_pool_trim();
        if (J.into_pool) {
            auto st = std::make_shared<ParkedState>();
            st->pool = J.pool;
            st->pages = std::move(J.pages);
            J.pages.clear();
            st->bytes = h.image_bytes;
            st->fixed = h.fixed;
            st->tail = h.tail;
            st->dead = h.dead;
            st->segs = std::move(J.segs);
            st->uid = g_park_uid++;
            st->history = I.history;
            st->images = I.images;
            st->dirty_tail = I.tail_dirty();
            st->n_past = I.n_past;
            st->mtp_n = static_cast<int>(h.mtp_n);
            st->owner = &I;
            I.link_uid = st->uid;
            I.lw_np = st->n_past;
            I.lw_mtp = st->mtp_n;
            image = std::move(st);
            io.into_pool = true;
        }
        io.bytes = h.file_bytes;
        io.image_bytes = h.image_bytes;
        io.n_past = I.n_past;
        io.n_ckpt = static_cast<int>(J.ck.size());
        io.ms = io.begin_ms + ms_since(t0);
        J.halt();
        return true;
    } catch (const std::exception& e) {
        error = e.what();
        if (job) job->halt();
        try { I.reset_state(); } catch (...) {}
        io.ms = ms_since(t0);
        return false;
    }
}

} // namespace maavo::engine
