#include "models/qwen4/engine/expert_cache.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>

#include "core/clock.h"
#include "gpu/hip_check.h"
#include "gpu/module.h"
#include "models/qwen4/engine/moe.h"   // ExpertPtrsHost
#include "models/qwen4/kernels/decode_params.h"   // PCacheRng, PSched

namespace maavo::engine {

namespace {
constexpr int kE = 256;                  // experts per layer
constexpr int kFree = -1, kOff = -2;     // ExpertCache::owner_: no expert; the row is lent or retired
constexpr int kMaxCopies = 64;           // refill copies in flight
constexpr int kCopyWgs = 8;              // workgroups of a refill copy: enough for the whole link, and a wider copy slows the pass beside it more (task V3)
constexpr int kSpare = 32, kSpareMtp = 4;   // free cells of the trunk without landing and of the MTP block, so that refill copies can start at once
constexpr std::size_t kTableBytes = kE * sizeof(gpu::ExpertPtrsHost);
static_assert(sizeof(gpu::ExpertPtrsHost) == 24);

unsigned long long addr(const void* p) { return reinterpret_cast<unsigned long long>(p); }

// Selection probability per token, [layer][expert], from a version 1 usage profile (docs/spec: header, counts, ranks; the ranks are not needed)
std::vector<double> load_profile(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("expert cache: cannot open the usage profile " + path);
    char magic[8];
    std::uint32_t hdr[4];   // version, layers, experts, reserved
    std::uint64_t ntok = 0;
    f.read(magic, 8);
    f.read(reinterpret_cast<char*>(hdr), 16);
    f.read(reinterpret_cast<char*>(&ntok), 8);
    if (!f || std::memcmp(magic, "MAVOEPRF", 8) != 0 || hdr[0] != 1 || hdr[2] != kE || ntok == 0)
        throw std::runtime_error("expert cache: " + path + " is not a version 1 usage profile for " + std::to_string(kE) + " experts");
    std::vector<std::uint32_t> counts(std::size_t(hdr[1]) * kE);
    f.read(reinterpret_cast<char*>(counts.data()), static_cast<std::streamsize>(counts.size() * 4));
    if (!f) throw std::runtime_error("expert cache: short usage profile " + path);
    std::vector<double> p;
    for (const std::uint32_t c : counts) p.push_back(static_cast<double>(c) / static_cast<double>(ntok));
    return p;
}
} // namespace

ExpertCache::ExpertCache(const ExpertCacheCfg& cfg, std::vector<ExpertCacheLayer> layers) : cfg_(cfg), L_(std::move(layers)) {
    if (cfg_.slots < 1 || cfg_.slots > kE) throw std::runtime_error("expert cache: slot count " + std::to_string(cfg_.slots) + " out of range");
    if (cfg_.lend_slots < 0 || cfg_.lend_slots >= cfg_.slots) throw std::runtime_error("expert cache: lend_slots " + std::to_string(cfg_.lend_slots) + " out of range");
    if (!(cfg_.admit_margin >= 0) || !std::isfinite(cfg_.admit_margin) || !(cfg_.halflife > 0)) throw std::runtime_error("expert cache: admission margin or half-life out of range");
    if (!cfg_.arena || L_.empty() || L_.size() > maavo_pk::kLogLayers || cfg_.pitch == 0) throw std::runtime_error("expert cache: no arena or no layers");
    n_trunk_ = static_cast<int>(std::count_if(L_.begin(), L_.end(), [](const ExpertCacheLayer& L) { return L.pool == 0; }));
    const int n_mtp = static_cast<int>(L_.size()) - n_trunk_;
    if (n_trunk_ < 1 || n_mtp > 1 || L_[0].pool != 0 || (n_mtp == 1 && L_.back().pool != 1)) throw std::runtime_error("expert cache: expected the trunk layers and behind them at most one MTP block");
    if (n_mtp == 1 ? cfg_.mtp_slots < 1 || cfg_.mtp_slots > kE : cfg_.mtp_slots != 0) throw std::runtime_error("expert cache: slot count " + std::to_string(cfg_.mtp_slots) + " of the MTP block out of range");
    if (cfg_.pitch % static_cast<std::size_t>(n_trunk_)) throw std::runtime_error("expert cache: a row cannot be divided among the trunk layers");
    rows_ = cfg_.arena + static_cast<std::size_t>(cfg_.mtp_slots) * L_.back().geom.stride;
    pools_.push_back({.first = 0, .n = n_trunk_});
    if (n_mtp == 1) pools_.push_back({.first = n_trunk_, .n = 1});
    const std::size_t nl = L_.size();
    score_.assign(nl * kE, 0.0);
    where_.assign(nl * kE, -1);
    is_dirty_.assign(nl * kE, 0);
    bits_.assign(nl * 4, 0);
    const int row_cells = n_trunk_ * cfg_.slots;
    fixed_ = row_cells + cfg_.mtp_slots;
    owner_.assign(static_cast<std::size_t>(fixed_), kFree);
    for (Pool& P : pools_) {
        const bool trunk = &P == pools_.data();
        const int first = trunk ? 0 : row_cells, cells = trunk ? row_cells : cfg_.mtp_slots;
        P.spare = std::min(!trunk ? kSpareMtp : cfg_.land_cells > 0 ? cfg_.land_cells : kSpare, cells / 4);
        for (int c = first + cells - 1; c >= first; --c) P.free.push_back(c);   // the lowest rows are used first
    }
    reset_stats();
    int low = 0, high = 0;
    MAAVO_HIP(hipDeviceGetStreamPriorityRange(&low, &high));
    hipStream_t hs = nullptr;
    MAAVO_HIP(hipStreamCreateWithPriority(&hs, hipStreamNonBlocking, high));
    stream_ = hs;
    ops_ = std::make_unique<gpu::Launcher>("cache_ops");
    MAAVO_HIP(hipHostMalloc(reinterpret_cast<void**>(&stage_), nl * kTableBytes, hipHostMallocDefault));
    for (auto& l : list_) MAAVO_HIP(hipHostMalloc(reinterpret_cast<void**>(&l), nl * kE * 32, hipHostMallocDefault));
    // Every table and cell starts as zeros written by a shader: no cache line of an earlier allocation at the same address survives
    zero_dev(cfg_.arena, static_cast<std::size_t>(row(cfg_.slots) - cfg_.arena));
    for (const ExpertCacheLayer& L : L_) zero_dev(L.table, kTableBytes);
    write_rng();
}

ExpertCache::~ExpertCache() {
    if (stream_) {
        (void)hipStreamSynchronize(static_cast<hipStream_t>(stream_));
        (void)hipStreamDestroy(static_cast<hipStream_t>(stream_));
    }
    for (const Copy& c : copies_) events_.push_back(c.ev);
    for (void* e : events_) (void)hipEventDestroy(static_cast<hipEvent_t>(e));
    if (stage_) (void)hipHostFree(stage_);
    for (auto* l : list_) if (l) (void)hipHostFree(l);
}

std::uint8_t* ExpertCache::cell_ptr(int cell) const {
    const int row_cells = n_trunk_ * cfg_.slots;
    if (cell < row_cells) return rows_ + static_cast<std::size_t>(cell) * cell_bytes();
    if (cell < fixed_) return cfg_.arena + static_cast<std::size_t>(cell - row_cells) * L_.back().geom.stride;
    return loose_[static_cast<std::size_t>((cell - fixed_) / n_trunk_)] + static_cast<std::size_t>((cell - fixed_) % n_trunk_) * cell_bytes();
}
const std::uint8_t* ExpertCache::lowest() const {
    return loose_.empty() ? rows_ : std::min<const std::uint8_t*>(rows_, *std::min_element(loose_.begin(), loose_.end()));
}
const std::uint8_t* ExpertCache::store_ptr(int key) const {
    const ExpertCacheLayer& L = L_[static_cast<std::size_t>(key / kE)];
    return L.host_dev + static_cast<std::size_t>(key % kE) * L.geom.stride;
}

// ---- errors --------------------------------------------------------------------------------------------------------------------------------------------------

void ExpertCache::poison(const std::string& why) noexcept {
    if (!error_.empty()) return;
    error_ = why;
    std::fprintf(stderr, "expert cache: FAILED: %s\n", why.c_str());
}
void ExpertCache::check() const {
    if (!error_.empty()) throw std::runtime_error("expert cache failed: " + error_);
}
void ExpertCache::device_errors(std::uint64_t n, const std::string& what) {
    st_.device_bad_ptr = n;
    poison(std::to_string(n) + " expert table pointer(s) outside the allowed ranges, read by a kernel (not dereferenced; the host copy was read instead): " + what);
    throw std::runtime_error("expert cache: " + error_);
}
// Runs a step of the controller. An exception in the middle leaves the policy's view and the device apart, so it poisons the cache.
template <class F> void ExpertCache::guarded(F&& f) {
    check();
    try { f(); } catch (const std::exception& e) { poison(e.what()); throw; }
}
void ExpertCache::idle(const char* who) const {
    check();
    if (in_pass_) throw std::logic_error(std::string("expert cache: ") + who + " while a pass is in flight");
}

// ---- device work ---------------------------------------------------------------------------------------------------------------------------------------------

void ExpertCache::zero_dev(void* p, std::size_t n) {
    const unsigned grid = static_cast<unsigned>(std::min<std::size_t>(1024, (n + 4095) / 4096));
    ops_->launch("cache_zero", grid, 256, static_cast<hipStream_t>(stream_), p, static_cast<unsigned long long>(n / 16));
}
void ExpertCache::copy_dev(void* dst, const void* src, std::size_t n, int wgs) {
    ops_->launch("cache_copy", static_cast<unsigned>(wgs), 256, static_cast<hipStream_t>(stream_), dst, src, static_cast<unsigned long long>(n / 16));
}
// The ranges the table pointers of every layer must lie in: its store, the arena without the retired rows, and from the first of the other rows to the last
void ExpertCache::write_rng() {
    hipStream_t s = static_cast<hipStream_t>(stream_);
    MAAVO_HIP(hipStreamSynchronize(s));   // the staging memory is free
    const auto [lo, hi] = std::minmax_element(loose_.begin(), loose_.end());
    auto* r = reinterpret_cast<maavo_pk::PCacheRng*>(stage_);
    for (const ExpertCacheLayer& L : L_) {
        *r = {};
        r->host_lo = addr(L.host_dev);
        r->host_hi = r->host_lo + kE * L.geom.stride;
        r->arena_lo = addr(cfg_.arena);
        r->arena_hi = addr(row(active_slots()));
        if (!loose_.empty()) { r->loose_lo = addr(*lo); r->loose_hi = addr(*hi) + pitch(); }
        r->stride = L.geom.stride;
        for (int k = 0; k < 3; ++k) r->off[k] = static_cast<unsigned>(L.geom.off[k]);
        ops_->launch("cache_copy_words", 1, 256, s, L.rng_dev, r++, static_cast<unsigned long long>(sizeof *r / 8));
    }
    MAAVO_HIP(hipStreamSynchronize(s));
}

// ---- the policy's view and the device table ------------------------------------------------------------------------------------------------------------------

void ExpertCache::mark(int key) {
    if (std::exchange(is_dirty_[static_cast<std::size_t>(key)], char(1)) == 0) dirty_.push_back(key);
}
void ExpertCache::place(int key, int cell) {
    where_[static_cast<std::size_t>(key)] = cell;
    owner_[static_cast<std::size_t>(cell)] = key;
    mark(key);
}
void ExpertCache::evict(int key) {
    const int cell = std::exchange(where_[static_cast<std::size_t>(key)], -1);
    owner_[static_cast<std::size_t>(cell)] = kFree;
    pool_of(key / kE).fresh.push_back(cell);
    mark(key);
    ++st_.evictions;
}
// Turns the changes since the last call into a list of table writes, list_[cur_], for a kernel that runs before anything else reads the table. Returns their number.
int ExpertCache::collect_updates() {
    cur_ ^= 1;
    unsigned long long* w = list_[cur_];
    int n = 0;
    for (const int key : dirty_) {
        is_dirty_[static_cast<std::size_t>(key)] = 0;
        std::uint64_t& word = bits_[static_cast<std::size_t>(key >> 6)];
        const std::uint64_t bit = 1ull << (key & 63);
        const int cell = where_[static_cast<std::size_t>(key)];
        if (cell < 0 && !(word & bit)) continue;   // it came and left again
        word = cell >= 0 ? word | bit : word & ~bit;
        const ExpertCacheLayer& L = L_[static_cast<std::size_t>(key / kE)];
        const std::uint8_t* p = cell >= 0 ? cell_ptr(cell) : store_ptr(key);
        *w++ = addr(L.table + key % kE);
        for (const std::size_t off : L.geom.off) *w++ = addr(p + off);
        ++n;
    }
    dirty_.clear();
    for (Pool& P : pools_) {
        P.free.insert(P.free.end(), P.fresh.begin(), P.fresh.end());
        P.fresh.clear();
    }
    st_.table_writes += static_cast<std::uint64_t>(n);
    return n;
}
void ExpertCache::write_table(void* stream, int n) {
    if (n == 0) return;
    ops_->launch("cache_write_table", 1, 256, static_cast<hipStream_t>(stream), list_[cur_], n);
}
void ExpertCache::apply_updates() {
    write_table(stream_, collect_updates());
    MAAVO_HIP(hipStreamSynchronize(static_cast<hipStream_t>(stream_)));
}

// Copies the best experts of the pool that are away into its free cells, but for the spare ones. Returns their bytes. The table does not know them yet
std::uint64_t ExpertCache::fill(Pool& P) {
    std::uint64_t bytes = 0;
    std::vector<std::pair<double, int>> best;
    for (int key = P.first * kE; key < (P.first + P.n) * kE; ++key)
        if (where_[static_cast<std::size_t>(key)] < 0 && score_[static_cast<std::size_t>(key)] > 0) best.emplace_back(-score_[static_cast<std::size_t>(key)], key);
    std::sort(best.begin(), best.end());
    for (const auto& [s, key] : best) {
        if (P.n_free() <= P.spare) break;
        const int cell = P.free.back();
        P.free.pop_back();
        const std::size_t n = L_[static_cast<std::size_t>(key / kE)].geom.stride;
        copy_dev(cell_ptr(cell), store_ptr(key), n, 64);
        bytes += n;
        place(key, cell);
    }
    return bytes;
}

void ExpertCache::seed() {
    guarded([&] {
        const double t0 = now_ms();
        std::uint64_t bytes = 0;
        if (!cfg_.profile.empty()) {
            const std::vector<double> prob = load_profile(cfg_.profile);
            const double unit = cfg_.halflife / std::log(2.0);   // steady-state score of an expert that every token selects
            for (std::size_t i = 0; i < std::min(prob.size(), score_.size()); ++i) score_[i] = prob[i] * unit;
        }
        for (Pool& P : pools_) bytes += fill(P);
        for (int key = 0; key < layers() * kE; ++key) {   // the tables are empty: write every entry
            mark(key);
            bits_[static_cast<std::size_t>(key >> 6)] |= 1ull << (key & 63);
        }
        apply_updates();
        st_.seed_bytes = bytes;
        st_.seed_ms = now_ms() - t0;
    });
    if (cfg_.audit) audit();
    if (cfg_.verbose)
        std::fprintf(stderr, "expert cache: %d slots per layer x %d layers%s, seeded %.0f MiB in %.0f ms (%s), policy LFU with decay (half-life %.0f), %s, admission margin of refill copies %.2f\n", cfg_.slots + loose_rows(),
                     n_trunk_, cfg_.mtp_slots > 0 ? (" and " + std::to_string(cfg_.mtp_slots) + " for the MTP block").c_str() : "", static_cast<double>(st_.seed_bytes) / 1048576.0, st_.seed_ms, cfg_.profile.empty() ? "no profile: slots fill on demand" : cfg_.profile.c_str(), cfg_.halflife,
                     cfg_.land_cells > 0 ? ("window passes land missing experts in " + std::to_string(pools_[0].spare) + " free slots").c_str() : "no landing", cfg_.admit_margin);
}

// ---- passes --------------------------------------------------------------------------------------------------------------------------------------------------

void ExpertCache::begin(void* stream, Updates* changes, maavo_pk::PSched* sched) {
    if (in_pass_) throw std::logic_error("expert cache: a pass starts while another one is in flight");
    guarded([&] {
        if (stream || changes) {
            digest_ended();
            refill(pools_[0], sched ? pools_[0].spare : 0);   // frees the cells that this pass lands experts in; the MTP block's experts can wait for poll()
            const int n = collect_updates();
            if (changes) *changes = {list_[cur_], n};
            else write_table(stream, n);
        }
        landing_ = -1;
        if (sched) {
            Pool& P = pools_[0];
            landing_ = cfg_.land_cells > 0 ? std::min(static_cast<int>(P.free.size()), maavo_pk::kLandMax) : 0;
            land_.assign(P.free.end() - landing_, P.free.end());
            P.free.resize(P.free.size() - land_.size());
            std::copy(bits_.begin(), bits_.end(), &sched->res[0][0]);
            const std::uint8_t* const from = lowest();
            sched->cells = addr(from);
            sched->nland = landing_;
            for (std::size_t i = 0; i < land_.size(); ++i) sched->land[i] = static_cast<unsigned>((cell_ptr(land_[i]) - from) / 256);
        }
        in_pass_ = true;
    });
}

void ExpertCache::end(const Routes& r) {
    guarded([&] {
        in_pass_ = false;
        if (r.ntok > 0 && (r.nlayer < 1 || r.layer0 < 0 || r.layer0 + r.nlayer > layers() || L_[static_cast<std::size_t>(r.layer0)].pool != L_[static_cast<std::size_t>(r.layer0 + r.nlayer - 1)].pool))
            throw std::runtime_error("expert cache: routing records outside the cache");
        if (n_todo_ == todo_.size()) todo_.emplace_back();
        Pass& p = todo_[n_todo_++];
        p.ntok = r.ntok;
        p.layer0 = r.layer0;
        p.nlayer = r.nlayer;
        p.landing = landing_;
        p.missed = r.missed;
        p.refill = r.refill;
        p.ids.resize(static_cast<std::size_t>(r.ntok) * static_cast<std::size_t>(r.nlayer) * 8);
        for (int t = 0; t < r.ntok; ++t)
            std::copy_n(r.ids + static_cast<std::ptrdiff_t>(t) * r.stride * 8, r.nlayer * 8, p.ids.data() + static_cast<std::ptrdiff_t>(t) * r.nlayer * 8);
        for (const int x : p.ids)
            if (x < 0 || x >= kE) throw std::runtime_error("expert cache: routing record with expert id " + std::to_string(x));
        ++st_.passes;
    });
}

void ExpertCache::poll() {
    guarded([&] {
        finish_copies(false);
        digest_ended();
        for (Pool& P : pools_) refill(P, P.spare);
    });
}

void ExpertCache::digest_ended() {
    for (std::size_t i = 0; i < n_todo_; ++i) digest(todo_[i]);
    n_todo_ = 0;
}

// Counts the selections of a pass, raises the scores and takes over the experts it landed
void ExpertCache::digest(const Pass& p) {
    Pool& P = pool_of(p.layer0);
    const double grow = std::exp2(1.0 / cfg_.halflife);
    int m = 0;   // missing experts so far, numbered as the lanes number them: by layer, then by first route (token, rank)
    double w = P.w;
    for (int l = 0; l < p.nlayer; ++l) {
        const std::size_t il = static_cast<std::size_t>(p.layer0 + l);
        std::uint64_t seen[4] = {}, hits = 0, uhits = 0, umiss = 0;
        w = P.w;
        for (int t = 0; t < p.ntok; ++t, w *= grow) {
            const int* id = p.ids.data() + (static_cast<std::ptrdiff_t>(t) * p.nlayer + l) * 8;
            for (int k = 0; k < 8; ++k) {
                const std::size_t key = il * kE + static_cast<std::size_t>(id[k]);
                const std::uint64_t bit = 1ull << (key & 63);
                const bool hit = bits_[key >> 6] & bit;
                score_[key] += w;
                hits += hit;
                std::uint64_t& s = seen[(key >> 6) & 3];
                if (s & bit) continue;
                s |= bit;
                if (hit) { ++uhits; continue; }
                ++umiss;
                if (p.landing < 0) {
                    if (p.refill) P.missed.emplace_back(0.0, static_cast<int>(key));
                    continue;
                }
                if (m < p.landing) {
                    const int cell = land_[static_cast<std::size_t>(m)];
                    if (where_[key] < 0) { place(static_cast<int>(key), cell); ++st_.landed; }
                    else P.free.push_back(cell);   // a refill copy of the expert ended during the pass
                }
                ++m;
            }
        }
        const std::uint64_t sel = static_cast<std::uint64_t>(p.ntok) * 8;
        st_.records += static_cast<std::uint64_t>(p.ntok);
        st_.selections += sel; st_.hits += hits; st_.misses += sel - hits;
        st_.layer_sel[il] += sel; st_.layer_miss[il] += sel - hits;
        if (L_[il].pool == 0) { st_.trunk_records += static_cast<std::uint64_t>(p.ntok); st_.trunk_selections += sel; st_.trunk_hits += hits; st_.trunk_misses += sel - hits; }
        st_.union_hits += uhits; st_.union_misses += umiss;
        st_.vram_expert_bytes += uhits * L_[il].geom.used(); st_.zero_copy_bytes += umiss * L_[il].geom.used();
    }
    if (p.landing >= 0) {
        if (p.missed >= 0 && p.missed != m) throw std::runtime_error("expert cache: a pass took " + std::to_string(p.missed) + " experts for missing, its routing record names " + std::to_string(m));
        for (std::size_t i = static_cast<std::size_t>(m); i < land_.size(); ++i) pools_[0].free.push_back(land_[i]);
        land_.clear();
    }
    if (p.ntok == 0) return;
    P.w = w;
    if (P.w > 1e30) {
        for (int key = P.first * kE; key < (P.first + P.n) * kE; ++key) score_[static_cast<std::size_t>(key)] *= 1e-30;
        P.w *= 1e-30;
    }
}

// Starts refill copies for the experts in Pool::missed, best score first, and evicts the weakest experts until `spare` cells of the pool are free again
void ExpertCache::refill(Pool& P, int spare) {
    for (auto& [s, key] : P.missed) s = -score_[static_cast<std::size_t>(key)];
    std::sort(P.missed.begin(), P.missed.end());
    const int away = &P == &pools_[0] ? static_cast<int>(land_.size()) : 0;   // free cells that the running pass has
    int need = spare - P.n_free() - away;   // experts that must leave; below 0: free cells to spare
    weakest(P, std::max(need, 0) + std::min(static_cast<int>(P.missed.size()), kMaxCopies));
    for (std::size_t i = 0; i < P.missed.size(); ++i) {
        const auto [s, key] = P.missed[i];
        if (where_[static_cast<std::size_t>(key)] >= 0 || std::any_of(copies_.begin(), copies_.end(), [k = key](const Copy& c) { return c.key == k; })) continue;
        if (P.free.empty() || static_cast<int>(copies_.size()) >= kMaxCopies) { st_.dropped += P.missed.size() - i; break; }
        if (need >= 0 && (need >= static_cast<int>(weak_.size()) || !(-s > weak_[static_cast<std::size_t>(need)].first + cfg_.admit_margin * P.w))) { st_.rejected += P.missed.size() - i; break; }
        ++need;
        const int cell = P.free.back();
        P.free.pop_back();
        owner_[static_cast<std::size_t>(cell)] = key;
        const std::size_t n = L_[static_cast<std::size_t>(key / kE)].geom.stride;
        copy_dev(cell_ptr(cell), store_ptr(key), n, kCopyWgs);
        if (events_.empty()) {
            hipEvent_t e = nullptr;
            MAAVO_HIP(hipEventCreateWithFlags(&e, hipEventDisableTiming));
            events_.push_back(e);
        }
        copies_.push_back({key, cell, events_.back()});
        events_.pop_back();
        MAAVO_HIP(hipEventRecord(static_cast<hipEvent_t>(copies_.back().ev), static_cast<hipStream_t>(stream_)));
        ++st_.refills;
        st_.refill_bytes += n;
    }
    for (int v = 0; v < need && v < static_cast<int>(weak_.size()); ++v) evict(weak_[static_cast<std::size_t>(v)].second);
    P.missed.clear();
}

// weak_: the n experts of the pool with the lowest scores, weakest first
void ExpertCache::weakest(const Pool& P, int n) {
    weak_.clear();
    if (n <= 0) return;
    for (int key = P.first * kE; key < (P.first + P.n) * kE; ++key)
        if (where_[static_cast<std::size_t>(key)] >= 0) weak_.emplace_back(score_[static_cast<std::size_t>(key)], key);
    const std::size_t k = std::min(static_cast<std::size_t>(n), weak_.size());
    std::partial_sort(weak_.begin(), weak_.begin() + static_cast<std::ptrdiff_t>(k), weak_.end());
    weak_.resize(k);
}

int ExpertCache::away(int il, std::uint8_t* out) const {
    const double* const score = score_.data() + static_cast<std::size_t>(il) * kE;
    int n = 0;
    for (int e = 0; e < kE; ++e)
        if (!resident(il, e)) out[n++] = static_cast<std::uint8_t>(e);
    std::sort(out, out + n, [&](int a, int b) { return score[a] != score[b] ? score[a] > score[b] : a < b; });
    return n;
}

void ExpertCache::finish_copies(bool wait) {
    if (copies_.empty()) return;
    if (wait) MAAVO_HIP(hipStreamSynchronize(static_cast<hipStream_t>(stream_)));
    std::size_t n = 0;
    for (; n < copies_.size(); ++n) {   // they end in the order they were started
        const Copy& c = copies_[n];
        if (!wait) {
            const hipError_t q = hipEventQuery(static_cast<hipEvent_t>(c.ev));
            if (q == hipErrorNotReady) break;
            MAAVO_HIP(q);
        }
        events_.push_back(c.ev);
        if (where_[static_cast<std::size_t>(c.key)] < 0) { place(c.key, c.cell); continue; }
        owner_[static_cast<std::size_t>(c.cell)] = kFree;   // a window pass landed the expert meanwhile
        pool_of(c.key / kE).free.push_back(c.cell);
    }
    copies_.erase(copies_.begin(), copies_.begin() + static_cast<std::ptrdiff_t>(n));
}

void ExpertCache::sync() {
    idle("sync()");
    poll();
    guarded([&] {
        finish_copies(true);
        apply_updates();
    });
}

// ---- rows for other uses -------------------------------------------------------------------------------------------------------------------------------------

// Empties the cells [first, last) of the trunk. Fewer cells hold fewer experts: the weakest of all leave the cache, and what is worth more and lies in there moves into the cells they leave
void ExpertCache::take_cells(int first, int last) {
    poll();
    guarded([&] {
        finish_copies(true);
        Pool& P = pools_[0];
        const auto taken = [&](int c) { return c >= first && c < last; };
        int moving = 0;
        for (int c = first; c < last; ++c) moving += owner_[static_cast<std::size_t>(c)] >= 0;
        P.free.insert(P.free.end(), P.fresh.begin(), P.fresh.end());   // no pass is in flight, and none starts before the table is written
        P.fresh.clear();
        std::erase_if(P.free, taken);
        weakest(P, moving - P.n_free());   // refill() sees to the spare ones
        for (const auto& [s, key] : weak_) evict(key);
        std::erase_if(P.fresh, taken);
        P.free.insert(P.free.end(), P.fresh.begin(), P.fresh.end());
        P.fresh.clear();
        auto* const list = reinterpret_cast<unsigned long long*>(stage_);
        int n = 0;
        for (int c = first; c < last; ++c) {
            const int key = std::exchange(owner_[static_cast<std::size_t>(c)], kOff);
            if (key < 0) continue;
            const int to = P.free.back();
            P.free.pop_back();
            list[2 * n] = addr(cell_ptr(to));
            list[2 * n++ + 1] = addr(cell_ptr(c));
            place(key, to);
        }
        constexpr std::size_t kPiece = std::size_t(64) << 10;   // of a cell, for one workgroup
        const auto pieces = static_cast<unsigned>((cell_bytes() + kPiece - 1) / kPiece);
        if (n > 0) ops_->launch("cache_move", static_cast<unsigned>(n) * pieces, 256, static_cast<hipStream_t>(stream_), list, static_cast<unsigned long long>(cell_bytes() / 16), static_cast<unsigned>(kPiece / 16));
        st_.moved += static_cast<std::uint64_t>(n);
        apply_updates();
    });
}
void ExpertCache::return_rows(int first, int last) {
    std::vector<int> cells;
    for (int c = last * n_trunk_ - 1; c >= first * n_trunk_; --c) {
        cells.push_back(c);
        owner_[static_cast<std::size_t>(c)] = kFree;
    }
    pools_[0].free.insert(pools_[0].free.begin(), cells.begin(), cells.end());   // used last: the next loan empties them again
}

void ExpertCache::lend(int rows) {
    idle("lend()");
    if (rows == 0) rows = cfg_.lend_slots;
    if (rows < 1 || rows > cfg_.lend_slots) throw std::logic_error("expert cache: lend(" + std::to_string(rows) + ") outside the lendable block of " + std::to_string(cfg_.lend_slots) + " rows");
    if (lent_) throw std::logic_error("expert cache: lend() while slots are already lent");
    take_rows(active_slots() - rows, active_slots());
    lent_ = rows;
}
void ExpertCache::unlend() {
    idle("unlend()");
    if (!lent_) throw std::logic_error("expert cache: unlend() without lend()");
    return_rows(active_slots() - lent_, active_slots());
    lent_ = 0;
    poll();   // learns from the prompt
}
const std::uint8_t* ExpertCache::lend_copy(const void* from, std::size_t bytes) {
    const int rows = static_cast<int>((bytes + pitch() - 1) / pitch());
    lend(rows);
    std::uint8_t* const to = row(active_slots() - rows);
    guarded([&] {
        copy_dev(to, from, (bytes + 15) / 16 * 16, 64);
        MAAVO_HIP(hipStreamSynchronize(static_cast<hipStream_t>(stream_)));
    });
    return to;
}
int ExpertCache::retire(int n) {
    idle("retire()");
    if (n <= 0) return active_slots();
    if (lent_) throw std::logic_error("expert cache: retire() while slots are lent");
    if (active_slots() - n < cfg_.lend_slots + 4)
        throw std::runtime_error("unavailable: retiring " + std::to_string(n) + " of " + std::to_string(active_slots()) + " cache slots would leave fewer than " + std::to_string(cfg_.lend_slots + 4) +
                                 " (the lendable prefill block plus 4)");
    take_rows(active_slots() - n, active_slots());
    retired_ += n;
    guarded([&] { write_rng(); });
    return active_slots();
}
int ExpertCache::unretire(int n) {
    idle("unretire()");
    if (n <= 0) return active_slots();
    if (n > retired_) throw std::logic_error("expert cache: unretire(" + std::to_string(n) + ") with " + std::to_string(retired_) + " retired rows");
    if (lent_) throw std::logic_error("expert cache: unretire() while slots are lent");
    return_rows(active_slots(), active_slots() + n);
    retired_ -= n;
    guarded([&] { write_rng(); });
    return active_slots();
}

bool ExpertCache::add_rows(const std::vector<std::uint8_t*>& at) {
    idle("add_rows()");
    if (at.empty()) return true;
    // A window kernel gets the address of a free cell in 32 bits, in units of 256 bytes from the lowest row on
    const auto [lo, hi] = std::minmax_element(at.begin(), at.end());
    const std::uint8_t* high = std::max<const std::uint8_t*>(row(cfg_.slots), *hi + pitch());
    for (const std::uint8_t* p : loose_) high = std::max(high, p + pitch());
    if (static_cast<std::size_t>(high - std::min<const std::uint8_t*>(lowest(), *lo)) / 256 > 0xffffffffu) return false;
    poll();
    guarded([&] {
        finish_copies(true);   // an expert on its way is not away
        loose_.insert(loose_.end(), at.begin(), at.end());
        for (std::uint8_t* p : at) zero_dev(p, pitch());
        write_rng();
        Pool& P = pools_[0];
        for (std::size_t c = 0; c < at.size() * static_cast<std::size_t>(n_trunk_); ++c) {
            P.free.push_back(static_cast<int>(owner_.size()));
            owner_.push_back(kFree);
        }
        (void)fill(P);
        apply_updates();
    });
    return true;
}
void ExpertCache::drop_rows(int n) {
    idle("drop_rows()");
    if (n < 0 || n > loose_rows()) throw std::logic_error("expert cache: drop_rows(" + std::to_string(n) + ") with " + std::to_string(loose_rows()) + " rows outside of the arena");
    const int end = static_cast<int>(owner_.size()), first = end - n * n_trunk_;
    take_cells(first, end);
    guarded([&] {
        owner_.resize(static_cast<std::size_t>(first));
        loose_.resize(loose_.size() - static_cast<std::size_t>(n));
        write_rng();
    });
}

// ---- debugging and counters ----------------------------------------------------------------------------------------------------------------------------------

void ExpertCache::audit() {
    sync();
    std::uint64_t bad = 0;
    char first[160] = "";
    guarded([&] {
        for (std::size_t il = 0; il < L_.size(); ++il) copy_dev(stage_ + il * kTableBytes, L_[il].table, kTableBytes, 1);
        MAAVO_HIP(hipStreamSynchronize(static_cast<hipStream_t>(stream_)));
        const auto* got = reinterpret_cast<const unsigned long long*>(stage_);
        for (int key = 0; key < layers() * kE; ++key) {
            const int cell = where_[static_cast<std::size_t>(key)];
            const std::uint8_t* p = cell >= 0 ? cell_ptr(cell) : store_ptr(key);
            for (int k = 0; k < 3; ++k) {
                const unsigned long long have = got[3 * key + k], want = addr(p + L_[static_cast<std::size_t>(key / kE)].geom.off[k]);
                if (have == want) continue;
                if (!bad++) std::snprintf(first, sizeof first, "layer %d expert %d pointer %d is 0x%llx, the policy expects 0x%llx", key / kE, key % kE, k, have, want);
            }
        }
        ++st_.audit_runs;
        st_.audit_bad += bad;
        if (bad) throw std::runtime_error("expert cache: table audit: " + std::to_string(bad) + " table pointer(s) differ from the policy's view (first: " + first + ")");
    });
}

int ExpertCache::verify() {
    sync();
    int bad = 0;
    std::vector<std::uint8_t> have, want;
    for (int key = 0; key < layers() * kE; ++key) {
        const int cell = where_[static_cast<std::size_t>(key)];
        if (cell < 0) continue;
        const ExpertGeom& g = L_[static_cast<std::size_t>(key / kE)].geom;
        have.resize(g.stride);
        want.resize(g.stride);
        MAAVO_HIP(hipMemcpy(have.data(), cell_ptr(cell), g.stride, hipMemcpyDefault));
        MAAVO_HIP(hipMemcpy(want.data(), store_ptr(key), g.stride, hipMemcpyDefault));
        std::size_t n = 0;
        for (int k = 0; k < 3; ++k)
            for (std::size_t i = g.off[k]; i < g.off[k] + g.len[k]; ++i) n += have[i] != want[i];
        if (n && bad++ < 8) std::fprintf(stderr, "expert cache: layer %d expert %d in cell %d: %zu of %zu bytes are wrong\n", key / kE, key % kE, cell, n, g.used());
    }
    return bad;
}

void ExpertCache::reset_stats() {
    ExpertCacheStats s;
    s.layer_sel.assign(L_.size(), 0);
    s.layer_miss.assign(L_.size(), 0);
    s.seed_bytes = st_.seed_bytes;
    s.seed_ms = st_.seed_ms;
    st_ = std::move(s);
}

} // namespace maavo::engine
