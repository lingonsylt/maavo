#include "models/qwen4/engine/expert_cache.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <thread>

#include "gpu/hip_check.h"
#include "gpu/module.h"
#include "models/qwen4/engine/moe.h"   // ExpertPtrsHost

namespace maavo::engine {

namespace {
// device record of the table pointer ranges, == maavo_pk::PCacheRng (persistent_params.h)
struct RngRec {
    std::uint64_t host_lo, host_hi, arena_lo, arena_hi, stride;
    std::uint32_t off[3];
    std::uint32_t pad[3];
};
static_assert(sizeof(RngRec) == 64, "RngRec must match PCacheRng");
constexpr std::size_t kTableBytes = 256 * sizeof(gpu::ExpertPtrsHost);
double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
}

struct ExpertCache::LayerState {
    std::vector<double> score;
    std::vector<int> slot_of, expert_of;     // expert -> slot or -1; slot -> expert or -1
    std::vector<char> slot_busy, pending;    // slot in an operation; expert has an operation
    std::uint64_t clock = 0;
    double w = 1.0;                          // weight of the next selection: 2^(clock / half-life), renormalised
    int resident = 0;
};

struct ExpertCache::Op {
    enum Stage { DemoteWait, EpochWait, FillWait, PromoteWait } stage = DemoteWait;
    int layer = 0, expert = 0, slot = 0, victim = -1;
    int stage_a = -1, stage_b = -1;          // staging records of the demote and promote table writes
    hipEvent_t ev = nullptr;
    std::uint64_t retire = 0;
    double t0 = 0, t_epoch = 0;
    ~Op() { if (ev) (void)hipEventDestroy(ev); }
};

ExpertCache::ExpertCache(const ExpertCacheCfg& cfg, std::vector<ExpertCacheLayer> layers, int device)
    : cfg_(cfg), L_(std::move(layers)), device_(device), resident_bits_(L_.size() * 4) {
    if (cfg_.slots < 1 || cfg_.slots > cfg_.n_experts) throw std::runtime_error("expert cache: slot count " + std::to_string(cfg_.slots) + " out of range");
    if (cfg_.lend_slots < 0 || cfg_.lend_slots >= cfg_.slots) throw std::runtime_error("expert cache: lend_slots " + std::to_string(cfg_.lend_slots) + " out of range");
    if (cfg_.lend_slots > 0 && cfg_.dma) throw std::runtime_error("expert cache: slot lending needs shader table writes (not --cache-dma)");
    if (cfg_.refill_wgs < 0 || cfg_.refill_wgs > 64 || !(cfg_.admit_margin >= 0) || !std::isfinite(cfg_.admit_margin))
        throw std::runtime_error("expert cache: refill settings out of range (workgroups 0 to 64, admission margin at least 0)");
    if (cfg_.dma && cfg_.refill_wgs > 0) throw std::runtime_error("expert cache: a refill width needs shader refills (not --cache-dma)");
    for (auto& b : resident_bits_) b.store(0);
    snap_.assign(L_.size() * 4, 0);
    for (std::size_t i = 0; i < L_.size(); ++i) {
        auto s = std::make_unique<LayerState>();
        s->score.assign(cfg_.n_experts, 0.0);
        s->slot_of.assign(cfg_.n_experts, -1);
        s->expert_of.assign(cfg_.slots, -1);
        s->slot_busy.assign(cfg_.slots, 0);
        s->pending.assign(cfg_.n_experts, 0);
        S_.push_back(std::move(s));
    }
    st_.layer_sel.assign(L_.size(), 0);
    st_.layer_miss.assign(L_.size(), 0);
    { hipStream_t hs = nullptr; MAAVO_HIP(hipStreamCreateWithFlags(&hs, hipStreamNonBlocking)); copy_stream_ = hs; }
    MAAVO_HIP(hipHostMalloc(reinterpret_cast<void**>(&stage_), sizeof(gpu::ExpertPtrsHost) * 2 * cfg_.max_inflight, hipHostMallocDefault));
    for (int i = 0; i < 2 * cfg_.max_inflight; ++i) free_stage_.push_back(i);
    ops_mod_ = std::make_unique<gpu::Module>("cache_ops");
    fn_copy_ = ops_mod_->function("cache_copy");
    fn_set_ = ops_mod_->function("cache_set_entry");
    fn_set_many_ = ops_mod_->function("cache_set_entries");
    fn_zero_ = ops_mod_->function("cache_zero");
    fn_words_ = ops_mod_->function("cache_copy_words");
    // pinned staging of the shader uploads (host stores, the kernel reads them over PCIe) and of the audit copies (the kernel writes them)
    seed_stage_bytes_ = std::max<std::size_t>(L_.size() * kTableBytes, 65536);
    MAAVO_HIP(hipHostMalloc(reinterpret_cast<void**>(&seed_stage_), seed_stage_bytes_, hipHostMallocDefault));
    MAAVO_HIP(hipHostGetDevicePointer(&seed_stage_dev_, seed_stage_, 0));
    if (cfg_.lend_slots > 0 && !cfg_.dma) {
        lend_list_n_ = L_.size() * static_cast<std::size_t>(cfg_.lend_slots);
        MAAVO_HIP(hipHostMalloc(reinterpret_cast<void**>(&lend_list_), lend_list_n_ * 32, hipHostMallocDefault));
        MAAVO_HIP(hipHostGetDevicePointer(&lend_list_dev_, lend_list_, 0));
    }
    // every table and slot starts as a shader-written zero: no DMA write is ever the first writer of memory a kernel reads, and no line of an earlier
    // allocation at the same address can survive in a cache
    if (!cfg_.arena_base || L_.empty() || L_[0].pitch == 0) throw std::runtime_error("expert cache: no slot-major arena (arena_base / pitch)");
    zero_dev(cfg_.arena_base, static_cast<std::size_t>(cfg_.slots) * L_[0].pitch);
    for (auto& L : L_) zero_dev(L.table, kTableBytes);
    write_rng();
    MAAVO_HIP(hipStreamSynchronize(static_cast<hipStream_t>(copy_stream_)));
}

// (Re)writes the range-check records. The slot pointers of layer il must lie in [its slot 0, end of the active slot rows); retired rows are outside (M7.2).
void ExpertCache::write_rng() {
    for (auto& L : L_) {
        if (!L.rng_dev) continue;
        RngRec r{};
        r.host_lo = reinterpret_cast<std::uint64_t>(L.host_dev);
        r.host_hi = r.host_lo + static_cast<std::uint64_t>(cfg_.n_experts) * L.geom.stride;
        r.arena_lo = reinterpret_cast<std::uint64_t>(L.arena);
        r.arena_hi = reinterpret_cast<std::uint64_t>(cfg_.arena_base) + static_cast<std::uint64_t>(cfg_.slots - retired_) * L.pitch;   // up to the end of the active rows (covers the interleaved other layers' slots)
        r.stride = L.geom.stride;
        for (int k = 0; k < 3; ++k) r.off[k] = static_cast<std::uint32_t>(L.geom.off[k]);
        zero_dev(L.rng_dev, sizeof r);
        upload_words(L.rng_dev, &r, sizeof r);
    }
}

void ExpertCache::zero_dev(void* p, std::size_t n) {
    unsigned long long n16 = n / 16;
    void* args[2] = {&p, &n16};
    const unsigned grid = static_cast<unsigned>(std::min<std::size_t>(1024, (n + 4095) / 4096));
    MAAVO_HIP(hipModuleLaunchKernel(static_cast<hipFunction_t>(fn_zero_), grid, 1, 1, 256, 1, 1, 0, static_cast<hipStream_t>(copy_stream_), args, nullptr));
}

void ExpertCache::upload_words(void* dst, const void* src, std::size_t n) {
    if (n > seed_stage_bytes_ || n % 8 != 0) throw std::runtime_error("expert cache: shader upload of " + std::to_string(n) + " bytes");
    hipStream_t s = static_cast<hipStream_t>(copy_stream_);
    MAAVO_HIP(hipStreamSynchronize(s));   // the staging memory is free
    std::memcpy(seed_stage_, src, n);
    unsigned long long n8 = n / 8;
    const void* sdev = seed_stage_dev_;
    void* args[3] = {&dst, &sdev, &n8};
    MAAVO_HIP(hipModuleLaunchKernel(static_cast<hipFunction_t>(fn_words_), 1, 1, 1, 256, 1, 1, 0, s, args, nullptr));
    MAAVO_HIP(hipStreamSynchronize(s));
}

// Slot fill. Shader copy by default (through L2); dma: the DMA engine (runtime refills only; seed() always uses the shader).
void ExpertCache::copy_bytes(void* dst, const void* src, std::size_t n, bool restore) {
    ensure_ok();
    if (cfg_.dma) {
        MAAVO_HIP(hipMemcpyAsync(dst, src, n, hipMemcpyHostToDevice, static_cast<hipStream_t>(copy_stream_)));
        return;
    }
    if (cfg_.refill_wgs > 0 && !restore) copy_shader(dst, src, n, cfg_.refill_wgs);
    else copy_shader(dst, src, n);
}

void ExpertCache::copy_shader(void* dst, const void* src, std::size_t n, int wgs) {
    hipStream_t s = static_cast<hipStream_t>(copy_stream_);
    unsigned long long n16 = n / 16;
    void* args[3] = {&dst, &src, &n16};
    const unsigned grid = static_cast<unsigned>(std::min<std::size_t>(static_cast<std::size_t>(wgs), (n + 4095) / 4096));
    MAAVO_HIP(hipModuleLaunchKernel(static_cast<hipFunction_t>(fn_copy_), grid, 1, 1, 256, 1, 1, 0, s, args, nullptr));
}

// Table entry write; stage: staging record (dma mode only).
void ExpertCache::set_entry(gpu::ExpertPtrsHost* e, const void* g, const void* u, const void* d, int stage) {
    ensure_ok();
    hipStream_t s = static_cast<hipStream_t>(copy_stream_);
    if (cfg_.dma) {
        if (cfg_.dma_quiesce) { table_write_dma(e, g, u, d, stage); return; }
        stage_[stage] = {g, u, d};
        MAAVO_HIP(hipMemcpyAsync(e, stage_ + stage, sizeof(gpu::ExpertPtrsHost), hipMemcpyHostToDevice, s));
        return;
    }
    unsigned long long a[4] = {reinterpret_cast<unsigned long long>(e), reinterpret_cast<unsigned long long>(g), reinterpret_cast<unsigned long long>(u), reinterpret_cast<unsigned long long>(d)};
    void* args[4] = {&a[0], &a[1], &a[2], &a[3]};
    MAAVO_HIP(hipModuleLaunchKernel(static_cast<hipFunction_t>(fn_set_), 1, 1, 1, 32, 1, 1, 0, s, args, nullptr));
}

// DMA table write for the torn-pointer A/B: issued only while no pass is in flight, and completed (stream synchronised) before pass_begin can return, so no
// kernel can ever run while the DMA engine writes a table entry. The policy thread waits for the gap between two passes.
void ExpertCache::table_write_dma(gpu::ExpertPtrsHost* e, const void* g, const void* u, const void* d, int stage) {
    hipStream_t s = static_cast<hipStream_t>(copy_stream_);
    const double t0 = now_ms();
    for (;;) {
        {
            std::lock_guard<std::mutex> lk(tw_mu_);
            if (!in_pass_.load()) {
                stage_[stage] = {g, u, d};
                MAAVO_HIP(hipMemcpyAsync(e, stage_ + stage, sizeof(gpu::ExpertPtrsHost), hipMemcpyHostToDevice, s));
                MAAVO_HIP(hipStreamSynchronize(s));
                return;
            }
        }
        if (now_ms() - t0 > 10000) throw std::runtime_error("expert cache: no gap between two passes for a quiesced table write (10 s)");
        std::this_thread::sleep_for(std::chrono::microseconds(20));
    }
}

ExpertCache::~ExpertCache() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    cv_.notify_all();
    if (th_.joinable()) th_.join();
    if (static_cast<hipStream_t>(copy_stream_)) (void)hipStreamSynchronize(static_cast<hipStream_t>(copy_stream_));
    ops_.clear();
    if (stage_) (void)hipHostFree(stage_);
    if (seed_stage_) (void)hipHostFree(seed_stage_);
    if (lend_list_) (void)hipHostFree(lend_list_);
    if (static_cast<hipStream_t>(copy_stream_)) (void)hipStreamDestroy(static_cast<hipStream_t>(copy_stream_));
}

void ExpertCache::fail(const std::string& what) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (error_.empty()) error_ = what;
        stop_ = true;
    }
    poisoned_.store(true);
    cv_.notify_all();
    idle_cv_.notify_all();
    std::fprintf(stderr, "expert cache: FAILED: %s\n", what.c_str());
}

void ExpertCache::poison(const std::string& why) { fail(why); }

void ExpertCache::ensure_ok() {
    if (!poisoned_.load()) return;
    std::lock_guard<std::mutex> lk(mu_);
    throw std::runtime_error("expert cache poisoned: " + error_);
}

void ExpertCache::pass_abort() {
    // a pass was left by an exception: whether the kernel still runs is unknown, so pass_done is not advanced and no slot is ever reused
    fail("a pass was left by an exception before it finished (the stream state is unknown)");
}

void ExpertCache::device_errors(std::uint64_t n, const std::string& what) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        st_.device_bad_ptr = n;
    }
    const std::string msg = std::to_string(n) + " expert table pointer(s) outside the allowed ranges, read by a kernel (not dereferenced; the host copy was read instead): " + what;
    fail(msg);
    throw std::runtime_error("expert cache: " + msg);
}

void ExpertCache::check() const {
    std::lock_guard<std::mutex> lk(mu_);
    if (!error_.empty()) throw std::runtime_error("expert cache failed: " + error_);
}

static std::vector<int> load_profile_ranks(const std::string& path, int n_expert, std::vector<std::vector<int>>& rank, std::vector<std::vector<double>>& prob) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("expert cache: cannot open the usage profile " + path);
    char magic[8];
    std::uint32_t hdr[4];
    std::uint64_t ntok = 0;
    f.read(magic, 8);
    f.read(reinterpret_cast<char*>(hdr), 16);
    f.read(reinterpret_cast<char*>(&ntok), 8);
    if (!f || std::memcmp(magic, "MAVOEPRF", 8) != 0 || hdr[0] != 1 || static_cast<int>(hdr[2]) != n_expert || ntok == 0)
        throw std::runtime_error("expert cache: " + path + " is not a version 1 usage profile for " + std::to_string(n_expert) + " experts");
    const int nl = static_cast<int>(hdr[1]);
    std::vector<std::uint32_t> counts(static_cast<std::size_t>(nl) * n_expert);
    std::vector<std::uint16_t> rk(static_cast<std::size_t>(nl) * n_expert);
    f.read(reinterpret_cast<char*>(counts.data()), counts.size() * 4);
    f.read(reinterpret_cast<char*>(rk.data()), rk.size() * 2);
    if (!f) throw std::runtime_error("expert cache: short usage profile " + path);
    rank.assign(nl, {});
    prob.assign(nl, {});
    for (int l = 0; l < nl; ++l) {
        for (int i = 0; i < n_expert; ++i) {
            rank[l].push_back(rk[static_cast<std::size_t>(l) * n_expert + i]);
            prob[l].push_back(static_cast<double>(counts[static_cast<std::size_t>(l) * n_expert + i]) / static_cast<double>(ntok));
        }
    }
    return {nl};
}

void ExpertCache::seed() {
    const double t0 = now_ms();
    std::vector<std::vector<int>> rank;
    std::vector<std::vector<double>> prob;
    int nprof = 0;
    if (!cfg_.profile.empty()) nprof = load_profile_ranks(cfg_.profile, cfg_.n_experts, rank, prob)[0];
    std::uint64_t bytes = 0;
    const double unit = cfg_.halflife / std::log(2.0);   // steady-state score of an expert selected with probability p per token, in units of the current weight
    for (std::size_t il = 0; il < L_.size(); ++il) {
        ExpertCacheLayer& L = L_[il];
        LayerState& S = *S_[il];
        std::vector<gpu::ExpertPtrsHost> tab(cfg_.n_experts);
        for (int x = 0; x < cfg_.n_experts; ++x) {
            const std::uint8_t* h = L.host_dev + static_cast<std::size_t>(x) * L.geom.stride;
            tab[x] = {h + L.geom.off[0], h + L.geom.off[1], h + L.geom.off[2]};
        }
        const bool prof = L.has_profile && static_cast<int>(il) < nprof;
        if (prof) {
            for (int x = 0; x < cfg_.n_experts; ++x) S.score[x] = prob[il][x] * unit;
            for (int s = 0; s < cfg_.slots; ++s) {
                const int x = rank[il][s];
                std::uint8_t* b = slot_ptr(L, s);
                copy_shader(b, L.host_dev + static_cast<std::size_t>(x) * L.geom.stride, L.geom.stride);
                bytes += L.geom.stride;
                tab[x] = {b + L.geom.off[0], b + L.geom.off[1], b + L.geom.off[2]};
                S.slot_of[x] = s;
                S.expert_of[s] = x;
                ++S.resident;
                resident_bits_[il * 4 + (x >> 6)].fetch_or(1ull << (x & 63));
            }
        }
        MAAVO_HIP(hipStreamSynchronize(static_cast<hipStream_t>(copy_stream_)));
        upload_words(L.table, tab.data(), tab.size() * sizeof(gpu::ExpertPtrsHost));   // shader stores, no DMA
    }
    MAAVO_HIP(hipDeviceSynchronize());
    if (cfg_.audit) audit();
    {
        std::lock_guard<std::mutex> lk(mu_);
        st_.seed_bytes = bytes;
        st_.seed_ms = now_ms() - t0;
    }
    if (cfg_.verbose)
        std::fprintf(stderr, "expert cache: %d slots per layer x %zu layers, seeded %.0f MiB in %.0f ms (%s), policy LFU with decay (half-life %.0f), %s\n", cfg_.slots, L_.size(),
                     bytes / 1048576.0, now_ms() - t0, cfg_.profile.empty() ? "no profile: slots fill on demand" : cfg_.profile.c_str(), cfg_.halflife,
                     cfg_.thread ? "policy thread" : "manual policy (sync)");
    if (cfg_.verbose && (cfg_.refill_wgs > 0 || cfg_.admit_margin > 0))
        std::fprintf(stderr, "expert cache: refill copies with %d workgroups, admission margin %.2f\n", cfg_.refill_wgs > 0 ? cfg_.refill_wgs : 64, cfg_.admit_margin);
    if (cfg_.thread) th_ = std::thread([this] { run_thread(); });
}

void ExpertCache::pass_begin() {
    ensure_ok();
    {
        // (with dma_quiesce this lock also waits for a DMA table write in progress: no pass starts while one runs)
        std::lock_guard<std::mutex> lk(tw_mu_);
        if (in_pass_.exchange(true)) throw std::logic_error("expert cache: pass_begin while another pass is in flight (the epoch scheme needs passes strictly one after the other)");
    }
    launch_seq_.fetch_add(1);
    for (std::size_t i = 0; i < snap_.size(); ++i) snap_[i] = resident_bits_[i].load(std::memory_order_relaxed);
}

void ExpertCache::pass_end(const int* block, const int* ids, int nrec) {
    if (!in_pass_.load()) throw std::logic_error("expert cache: pass_end without an open pass");
    pass_done_.store(launch_seq_.load());
    in_pass_.store(false);
    std::vector<std::array<std::uint64_t, 4>> seen(L_.size(), std::array<std::uint64_t, 4>{0, 0, 0, 0});
    std::uint64_t sel = 0, hit = 0, miss = 0, tsel = 0, thit = 0, tmiss = 0, trec = 0, uh = 0, um = 0, zb = 0, vb = 0;
    std::vector<std::uint64_t> lsel(L_.size(), 0), lmiss(L_.size(), 0);
    std::vector<std::pair<int, std::array<int, 8>>> recs;
    recs.reserve(nrec);
    for (int r = 0; r < nrec; ++r) {
        const int b = block[r];
        if (b < 0 || b >= static_cast<int>(L_.size())) throw std::runtime_error("expert cache: routing record for block " + std::to_string(b) + " outside the cache");
        std::array<int, 8> a{};
        for (int k = 0; k < 8; ++k) {
            const int x = ids[8 * r + k];
            if (x < 0 || x >= cfg_.n_experts) throw std::runtime_error("expert cache: routing record with expert id " + std::to_string(x));
            a[k] = x;
            const bool h = (snap_[b * 4 + (x >> 6)] >> (x & 63)) & 1;
            ++sel;
            ++lsel[b];
            if (h) ++hit; else { ++miss; ++lmiss[b]; }
            if (b < 40) { ++tsel; if (h) ++thit; else ++tmiss; }
            std::uint64_t& sw = seen[b][x >> 6];
            if (!((sw >> (x & 63)) & 1)) {
                sw |= 1ull << (x & 63);
                if (h) { ++uh; vb += L_[b].geom.used(); } else { ++um; zb += L_[b].geom.used(); }
            }
        }
        if (b < 40) ++trec;
        recs.emplace_back(b, a);
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        ++st_.passes;
        st_.records += nrec;
        st_.selections += sel; st_.hits += hit; st_.misses += miss;
        st_.trunk_records += trec; st_.trunk_selections += tsel; st_.trunk_hits += thit; st_.trunk_misses += tmiss;
        st_.union_hits += uh; st_.union_misses += um;
        st_.zero_copy_bytes += zb; st_.vram_expert_bytes += vb;
        for (std::size_t i = 0; i < L_.size(); ++i) { st_.layer_sel[i] += lsel[i]; st_.layer_miss[i] += lmiss[i]; }
        if (!error_.empty()) throw std::runtime_error("expert cache failed: " + error_);
        for (auto& r : recs) queue_.push_back(std::move(r));
    }
    cv_.notify_one();
}

void ExpertCache::process_batch(std::vector<std::pair<int, std::array<int, 8>>>& batch) {
    ensure_ok();
    std::vector<std::vector<int>> cand(L_.size());
    for (auto& rec : batch) {
        LayerState& S = *S_[rec.first];
        ++S.clock;
        for (int x : rec.second) {
            S.score[x] += S.w;
            if (S.slot_of[x] < 0 && !S.pending[x] && std::find(cand[rec.first].begin(), cand[rec.first].end(), x) == cand[rec.first].end()) cand[rec.first].push_back(x);
        }
        S.w *= std::exp2(1.0 / cfg_.halflife);
        if (S.w > 1e30) {
            for (double& v : S.score) v *= 1e-30;
            S.w *= 1e-30;
        }
    }
    for (std::size_t il = 0; il < L_.size(); ++il) {
        LayerState& S = *S_[il];
        auto& c = cand[il];
        std::sort(c.begin(), c.end(), [&](int a, int b) { return S.score[a] > S.score[b] || (S.score[a] == S.score[b] && a < b); });
        for (int x : c) {
            if (S.slot_of[x] >= 0 || S.pending[x]) continue;
            int slot = -1, victim = -1;
            for (int s = 0; s < cfg_.slots; ++s)
                if (!S.slot_busy[s] && S.expert_of[s] < 0) { slot = s; break; }
            if (slot < 0) {
                double best = 1e300;
                for (int s = 0; s < cfg_.slots; ++s) {
                    if (S.slot_busy[s]) continue;
                    const double v = S.score[S.expert_of[s]];
                    if (v < best) { best = v; slot = s; }
                }
                if (slot < 0 || !(S.score[x] > best + cfg_.admit_margin * S.w)) {
                    std::lock_guard<std::mutex> lk(mu_);
                    ++st_.rejected;
                    continue;
                }
                victim = S.expert_of[slot];
            }
            if (static_cast<int>(ops_.size()) >= cfg_.max_inflight || free_stage_.size() < 2) {
                std::lock_guard<std::mutex> lk(mu_);
                ++st_.dropped;
                continue;
            }
            start_op(static_cast<int>(il), x, slot, victim);
        }
    }
}

void ExpertCache::start_op(int il, int expert, int slot, int victim, bool restore) {
    ExpertCacheLayer& L = L_[il];
    LayerState& S = *S_[il];
    auto op = std::make_unique<Op>();
    op->layer = il; op->expert = expert; op->slot = slot; op->victim = victim;
    op->t0 = now_ms();
    MAAVO_HIP(hipEventCreateWithFlags(&op->ev, hipEventDisableTiming));
    op->stage_a = free_stage_.back(); free_stage_.pop_back();
    op->stage_b = free_stage_.back(); free_stage_.pop_back();
    S.pending[expert] = 1;
    S.slot_busy[slot] = 1;
    if (victim >= 0) {
        // demote: the victim's table entry goes back to the pinned host copy
        const std::uint8_t* h = L.host_dev + static_cast<std::size_t>(victim) * L.geom.stride;
        set_entry(L.table + victim, h + L.geom.off[0], h + L.geom.off[1], h + L.geom.off[2], op->stage_a);
        MAAVO_HIP(hipEventRecord(op->ev, static_cast<hipStream_t>(copy_stream_)));
        S.slot_of[victim] = -1;
        S.expert_of[slot] = -1;
        --S.resident;
        resident_bits_[il * 4 + (victim >> 6)].fetch_and(~(1ull << (victim & 63)));
        op->stage = Op::DemoteWait;
        std::lock_guard<std::mutex> lk(mu_);
        ++st_.evictions; ++st_.table_writes;
    } else {
        copy_bytes(slot_ptr(L, slot), L.host_dev + static_cast<std::size_t>(expert) * L.geom.stride, L.geom.stride, restore);
        MAAVO_HIP(hipEventRecord(op->ev, static_cast<hipStream_t>(copy_stream_)));
        op->stage = Op::FillWait;
        std::lock_guard<std::mutex> lk(mu_);
        ++st_.refills; st_.refill_bytes += L.geom.stride;
    }
    ops_.push_back(std::move(op));
    ops_n_.store(static_cast<int>(ops_.size()));
}

// Advances every operation as far as it can go without waiting. Returns true while operations remain.
bool ExpertCache::advance_ops() {
    ensure_ok();
    for (std::size_t i = 0; i < ops_.size();) {
        Op& op = *ops_[i];
        ExpertCacheLayer& L = L_[op.layer];
        LayerState& S = *S_[op.layer];
        bool erase = false;
        for (bool again = true; again;) {
            again = false;
            if (op.stage == Op::DemoteWait || op.stage == Op::FillWait || op.stage == Op::PromoteWait) {
                const hipError_t q = hipEventQuery(op.ev);
                if (q == hipErrorNotReady) break;
                if (q != hipSuccess) MAAVO_HIP(q);
            }
            switch (op.stage) {
            case Op::DemoteWait:
                // the table entry of the victim points at the host copy: passes launched from now on cannot reach the slot through it
                op.retire = launch_seq_.load();
                op.t_epoch = now_ms();
                op.stage = Op::EpochWait;
                again = true;
                break;
            case Op::EpochWait:
                if (pass_done_.load() < op.retire) break;
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    st_.epoch_wait_ms += now_ms() - op.t_epoch;
                    ++st_.refills; st_.refill_bytes += L.geom.stride;
                }
                copy_bytes(slot_ptr(L, op.slot), L.host_dev + static_cast<std::size_t>(op.expert) * L.geom.stride, L.geom.stride);
                MAAVO_HIP(hipEventRecord(op.ev, static_cast<hipStream_t>(copy_stream_)));
                op.stage = Op::FillWait;
                break;
            case Op::FillWait: {
                // slot content complete: publish
                std::uint8_t* b = slot_ptr(L, op.slot);
                set_entry(L.table + op.expert, b + L.geom.off[0], b + L.geom.off[1], b + L.geom.off[2], op.stage_b);
                MAAVO_HIP(hipEventRecord(op.ev, static_cast<hipStream_t>(copy_stream_)));
                op.stage = Op::PromoteWait;
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    ++st_.table_writes;
                }
                break;
            }
            case Op::PromoteWait: {
                S.slot_of[op.expert] = op.slot;
                S.expert_of[op.slot] = op.expert;
                S.slot_busy[op.slot] = 0;
                S.pending[op.expert] = 0;
                ++S.resident;
                resident_bits_[op.layer * 4 + (op.expert >> 6)].fetch_or(1ull << (op.expert & 63));
                free_stage_.push_back(op.stage_a);
                free_stage_.push_back(op.stage_b);
                const double ms = now_ms() - op.t0;
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    ++st_.ops_done;
                    st_.op_ms_sum += ms;
                    st_.op_ms_max = std::max(st_.op_ms_max, ms);
                }
                erase = true;
                break;
            }
            }
            if (erase) break;
        }
        if (erase) ops_.erase(ops_.begin() + static_cast<std::ptrdiff_t>(i));
        else ++i;
    }
    ops_n_.store(static_cast<int>(ops_.size()));
    return !ops_.empty();
}

void ExpertCache::run_thread() {
    try {
        MAAVO_HIP(hipSetDevice(device_));
        std::vector<std::pair<int, std::array<int, 8>>> batch;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait_for(lk, (ops_.empty() && restore_n_.load() == 0) ? std::chrono::milliseconds(20) : std::chrono::microseconds(150), [&] { return stop_ || !queue_.empty() || !restore_in_.empty(); });
                if (stop_) return;
                batch.assign(queue_.begin(), queue_.end());
                queue_.clear();
                busy_ = true;
            }
            if (!batch.empty()) process_batch(batch);
            pump_restore();
            advance_ops();
            {
                std::lock_guard<std::mutex> lk(mu_);
                busy_ = false;
                if (queue_.empty() && ops_.empty() && restore_n_.load() == 0 && restore_in_.empty()) idle_cv_.notify_all();
            }
        }
    } catch (const std::exception& e) {
        fail(e.what());
    }
}

void ExpertCache::sync() {
    const double t0 = now_ms();
    if (cfg_.thread) {
        std::unique_lock<std::mutex> lk(mu_);
        // the policy thread is the only one that touches ops_; it signals idle when the queue and the operation list are empty
        while (error_.empty() && !(queue_.empty() && !busy_ && ops_n_.load() == 0 && restore_n_.load() == 0 && restore_in_.empty())) {
            idle_cv_.wait_for(lk, std::chrono::milliseconds(2));
            if (now_ms() - t0 > 60000) throw std::runtime_error("expert cache: sync timed out");
        }
        if (!error_.empty()) throw std::runtime_error("expert cache failed: " + error_);
        return;
    }
    std::vector<std::pair<int, std::array<int, 8>>> batch;
    for (;;) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            batch.assign(queue_.begin(), queue_.end());
            queue_.clear();
        }
        bool more = false;
        try {
            if (!batch.empty()) { process_batch(batch); batch.clear(); }
            pump_restore();
            more = advance_ops() || restore_n_.load() > 0;
        } catch (const std::exception& e) {
            fail(e.what());   // poison: any error of the policy (HIP or other) stops all further copies
            throw;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (queue_.empty() && restore_in_.empty() && !more) return;
        }
        std::this_thread::sleep_for(std::chrono::microseconds(100));
        if (now_ms() - t0 > 60000) throw std::runtime_error("expert cache: sync timed out");
    }
}

// ---- slot lending (M6.2) -----------------------------------------------------------------------------------------------------------------------
void ExpertCache::lend(int rows) {
    ensure_ok();
    if (cfg_.lend_slots <= 0) throw std::logic_error("expert cache: lend() without lendable slots");
    if (rows < 0 || rows > cfg_.lend_slots) throw std::logic_error("expert cache: lend(" + std::to_string(rows) + ") outside the lendable block of " + std::to_string(cfg_.lend_slots) + " rows");
    if (rows == 0) rows = cfg_.lend_slots;
    if (lent_.load()) throw std::logic_error("expert cache: lend() while slots are already lent");
    if (in_pass_.load()) throw std::logic_error("expert cache: lend() while a pass is in flight");
    const double t_sync0 = now_ms();
    // Restores of the previous lending that have not started yet are not worth waiting for (about 30 ms back to back): the policy thread parks them in restore_carry_ and only the
    // operations already in flight finish; the carried experts are re-saved below and come back at the next unlend().
    drop_restore_.store(true);
    cv_.notify_one();
    sync();   // the policy is idle and stays idle (no record arrives while no pass ends): its state may be edited from this thread
    drop_restore_.store(false);
    lend_sync_ms_ = now_ms() - t_sync0;
    const int first = active_slots() - rows, last = active_slots();
    lent_saved_.assign(L_.size(), {});
    lent_reserved_.clear();
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (const Restore& r : restore_carry_) {
            LayerState& S = *S_[r.layer];
            if (S.slot_of[r.expert] >= 0) continue;
            lent_saved_[r.layer].emplace_back(r.slot, r.expert);
            // A larger loan before this one left the slot empty and it lies below this loan: keep the policy from filling it meanwhile (unlend() would wait for that copy and the
            // carried expert would lose its slot).
            if (rows < cfg_.lend_slots && r.slot < first && !S.slot_busy[r.slot] && S.expert_of[r.slot] < 0) {
                S.slot_busy[r.slot] = 1;
                lent_reserved_.emplace_back(r.layer, r.slot);
            }
        }
        restore_carry_.clear();
    }
    std::uint64_t ev = 0;
    const bool batch = lend_list_ != nullptr;   // one shader launch for all demotions (480 single-entry launches cost about 30 ms)
    for (std::size_t il = 0; il < L_.size(); ++il) {
        ExpertCacheLayer& L = L_[il];
        LayerState& S = *S_[il];
        for (int s = first; s < last; ++s) {
            if (S.slot_busy[s]) throw std::logic_error("expert cache: lend() found a busy slot after the policy drained");
            const int x = S.expert_of[s];
            if (x >= 0) {   // demote: the table entry goes back to the pinned host copy (shader store), exactly as the demote step of an eviction
                const std::uint8_t* h = L.host_dev + static_cast<std::size_t>(x) * L.geom.stride;
                if (batch) {
                    unsigned long long* w = lend_list_ + 4 * ev;
                    w[0] = reinterpret_cast<unsigned long long>(L.table + x);
                    w[1] = reinterpret_cast<unsigned long long>(h + L.geom.off[0]);
                    w[2] = reinterpret_cast<unsigned long long>(h + L.geom.off[1]);
                    w[3] = reinterpret_cast<unsigned long long>(h + L.geom.off[2]);
                } else {
                    set_entry(L.table + x, h + L.geom.off[0], h + L.geom.off[1], h + L.geom.off[2], -1);
                }
                S.slot_of[x] = -1;
                S.expert_of[s] = -1;
                --S.resident;
                resident_bits_[il * 4 + (x >> 6)].fetch_and(~(1ull << (x & 63)));
                lent_saved_[il].emplace_back(s, x);
                ++ev;
            }
            S.slot_busy[s] = 1;   // excluded from every free-slot and victim search
        }
    }
    if (batch && ev) {
        const void* lp = lend_list_dev_;
        int n = static_cast<int>(ev);
        void* args[2] = {&lp, &n};
        MAAVO_HIP(hipModuleLaunchKernel(static_cast<hipFunction_t>(fn_set_many_), 1, 1, 1, 256, 1, 1, 0, static_cast<hipStream_t>(copy_stream_), args, nullptr));
    }
    MAAVO_HIP(hipStreamSynchronize(static_cast<hipStream_t>(copy_stream_)));   // every table write is complete
    // epoch: no pass is in flight and every earlier pass has ended (pass_end ran after its stream synchronised), so no kernel can still hold a pointer into a lent slot
    if (pass_done_.load() != launch_seq_.load()) throw std::logic_error("expert cache: lend() with an unfinished pass");
    lent_rows_ = rows;
    lent_.store(true);
    std::lock_guard<std::mutex> lk(mu_);
    st_.evictions += ev;
    st_.table_writes += ev;
}

// M7.2: permanent retirement of the top `n` active slot rows (see the header). Same safety argument as lend(): nothing is in flight, so no kernel can hold a pointer into a
// demoted slot once the table writes have completed; unlike lend() the slots never come back.
int ExpertCache::retire(int n) {
    ensure_ok();
    if (n <= 0) return active_slots();
    if (lent_.load()) throw std::logic_error("expert cache: retire() while slots are lent");
    if (in_pass_.load()) throw std::logic_error("expert cache: retire() while a pass is in flight");
    if (cfg_.dma) throw std::runtime_error("unsupported: retiring cache slots needs shader table writes (not --cache-dma)");
    if (active_slots() - n < cfg_.lend_slots + 4)
        throw std::runtime_error("unavailable: retiring " + std::to_string(n) + " of " + std::to_string(active_slots()) + " cache slots would leave fewer than " + std::to_string(cfg_.lend_slots + 4) + " (the lendable prefill block plus 4)");
    drop_restore_.store(true);
    cv_.notify_one();
    sync();   // the policy is idle and stays idle: its state may be edited from this thread
    drop_restore_.store(false);
    {
        std::lock_guard<std::mutex> lk(mu_);
        restore_carry_.clear();   // parked restores of an earlier lend: their slots may be retired now; the experts come back through the normal policy
        restore_.clear();
        restore_n_.store(0);
    }
    const int s1 = active_slots(), s0 = s1 - n;
    const std::size_t cap = lend_list_n_ ? lend_list_n_ : 0;
    std::uint64_t ev = 0, total = 0;
    auto flush = [&] {
        if (ev) {
            const void* lp = lend_list_dev_;
            int cnt = static_cast<int>(ev);
            void* args[2] = {&lp, &cnt};
            MAAVO_HIP(hipModuleLaunchKernel(static_cast<hipFunction_t>(fn_set_many_), 1, 1, 1, 256, 1, 1, 0, static_cast<hipStream_t>(copy_stream_), args, nullptr));
            MAAVO_HIP(hipStreamSynchronize(static_cast<hipStream_t>(copy_stream_)));
            total += ev;
            ev = 0;
        }
    };
    for (std::size_t il = 0; il < L_.size(); ++il) {
        ExpertCacheLayer& L = L_[il];
        LayerState& S = *S_[il];
        for (int s = s0; s < s1; ++s) {
            if (S.slot_busy[s]) throw std::logic_error("expert cache: retire() found a busy slot after the policy drained");
            const int x = S.expert_of[s];
            if (x >= 0) {
                const std::uint8_t* h = L.host_dev + static_cast<std::size_t>(x) * L.geom.stride;
                if (cap) {
                    if (ev == cap) flush();
                    unsigned long long* w = lend_list_ + 4 * ev;
                    w[0] = reinterpret_cast<unsigned long long>(L.table + x);
                    w[1] = reinterpret_cast<unsigned long long>(h + L.geom.off[0]);
                    w[2] = reinterpret_cast<unsigned long long>(h + L.geom.off[1]);
                    w[3] = reinterpret_cast<unsigned long long>(h + L.geom.off[2]);
                    ++ev;
                } else {
                    set_entry(L.table + x, h + L.geom.off[0], h + L.geom.off[1], h + L.geom.off[2], -1);
                    ++total;
                }
                S.slot_of[x] = -1;
                S.expert_of[s] = -1;
                --S.resident;
                resident_bits_[il * 4 + (x >> 6)].fetch_and(~(1ull << (x & 63)));
            }
            S.slot_busy[s] = 1;
        }
    }
    flush();
    MAAVO_HIP(hipStreamSynchronize(static_cast<hipStream_t>(copy_stream_)));   // every table write is complete
    if (pass_done_.load() != launch_seq_.load()) throw std::logic_error("expert cache: retire() with an unfinished pass");
    retired_ += n;
    write_rng();
    MAAVO_HIP(hipStreamSynchronize(static_cast<hipStream_t>(copy_stream_)));
    std::lock_guard<std::mutex> lk(mu_);
    st_.evictions += total;
    st_.table_writes += total;
    return active_slots();
}

int ExpertCache::unretire(int n) {
    ensure_ok();
    if (n <= 0) return active_slots();
    if (n > retired_) throw std::logic_error("expert cache: unretire(" + std::to_string(n) + ") with " + std::to_string(retired_) + " retired rows");
    if (lent_.load()) throw std::logic_error("expert cache: unretire() while slots are lent");
    if (in_pass_.load()) throw std::logic_error("expert cache: unretire() while a pass is in flight");
    drop_restore_.store(true);
    cv_.notify_one();
    sync();   // the policy is idle: its state may be edited from this thread
    drop_restore_.store(false);
    const int s0 = active_slots(), s1 = s0 + n;
    for (std::size_t il = 0; il < L_.size(); ++il) {
        LayerState& S = *S_[il];
        for (int s = s0; s < s1; ++s) {
            if (S.expert_of[s] >= 0) throw std::logic_error("expert cache: unretire() found an expert in a retired slot");
            S.slot_busy[s] = 0;   // back in every free-slot and victim search
        }
    }
    retired_ -= n;
    write_rng();
    MAAVO_HIP(hipStreamSynchronize(static_cast<hipStream_t>(copy_stream_)));
    return active_slots();
}

void ExpertCache::unlend() {
    ensure_ok();
    if (!lent_.load()) throw std::logic_error("expert cache: unlend() without lend()");
    if (in_pass_.load()) throw std::logic_error("expert cache: unlend() while a pass is in flight");
    sync();   // the routing records of the lending period are processed with the reduced slot count
    const int first = active_slots() - lent_rows_, last = active_slots();   // retire() / unretire() refuse to run during a loan
    for (const auto& r : lent_reserved_) S_[r.first]->slot_busy[r.second] = 0;
    lent_reserved_.clear();
    std::vector<Restore> rs;
    for (std::size_t il = 0; il < L_.size(); ++il) {
        LayerState& S = *S_[il];
        for (int s = first; s < last; ++s) S.slot_busy[s] = 0;
        for (auto& pr : lent_saved_[il]) rs.push_back({static_cast<int>(il), pr.first, pr.second});
    }
    lent_saved_.clear();
    lent_rows_ = 0;
    lent_.store(false);
    {
        std::lock_guard<std::mutex> lk(mu_);
        restore_in_.insert(restore_in_.end(), rs.begin(), rs.end());
    }
    cv_.notify_one();
}

// Policy thread (or sync() in manual mode): starts the refills that give returned slots their previous experts back, as far as the operation budget allows.
bool ExpertCache::pump_restore() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!restore_in_.empty()) {
            restore_.insert(restore_.end(), restore_in_.begin(), restore_in_.end());
            restore_in_.clear();
        }
        if (drop_restore_.load()) {   // lend() is waiting: park everything that has not started
            restore_carry_.insert(restore_carry_.end(), restore_.begin(), restore_.end());
            restore_.clear();
            restore_n_.store(0);
            return false;
        }
    }
    std::size_t i = 0;
    for (; i < restore_.size(); ++i) {
        if (static_cast<int>(ops_.size()) >= cfg_.max_inflight || free_stage_.size() < 2) break;
        const Restore& r = restore_[i];
        LayerState& S = *S_[r.layer];
        if (S.slot_of[r.expert] >= 0 || S.pending[r.expert]) continue;   // the expert came back by itself
        int slot = r.slot;
        if (S.slot_busy[slot] || S.expert_of[slot] >= 0) {   // the policy used the slot meanwhile: any other free slot of the layer
            slot = -1;
            for (int s = 0; s < cfg_.slots; ++s)
                if (!S.slot_busy[s] && S.expert_of[s] < 0) { slot = s; break; }
            if (slot < 0) continue;
        }
        start_op(r.layer, r.expert, slot, -1, true);
    }
    restore_.erase(restore_.begin(), restore_.begin() + static_cast<std::ptrdiff_t>(i));
    restore_n_.store(static_cast<int>(restore_.size()));
    return !restore_.empty();
}

void ExpertCache::audit() {
    ensure_ok();
    sync();   // policy idle: no operation in flight, nothing queued, so the table must equal the policy's view
    hipStream_t s = static_cast<hipStream_t>(copy_stream_);
    MAAVO_HIP(hipStreamSynchronize(s));
    for (std::size_t il = 0; il < L_.size(); ++il) {
        unsigned long long n16 = kTableBytes / 16;
        void* dst = static_cast<std::uint8_t*>(seed_stage_dev_) + il * kTableBytes;
        const void* src = L_[il].table;
        void* args[3] = {&dst, &src, &n16};
        MAAVO_HIP(hipModuleLaunchKernel(static_cast<hipFunction_t>(fn_copy_), 1, 1, 1, 256, 1, 1, 0, s, args, nullptr));
    }
    MAAVO_HIP(hipStreamSynchronize(s));
    std::uint64_t bad = 0;
    std::string first;
    for (std::size_t il = 0; il < L_.size(); ++il) {
        const ExpertCacheLayer& L = L_[il];
        const LayerState& S = *S_[il];
        const auto* got = reinterpret_cast<const std::uint64_t*>(reinterpret_cast<const std::uint8_t*>(seed_stage_) + il * kTableBytes);
        for (int x = 0; x < cfg_.n_experts; ++x) {
            const std::uint8_t* base = S.slot_of[x] >= 0 ? slot_ptr(L, S.slot_of[x]) : L.host_dev + static_cast<std::size_t>(x) * L.geom.stride;
            for (int k = 0; k < 3; ++k) {
                const std::uint64_t want = reinterpret_cast<std::uint64_t>(base + L.geom.off[k]);
                if (got[3 * x + k] != want) {
                    if (!bad) first = "layer " + std::to_string(il) + " expert " + std::to_string(x) + " pointer " + std::to_string(k) + " is 0x" + [&] { char b[32]; std::snprintf(b, sizeof b, "%llx", static_cast<unsigned long long>(got[3 * x + k])); return std::string(b); }() +
                                      ", the policy expects 0x" + [&] { char b[32]; std::snprintf(b, sizeof b, "%llx", static_cast<unsigned long long>(want)); return std::string(b); }();
                    ++bad;
                }
            }
        }
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        ++st_.audit_runs;
        st_.audit_bad += bad;
    }
    if (bad) {
        const std::string msg = "table audit: " + std::to_string(bad) + " table pointer(s) differ from the policy's view (first: " + first + ")";
        fail(msg);
        throw std::runtime_error("expert cache: " + msg);
    }
}

ExpertCacheStats ExpertCache::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    return st_;
}

void ExpertCache::reset_stats() {
    std::lock_guard<std::mutex> lk(mu_);
    const std::uint64_t sb = st_.seed_bytes;
    const double sm = st_.seed_ms;
    st_ = ExpertCacheStats{};
    st_.layer_sel.assign(L_.size(), 0);
    st_.layer_miss.assign(L_.size(), 0);
    st_.seed_bytes = sb;
    st_.seed_ms = sm;
}

bool ExpertCache::resident(int il, int expert) const { return (resident_bits_[il * 4 + (expert >> 6)].load() >> (expert & 63)) & 1; }
int ExpertCache::resident_count(int il) const {
    int n = 0;
    for (int w = 0; w < 4; ++w) n += __builtin_popcountll(resident_bits_[il * 4 + w].load());
    return n;
}

} // namespace maavo::engine
