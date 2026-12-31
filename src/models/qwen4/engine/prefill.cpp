// (standard headers first: the HIP headers define macros that break them)
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "models/qwen4/engine/prefill.h"

#include "core/image_ids.h"
#include "models/qwen4/ref/layers.h"
#include "cpu/ref/ops.h"
#include "gpu/device.h"
#include "gpu/module.h"
#include "models/qwen4/kernels/decode_params.h"   // PCacheRng, the sizes of the recurrent state
#include "models/qwen4/kernels/prefill_params.h"

namespace maavo::engine {

using gpu::Launcher;
using maavo_pf::kStream;
using maavo_pf::kToken;
using maavo_pf::kZ;
using maavo_pf::row16;
using maavo_pf::row32;
using maavo_pf::Tile;
using maavo_pf::TileRange;
using maavo_pf::TileRanges;

namespace {

constexpr int E = 2048, HD = 4 * E;        // width of a stream of the residual, and of all four
constexpr int FF = 512;                    // hidden width of an expert
constexpr int kExperts = 256;
constexpr int kTop = 512;                  // blocks of 4 positions that a QSA token attends to
constexpr int kSel = 528;                  // a row of the lists of these blocks
constexpr int kUnion = 2 * (kTop + 1);     // a row of the lists for two tokens
constexpr int kGram = 16;                  // engram rows per token
constexpr int kLearn = 128;                // tokens at the end of a call whose routes the expert cache gets to see
constexpr int kHeadRows = 64;              // positions whose logits are computed at a time
constexpr std::size_t kScores = std::size_t(32) << 20;   // bytes of scores at a time. They are read back at once: so few stay in the Infinity Cache
constexpr int kThreads = 16;               // for the gathers: more than cores, because rows may have to come from the disk
constexpr std::uint32_t kQ4_1 = 3, kIQ4_NL = 20;   // ggml type ids

typedef std::uint16_t half;                // F16 or BF16; the host needs only the size
typedef std::chrono::steady_clock Clock;

constexpr int div_up(int n, int d) { return (n + d - 1) / d; }

// Adds its lifetime to a sum of milliseconds
class Timer {
public:
    explicit Timer(double& sum) : sum_(sum) {}
    ~Timer() { sum_ += std::chrono::duration<double, std::milli>(Clock::now() - t0_).count(); }
private:
    double& sum_;
    Clock::time_point t0_ = Clock::now();
};

// Hands out pieces of a block of memory. Without a block it only counts.
struct Arena {
    std::uint8_t* base = nullptr;
    std::size_t used = 0, most = 0;
    template <class T> T* take(std::size_t n) {
        T* p = base ? reinterpret_cast<T*>(base + used) : nullptr;
        used += (n * sizeof(T) + 255) / 256 * 256;
        most = std::max(most, used);
        return p;
    }
};

// What the scratch memory of a run has to hold
struct Shape {
    int cap = 64;            // tokens of a chunk, a multiple of 64. A chunk that does not start at one counts from the last multiple of 64 in front of it
    int blocks = 0;          // blocks of 4 positions in front of the end of the run
    std::size_t stage = 0;   // bytes for the experts that a layer gets from the feed
};

struct Scratch {
    int cap, slice, stride, head_rows;      // of the shape; tokens whose scores are computed at a time, and the blocks in a row of them; positions whose logits are computed at a time
    std::uint8_t* stage[2];                 // experts for the layers with even and with odd numbers
    // Behind most of the rows is a gap: see row16, row32, kStream and kToken in prefill_params.h
    float *H, *z, *y;                       // residual [cap][4][E]; [4][cap][kZ]; output of the block [cap][E]
    float *scale[2], *gates[2];             // of the residual's norm and of the block's output [cap][4]: the current ones, and room for the next
    half *lo, *a16, *abf;                   // [cap][256]; the input of the block [cap][E], as F16 and as BF16
    float* emb;                             // embeddings for the MTP block [cap][E]
    std::uint8_t* gram;                     // engram rows [cap][kGram][row]
    int *ids, *rope;                        // routes [layer][cap][8]; rotary positions [cap + 3][3], with images
    float *hist, *conv;                     // the PLE history and a convolution state in front of the chunk
    // The blocks and the head use the same memory one after the other
    struct { float *Eg, *key, *value, *G, *N; half* E16; } ple;
    struct { half *qkvz, *u, *o, *o16, *kt, *m, *p; float *ba, *beta, *decay, *scale; } gdn;
    struct { float *Q, *K, *V, *Ik, *Iq, *Qn, *IQn, *scores; int *sel, *nsel, *nub; unsigned* ub; half* O; } qsa;
    struct { float *logits, *wts, *gate, *shared; int *hist, *first, *pair_tok, *slot; Tile* tiles; TileRanges* ranges; half *h, *sh, *y; } moe;
    struct { half* X; } mtp;                // [4][cap][2 E]
    struct { float* logits; int* tok; } head;
};

// Small tables of the experts. They stay on the device; the host reads the first three after every chunk
struct Tables {
    unsigned* bad;                          // [4], see pf_moe_plan
    int *pairs, *place;                     // [layer][kExperts]: (token, choice) pairs of an expert; its place in the staging memory (pf_feed)
    unsigned* known;                        // [layer]: the chunk whose routes are known
    unsigned long long* where;              // [2][kExperts][3]: the addresses of the matrices, for the layers with even and with odd numbers
    int *home, *taken, *hyper;              // the WGP of the feed; [2] for pf_gdn_scan; [kHcWork] for pf_hc
    std::size_t to_host, bytes;

    Tables(std::uint8_t* base, std::size_t layers) {
        Arena m{base};
        bad = m.take<unsigned>(4);
        pairs = m.take<int>(layers * kExperts);
        place = m.take<int>(layers * kExperts);
        to_host = m.used;
        known = m.take<unsigned>(layers);
        where = m.take<unsigned long long>(2 * kExperts * 3);
        home = m.take<int>(1);
        taken = m.take<int>(2);
        hyper = m.take<int>(maavo_pf::kHcWork);
        bytes = m.used;
    }
};

struct ExpertTypes { const char *gate_up, *down; };
ExpertTypes types_of(gpu::MoeKind k) {
    using gpu::MoeKind;
    switch (k) {
        case MoeKind::IQ4XS_Q4K: return {"iq4_xs", "q4_k"};
        case MoeKind::Q5K_Q5K: return {"q5_k", "q5_k"};
        case MoeKind::IQ2XXS_IQ2XS: return {"iq2_xxs", "iq2_xs"};
        case MoeKind::IQ2XS_IQ2S: return {"iq2_xs", "iq2_s"};
        case MoeKind::IQ2S_IQ3XXS: return {"iq2_s", "iq3_xxs"};
        case MoeKind::IQ3XXS_IQ3S: return {"iq3_xxs", "iq3_s"};
        case MoeKind::IQ3S_IQ4XS: return {"iq3_s", "iq4_xs"};
    }
    throw std::logic_error("prefill: unknown expert types");
}
std::string kernel_for(const char* prefix, const Lin& w) { return std::string(prefix) + (w.kind == Lin::BF16 ? "bf16" : w.kind == Lin::F32 ? "f32" : gpu::wtype_info(w.wt).name); }
std::string kernel_for(const HcW& w) { return kernel_for("pf_hc_", w.down) + kernel_for("_", w.up); }

} // namespace

struct Prefiller::Impl {
    const PrefillBinding b;
    const model::ModelConfig& cfg;
    const std::vector<LayerW>& layers;
    const int chunk, n_layer, n_vocab;
    const bool prof;
    const float eps;
    ExpertCache* cache = nullptr;

    hipStream_t st, feed_st = nullptr;
    Launcher gemm{"prefill_gemm"}, ops{"prefill_ops"};
    std::optional<Launcher> gram_ops, image_ops;   // for engram tables and PLE projections of other types; for chunks with images
    cpu::ref::ThreadPool pool{kThreads};

    // The inputs of a chunk, gathered by the host. Two of them: while the GPU works on a chunk, the next one is gathered
    struct Input { gpu::PinnedBuffer emb, gram; } in[2];   // [chunk][E]; [chunk][kGram][engram_row_bytes]
    gpu::PinnedBuffer rope, logits, tok;
    gpu::DeviceBuffer own;                           // the scratch memory, when there is no expert cache to borrow it from
    Scratch s{};

    // The experts that are not in the cache come through the feed (pf_feed), a kernel on a stream of its own that is up to two layers ahead. Its staging memory has two halves, for the layers with even and
    // with odd numbers.
    gpu::DeviceBuffer d_tables;
    gpu::PinnedBuffer h_tables;
    Tables tab, seen;                                // on the device; what the host has read
    gpu::PinnedBuffer order, routes;                 // [layer][kExperts]: the lists of the feeds; [layer][kLearn][8]
    std::vector<int> n_away;                         // [layer]: experts that are not in the cache
    std::vector<maavo_pf::Away> away;
    gpu::Event fed[2]{gpu::Event(hipEventDisableTiming), gpu::Event(hipEventDisableTiming)};    // the experts for a layer have come
    gpu::Event used[2]{gpu::Event(hipEventDisableTiming), gpu::Event(hipEventDisableTiming)};   // a layer has used them
    std::size_t stage_room = 0;                      // bytes of a half
    unsigned epoch = 0;                              // number of the running chunk, counted over the life of the prefiller

    // The running call
    const PrefillCall* call = nullptr;
    PrefillStats* stats = nullptr;
    int end = 0;                                     // position behind it
    int saved = 0;                                   // tokens of the running chunk in front of the position whose state goes to b.image; 0: none
    bool to_add = false;                             // s.y is not in the residual yet: the next hyper-connection adds it
    bool with_images = false;                        // an image stands in the running chunk or in front of it: the rotary positions come from s.rope

    std::function<bool()> cancel;
    std::function<void(int)> progress;
    std::function<void(int, bool)> hook;
    std::function<void(int, int, int, const float*)> tap;
    int kv_limit = 0;
    int stage_limit = -1;                            // tests
    bool fail_feed = false;

    std::vector<std::unique_ptr<gpu::Event>> events;   // of the profile (EngineOptions::prefill_prof)
    std::vector<const char*> marks;

    // ---- setup -----------------------------------------------------------------------------------------------------------------------------------------------

    Impl(PrefillBinding bind, int max_chunk, bool profile)
        : b(std::move(bind)), cfg(*b.cfg), layers(*b.layers), chunk(max_chunk & ~63), n_layer(static_cast<int>(cfg.n_layer)), n_vocab(static_cast<int>(cfg.n_vocab)), prof(profile), eps(cfg.rms_eps),
          st(b.stream), tab(nullptr, cfg.n_layer), seen(nullptr, cfg.n_layer), n_away(cfg.n_layer, 0), away(cfg.n_layer) {
        if (max_chunk < 64 || max_chunk > 8192) throw std::runtime_error("prefill: chunks of " + std::to_string(max_chunk) + " tokens are outside 64..8192");
        if (b.max_ctx / 4 + 1 >= 32 * 1056) throw std::runtime_error("unsupported: batched prefill reaches 135000 positions, max_ctx is " + std::to_string(b.max_ctx));   // UB_NW in prefill_ops.hip
        check_types();
        for (Input& x : in) {
            x.emb.ensure(static_cast<std::size_t>(chunk) * E * 4);
            x.gram.ensure(static_cast<std::size_t>(chunk) * kGram * b.engram_row_bytes);
        }
        logits.ensure(static_cast<std::size_t>(n_vocab) * 4);
        tok.ensure(sizeof(std::int32_t));
        d_tables.alloc(tab.bytes);
        d_tables.zero();
        MAAVO_HIP(hipStreamSynchronize(nullptr));
        h_tables.ensure(tab.to_host);
        tab = Tables(d_tables.as<std::uint8_t>(), cfg.n_layer);
        seen = Tables(h_tables.host(), cfg.n_layer);
        if (b.stores.empty()) { own.alloc(size_of(largest())); return; }
        if (b.stores.size() != cfg.n_layer || !b.ranges) throw std::logic_error("prefill: the expert stores of all trunk layers are needed");
        order.ensure(b.stores.size() * kExperts);
        routes.ensure(b.stores.size() * kLearn * 8 * sizeof(int));
        int low = 0, high = 0;
        MAAVO_HIP(hipDeviceGetStreamPriorityRange(&low, &high));
        MAAVO_HIP(hipStreamCreateWithPriority(&feed_st, hipStreamNonBlocking, high));   // its single workgroup needs a place soon and takes hardly any
    }
    ~Impl() {
        (void)hipStreamSynchronize(st);
        if (feed_st) { (void)hipStreamSynchronize(feed_st); (void)hipStreamDestroy(feed_st); }
    }

    // Refuses a model that has no kernels for one of its tensor types
    void check_types() {
        const auto refuse = [](const std::string& why) { throw std::runtime_error("unsupported: batched prefill " + why); };
        std::set<std::string> need;
        const auto connection = [&](const HcW& w) {
            if (w.down.cols != HD || w.up.cols != 256 || w.up.rows != HD) refuse("needs hyper-connections of width 256");
            need.insert(kernel_for(w));
        };
        const auto dense = [&](std::initializer_list<const Lin*> ws) { for (const Lin* w : ws) need.insert(kernel_for("pf_gemm_", *w)); };
        connection(b.head_hc);
        dense({&b.output});
        int n_ple = 0;
        for (int il = 0; il < n_layer; ++il) {
            const LayerW& L = layers[static_cast<std::size_t>(il)];
            connection(L.hc_attn);
            connection(L.hc_ffn);
            if (L.gdn) dense({&L.qkvz, &L.beta_alpha, &L.ssm_out});
            else dense({&L.q, &L.k, &L.v, &L.o, &L.idx_q, &L.idx_k});
            if (!L.gdn && cfg.kpool(il) != 4) refuse("needs the indexer pooling ratio 4, layer " + std::to_string(il) + " has " + std::to_string(cfg.kpool(il)));
            if (L.router.kind != Lin::BF16 || L.router.rows != kExperts || L.router.cols != E) refuse("needs BF16 routers for 256 experts");
            if (L.sh_gate.kind != L.sh_up.kind || L.sh_gate.wt != L.sh_up.wt) refuse("needs one type for gate and up of the shared expert");
            need.insert(kernel_for("pf_shared_gu_", L.sh_gate));
            dense({&L.sh_down});
            need.insert(std::string("pf_moe_gu_") + types_of(L.moe_kind).gate_up);
            need.insert(std::string("pf_moe_dn_") + types_of(L.moe_kind).down);
            if (!L.has_ple) continue;
            ++n_ple;
            dense({&L.ple_key, &L.ple_value});
            if (L.ple_key.kind != L.ple_value.kind) refuse("needs both PLE projections in BF16 or both quantized");
            if (b.engram_type == kQ4_1 || L.ple_key.kind == Lin::Quant) gram_ops.emplace("engram_var");
        }
        if (n_ple > 1) refuse("supports one PLE block, the model has " + std::to_string(n_ple));
        if (b.engram_type != kIQ4_NL && b.engram_type != kQ4_1) refuse("reads IQ4_NL and Q4_1 engram rows, not ggml type " + std::to_string(b.engram_type));
        if (b.mtp_hprev) {
            const LayerW& L = layers.back();
            if (cfg.kpool(n_layer) != 4) refuse("needs the indexer pooling ratio 4, the MTP block has " + std::to_string(cfg.kpool(n_layer)));
            connection(L.hc_attn);
            dense({&b.mtp_eh, &L.k, &L.v, &L.idx_k});
        }
        for (const std::string& k : need)
            if (!gemm.has(k.c_str())) refuse("has no kernel " + k);
    }

    // ---- memory ----------------------------------------------------------------------------------------------------------------------------------------------

    // The scratch memory of a run in the block at `base`. Returns its size
    std::size_t lay_out(Scratch& s, std::uint8_t* base, const Shape& z) const {
        Arena m{base};
        const std::size_t T = static_cast<std::size_t>(z.cap), groups = T / 64, pairs = 8 * T, sorted = (pairs + 1023) / 1024 * kExperts;
        s.cap = z.cap;
        for (auto& p : s.stage) p = m.take<std::uint8_t>(z.stage);
        // pf_hc reads the residual by 64 rows, for the head from any row on. What lies in the rows behind the last one goes through the caches of its launch, so it must not be anything that the launch writes
        s.H = m.take<float>((T + 64) * kToken);
        s.z = m.take<float>(4 * T * kZ);
        for (float*& p : s.scale) p = m.take<float>(T * 4);
        s.lo = m.take<half>(T * 256);
        for (float*& p : s.gates) p = m.take<float>(T * 4);
        s.a16 = m.take<half>(T * row16(E));
        s.abf = m.take<half>(T * row16(E));
        s.y = m.take<float>(T * row32(E));
        s.emb = m.take<float>(b.mtp_hprev ? T * row32(E) : 0);
        s.gram = m.take<std::uint8_t>(T * kGram * b.engram_row_bytes);
        s.ids = m.take<int>(cfg.n_layer * T * 8);
        s.rope = m.take<int>((T + 4) * 3);
        s.hist = m.take<float>(maavo_pk::kHistSlot);
        s.conv = m.take<float>(maavo_pk::kCSlot);
        const std::size_t block = m.used;
        const auto next = [&] { m.used = block; };
        s.ple.Eg = m.take<float>(T * row32(E));
        s.ple.E16 = m.take<half>(T * row16(E));
        s.ple.key = m.take<float>(T * row32(HD));
        s.ple.value = m.take<float>(T * row32(E));
        s.ple.G = m.take<float>(T * row32(HD));
        s.ple.N = m.take<float>(T * row32(HD));
        next();
        s.gdn.qkvz = m.take<half>(T * row16(12288));
        s.gdn.ba = m.take<float>(T * 64);
        s.gdn.u = m.take<half>(T * row16(HD));
        s.gdn.beta = m.take<float>(T * 32);
        s.gdn.decay = m.take<float>(T * 32);
        s.gdn.o = m.take<half>(T * row16(4096));
        s.gdn.o16 = m.take<half>(T * row16(4096));
        s.gdn.kt = m.take<half>(groups * 16 * 64 * 128);
        for (half** p : {&s.gdn.m, &s.gdn.p}) *p = m.take<half>(groups * 32 * 10 * 256);
        s.gdn.scale = m.take<float>(groups * 32 * 128);
        next();
        s.stride = z.blocks;
        s.slice = z.blocks <= kTop ? z.cap : std::clamp(static_cast<int>(kScores / 4 / static_cast<std::size_t>(z.blocks)) & ~15, 16, z.cap);
        s.qsa.Q = m.take<float>(T * row32(HD));
        s.qsa.K = m.take<float>(T * row32(512));
        s.qsa.V = m.take<float>(T * row32(512));
        s.qsa.Ik = m.take<float>(T * row32(128));
        s.qsa.Iq = m.take<float>(T * row32(512));
        s.qsa.Qn = m.take<float>(T * row32(4096));
        s.qsa.IQn = m.take<float>(T * row32(512));
        s.qsa.sel = m.take<int>(T * kSel);
        s.qsa.nsel = m.take<int>(T);
        s.qsa.ub = m.take<unsigned>((T / 2 + 1) * kUnion);
        s.qsa.nub = m.take<int>(T / 2 + 1);
        s.qsa.O = m.take<half>(T * row16(4096));
        s.qsa.scores = m.take<float>(z.blocks <= kTop ? 0 : static_cast<std::size_t>(s.slice) * static_cast<std::size_t>(z.blocks));
        next();
        s.moe.logits = m.take<float>(T * kExperts);
        s.moe.wts = m.take<float>(pairs);
        s.moe.gate = m.take<float>(T);
        s.moe.hist = m.take<int>(sorted);
        s.moe.first = m.take<int>(sorted);
        s.moe.pair_tok = m.take<int>(pairs);
        s.moe.slot = m.take<int>(pairs);
        s.moe.tiles = m.take<Tile>(pairs / 128 + kExperts);
        s.moe.ranges = m.take<TileRanges>(1);
        s.moe.h = m.take<half>(pairs * row16(FF));
        s.moe.sh = m.take<half>(T * row16(FF));
        s.moe.shared = m.take<float>(T * row32(E));
        s.moe.y = m.take<half>(std::min<std::size_t>(T, kPassTokens) * 8 * E + pairs * row16(0));
        next();
        s.mtp.X = m.take<half>(b.mtp_hprev ? 4 * T * row16(2 * E) : 0);
        next();
        s.head.tok = m.take<int>(kHeadRows);
        s.head_rows = std::clamp(static_cast<int>((m.most - m.used) / (cfg.n_vocab * std::size_t(4))), 1, kHeadRows);
        s.head.logits = m.take<float>(static_cast<std::size_t>(s.head_rows) * cfg.n_vocab);
        return m.most;
    }
    std::size_t size_of(const Shape& z) const { Scratch unused{}; return lay_out(unused, nullptr, z); }
    Shape largest() const { return {chunk, b.max_ctx / 4, stage_bytes(chunk)}; }

    // Memory for the experts that a layer of a chunk of T tokens gets from the feed. A short chunk needs fewer, but also gets some for nothing, because the feed starts before the routes are known
    std::size_t stage_bytes(int T) const {
        std::size_t record = 0;
        for (const auto& x : b.stores) record = std::max(record, x.geom.stride);
        return record * static_cast<std::size_t>(T <= 256 ? 96 : T <= 1024 ? 136 : 168);
    }

    // The down projection of the experts takes the columns of the output in so many passes that the outputs of all pairs in a pass, 32 MB, stay in the Infinity Cache until they are added up
    static constexpr int kPassTokens = 1024;
    static int passes(int T) { int n = 1; while (n * kPassTokens < T) n *= 2; return n; }

    // Rows of the expert cache, borrowed for the scratch memory of a run
    class Loan {
    public:
        Loan(Impl& i, std::size_t bytes) : i_(i) {
            Timer t(i.stats->lend_ms);
            const int rows = static_cast<int>((bytes + i.cache->pitch() - 1) / i.cache->pitch());
            i.cache->lend(rows);
            memory = i.cache->row(i.cache->active_slots() - rows);
            open_ = true;
        }
        Loan(const Loan&) = delete;
        Loan& operator=(const Loan&) = delete;
        void give_back() {   // every kernel of the run has ended
            Timer t(i_.stats->unlend_ms);
            open_ = false;
            i_.cache->unlend();
        }
        ~Loan() {   // the run failed: some of its kernels may still write to the memory
            if (!open_) return;
            for (hipStream_t x : {i_.st, i_.feed_st})
                if (const hipError_t e = hipStreamSynchronize(x); e != hipSuccess) i_.cache->poison(std::string("a prefill failed, and its kernels cannot be waited for: ") + hipGetErrorString(e));
            try { i_.cache->unlend(); } catch (const std::exception&) {}   // a poisoned cache says why at its next use
        }
        std::uint8_t* memory = nullptr;
    private:
        Impl& i_;
        bool open_ = false;
    };

    // ---- launching -------------------------------------------------------------------------------------------------------------------------------------------

    template <class... A> void op(const char* kernel, dim3 grid, unsigned block, A... a) { ops.launch(kernel, grid, block, st, a...); }

    // Ends a phase of the profile
    void tick(const char* label) {
        if (!prof) return;
        if (events.size() == marks.size()) events.push_back(std::make_unique<gpu::Event>());
        events[marks.size()]->record(st);
        marks.push_back(label);
    }
    void add_phases() {
        auto& ms = stats->phase_ms;
        for (std::size_t i = 1; i < marks.size(); ++i) {
            auto it = std::find_if(ms.begin(), ms.end(), [&](const auto& p) { return p.first == marks[i]; });
            if (it == ms.end()) it = ms.insert(ms.end(), {marks[i], 0.0});
            it->second += static_cast<double>(events[i]->since(*events[i - 1]));
        }
        marks.clear();
    }

    // By a shader: the scratch memory can belong to the expert cache, where no DMA engine may write
    void copy(void* to, const void* from, std::size_t bytes) {
        op("pf_copy_rows", dim3(static_cast<unsigned>(std::clamp<std::size_t>((bytes + 4095) / 4096, 1, 256))), 256, to, from, static_cast<unsigned long long>((bytes + 15) / 16 * 16), 0ull, 0ull);
    }

    // C [M][w.rows] = A [M][w.cols] w^T. A is BF16 for a BF16 matrix, otherwise F16
    template <class C>
    void product(const Lin& w, const half* A, int lda, int M, C* to, int ldc) {
        const bool small = div_up(M, 128) * div_up(w.rows, 128) < 200;   // too few of the large tiles for the whole GPU
        gemm.launch((kernel_for("pf_gemm_", w) + (small ? "_s" : "")).c_str(), dim3(div_up(w.rows, 128), div_up(M, small ? 64 : 128)), 256, st, A, lda, w.w, M, w.rows, w.cols, to, ldc,
                    std::is_same_v<C, half> ? 1 : 0);
    }

    // ---- the blocks ------------------------------------------------------------------------------------------------------------------------------------------

    // What happens between two blocks: the output of the one goes into the residual H, and its four streams are mixed into the input of the next, a16 and, unless it is null, bf
    void mix(const HcW& w, float* H, int T, half* bf) {
        const bool add = std::exchange(to_add, false);
        if (!add) op("pf_hc_scale", dim3(div_up(4 * T, 8)), 256, H, eps, 4 * T, s.scale[0]);
        maavo_pf::Hyper h{};
        h.H = H;
        h.y = add ? s.y : H;
        h.gates = add ? s.gates[0] : nullptr;
        h.norm = w.norm;
        h.down = static_cast<const std::uint8_t*>(w.down.w);
        h.up = static_cast<const std::uint8_t*>(w.up.w);
        h.scale = s.scale[0];
        h.new_scale = s.scale[1];
        h.new_gates = s.gates[1];
        h.z = s.z;
        h.lo = reinterpret_cast<std::uint16_t*>(s.lo);
        h.a16 = reinterpret_cast<std::uint16_t*>(s.a16);
        h.abf = reinterpret_cast<std::uint16_t*>(bf);
        h.work = tab.hyper;
        h.pitch = static_cast<unsigned long long>(s.cap) * kZ;
        h.T = T;
        h.N = w.down.rows;
        // Measured with 4096 tokens. The card is at its power limit here, and a third workgroup per WGP only makes the others slower
        h.lead = 40;
        h.unit = T <= 256 ? 1 : 4;
        h.workers = std::min(60, div_up(T, 64) * 4 + div_up(T, 128) * 64 / h.unit);
        h.eps = eps;
        gemm.launch(kernel_for(w).c_str(), dim3(h.workers), 256, st, h);
        std::swap(s.scale[0], s.scale[1]);
        std::swap(s.gates[0], s.gates[1]);
        tick("hyper-connections");
    }
    // Adds the output of a block to the residual, at once or in the hyper-connection that comes next
    void add_output(int T, bool mix_follows) {
        to_add = mix_follows;
        if (mix_follows) return;
        op("pf_combine", dim3(T), 256, s.H, s.y, s.gates[0]);
        tick("hyper-connections");
    }

    void ple(const LayerW& L, int T, int pos0, const Input& x) {
        copy(s.gram, x.gram.dev(), static_cast<std::size_t>(T) * kGram * b.engram_row_bytes);
        const int row = static_cast<int>(b.engram_row_bytes);
        const bool quant = L.ple_key.kind == Lin::Quant;   // then the products take F16, otherwise BF16
        auto& p = s.ple;
        if (b.engram_type == kQ4_1) gram_ops->launch("pf_engram_deq_q4_1", dim3(T * 8), 256, st, s.gram, row, p.Eg, p.E16, quant ? 1 : 0);
        else if (quant) gram_ops->launch("pf_engram_deq_f16", dim3(T * 8), 256, st, s.gram, row, p.Eg, p.E16);
        else op("pf_engram_deq", dim3(T * 8), 256, s.gram, row, p.Eg, p.E16);
        product(L.ple_key, p.E16, row16(E), T, p.key, row32(HD));
        product(L.ple_value, p.E16, row16(E), T, p.value, row32(E));
        op("pf_ple_gate", dim3(T * 4), 256, p.key, p.value, s.H, L.ple_nk, L.ple_nq, L.ple_nc, eps, p.G, p.N);
        copy(s.hist, b.state->history(b.state->slot(pos0 - 1)), std::size_t(maavo_pk::kHistSlot) * 4);   // the new one may go to the same place
        op("pf_ple_conv", dim3(HD / 256, T), 256, s.H, p.G, p.N, s.hist, L.ple_conv);
        op("pf_ple_hist", dim3(HD / 256, 9), 256, p.N, s.hist, b.state->history(b.state->slot(pos0 + T - 1)), T);
        if (saved > 0) op("pf_ple_hist", dim3(HD / 256, 9), 256, p.N, s.hist, b.image + StateImage::history(b.state->blocks()), saved);
        tick("ple");
    }

    void gdn(const LayerW& L, int T, int pos0) {
        const int g = L.gdn_index, lead = pos0 & 63, groups = div_up(lead + T, 64);   // of 64 positions
        auto& x = s.gdn;
        product(L.qkvz, s.a16, row16(E), T, x.qkvz, row16(12288));
        product(L.beta_alpha, s.a16, row16(E), T, x.ba, 64);
        tick("gdn in");
        copy(s.conv, b.state->conv(g, b.state->slot(pos0 - 1)), std::size_t(maavo_pk::kCSlot) * 4);
        op("pf_gdn_conv", dim3(8, div_up(T, 8)), 256, x.qkvz, L.conv1d, s.conv, b.state->conv(g, b.state->slot(pos0 + T - 1)), x.u, x.ba, L.dt, L.A, x.beta, x.decay, T, eps);
        if (saved > 0) op("pf_gdn_convstate", dim3(HD / 256), 256, x.qkvz, s.conv, b.image + StateImage::conv(g), saved);
        tick("gdn conv");
        float* const S = b.state->S(g);   // a workgroup reads its rows before it writes them
        op("pf_gdn_prep", dim3(16, groups), 256, x.u, x.beta, x.decay, T, lead, x.kt, x.m, x.p, x.scale, tab.taken);
        op("pf_gdn_scan", dim3(maavo_pf::kScanBlocks), 128, x.u, x.kt, x.m, x.p, x.scale, S, S, x.o, T, lead, groups, saved > 0 ? b.image + g * StateImage::kBlock : nullptr,
           saved > 0 ? (lead + saved - 1) >> 6 : -1, tab.taken, tab.home);
        tick("gdn scan");
        op("pf_gdn_out", dim3(4, div_up(T, 4)), 256, x.o, x.qkvz, L.ssm_norm, eps, T, x.o16);
        product(L.ssm_out, x.o16, row16(4096), T, s.y, row32(E));
        tick("gdn out");
    }

    // Keys and values of the chunk go to the KV cache, and the pooled keys of the blocks of 4 positions that it completes. only: no queries
    void fill_caches(const LayerW& L, int T, int pos0, bool only) {
        const auto& x = s.qsa;
        const int rot = static_cast<int>(cfg.n_rot), first = pos0 / 4, blocks = (pos0 + T) / 4 - first;
        const auto run = [&](const Launcher& P, auto... positions) {
            P.launch("pf_qsa_prep", dim3(23, T), 256, st, x.Q, x.K, x.V, x.Ik, x.Iq, L.q_norm, L.k_norm, L.idx_q_norm, x.Qn, x.IQn, L.Kc, L.Vc, L.idxraw, pos0, b.theta_scale, rot, eps, only ? 1 : 0, L.Ks,
                     L.Vs, b.kv_i8 ? 1 : 0, positions...);
            if (blocks > 0) P.launch("pf_qsa_pool", dim3(blocks), 128, st, L.idxraw, L.pooled, L.idx_k_norm, first, b.theta_scale, rot, eps, positions...);
        };
        if (with_images) run(*image_ops, s.rope, pos0 & ~3);
        else run(ops);
    }

    void qsa(const LayerW& L, int T, int pos0) {
        auto& x = s.qsa;
        product(L.q, s.a16, row16(E), T, x.Q, row32(HD));
        product(L.k, s.a16, row16(E), T, x.K, row32(512));
        product(L.v, s.a16, row16(E), T, x.V, row32(512));
        product(L.idx_k, s.abf, row16(E), T, x.Ik, row32(128));
        product(L.idx_q, s.abf, row16(E), T, x.Iq, row32(512));
        tick("qsa in");
        fill_caches(L, T, pos0, false);
        tick("qsa caches");
        for (int t = 0; t < T; t += s.slice) {   // the blocks that every token attends to
            const int n = std::min(s.slice, T - t), blocks = (pos0 + t + n) / 4;
            if (blocks > kTop) op("pf_qsa_score", dim3(div_up(blocks, 256), div_up(n, 16)), 256, x.IQn + std::size_t(t) * row32(512), L.pooled, x.scores, s.stride, pos0 + t, kTop, n);
            op("pf_qsa_topk", dim3(n), 1024, x.scores, s.stride, pos0 + t, kTop, x.sel + std::size_t(t) * kSel, kSel, x.nsel + t);
        }
        const int pairs = div_up(pos0 + T, 2) - pos0 / 2;   // of the positions 2k and 2k + 1
        op("pf_qsa_union", dim3(pairs), 256, x.sel, kSel, x.nsel, T, pos0, x.ub, kUnion, x.nub);
        tick("qsa select");
        op(b.kv_i8 ? "pf_qsa_attn_i8" : "pf_qsa_attn_f16", dim3(pairs, 2), 256, x.Qn, x.Q, L.Kc, L.Vc, x.ub, kUnion, x.nub, x.O, T, pos0, 1.0f / std::sqrt(static_cast<float>(cfg.head_dim)), L.Ks,
           L.Vs);
        tick("qsa attention");
        product(L.o, x.O, row16(4096), T, s.y, row32(E));
        tick("qsa out");
    }

    // ---- experts ---------------------------------------------------------------------------------------------------------------------------------------------

    // Which experts the cache does not hold in this pass
    void find_away() {
        for (std::size_t il = 0; il < n_away.size(); ++il) {
            std::uint8_t* const list = order.host() + il * kExperts;
            n_away[il] = cache->away(static_cast<int>(il), list);
            away[il] = {};
            for (int i = 0; i < n_away[il]; ++i) away[il].bits[list[i] >> 5] |= 1u << (list[i] & 31);
        }
    }
    unsigned long long* where(int il) const { return tab.where + (il & 1) * kExperts * 3; }

    // Starts the feed for a layer. Its half of the staging memory is free as soon as the layer two in front of it is done
    void feed(int il) {
        const std::size_t l = static_cast<std::size_t>(il);
        if (il >= n_layer || n_away[l] == 0) return;
        const auto& [store, g] = b.stores[l];
        maavo_pf::Feed f{};
        f.store = store;
        f.stage = s.stage[il & 1];
        f.order = order.dev() + l * kExperts;
        f.known = tab.known + l;
        f.pairs = tab.pairs + l * kExperts;
        f.where = where(il);
        f.place = tab.place + l * kExperts;
        f.home = tab.home;
        f.stride = g.stride;
        for (int k = 0; k < 3; ++k) f.off[k] = static_cast<unsigned>(g.off[k]);
        f.bytes = static_cast<unsigned>(g.off[2] + g.len[2]);
        f.epoch = epoch;
        f.n = n_away[l];
        f.cap = std::min(kExperts, static_cast<int>(stage_room / g.stride));
        if (stage_limit >= 0) f.cap = std::min(f.cap, stage_limit);
        used[il & 1].hold(feed_st);
        ops.launch("pf_feed", dim3(1), 288, feed_st, f);
        fed[il & 1].record(feed_st);
        if (std::exchange(fail_feed, false)) throw std::runtime_error("injected failure behind the launch of a feed");
    }

    void moe(const LayerW& L, int il, int T) {
        const std::size_t l = static_cast<std::size_t>(il);
        auto& x = s.moe;
        const int pairs = 8 * T, nb = div_up(pairs, 1024), gone = n_away[l];
        int* const ids = s.ids + l * static_cast<std::size_t>(s.cap) * 8;
        gemm.launch("pf_gemm_router", dim3(kExperts / 128, div_up(T, 64)), 256, st, s.a16, row16(E), L.router.w, T, kExperts, E, x.logits, kExperts, 0);
        op("pf_route", dim3(div_up(T, 8)), 256, x.logits, L.shexp_gate, s.a16, T, ids, x.wts, x.gate);
        tick("router");
        op("pf_sort_count", dim3(nb), 256, ids, pairs, x.hist);
        op("pf_moe_plan", dim3(1), 256, x.hist, nb, away[l], L.experts, cache ? b.ranges + il : nullptr, il, tab.pairs + l * kExperts, x.first, x.tiles, x.ranges, where(il), tab.bad, tab.known + l, epoch);
        op("pf_sort_scatter", dim3(nb), 256, ids, pairs, x.first, x.pair_tok, x.slot);
        tick("routes");

        // What needs no expert from the feed comes first
        const ExpertTypes type = types_of(L.moe_kind);
        const std::string gu = std::string("pf_moe_gu_") + type.gate_up, dn = std::string("pf_moe_dn_") + type.down;
        const int split = passes(T), nc = E / split;
        const int most_here = std::min(pairs, pairs / 128 + kExperts - gone), most_away = std::min(pairs, pairs / 128 + gone), most = std::min(pairs, pairs / 128 + kExperts);   // tiles
        const auto gate_up = [&](const TileRange* r, int tiles) { gemm.launch(gu.c_str(), dim3(tiles, FF / 64), 256, st, s.a16, x.pair_tok, x.tiles, r, where(il), x.h); };
        const auto down = [&](const TileRange* r, int tiles, int c0) { gemm.launch(dn.c_str(), dim3(tiles, nc / 128), 256, st, x.h, x.tiles, r, where(il), x.y, c0, nc); };
        if (most_here > 0) {
            gate_up(&x.ranges->here, most_here);
            if (split == 1) down(&x.ranges->here, most_here, 0);
        }
        tick("experts");
        gemm.launch(kernel_for("pf_shared_gu_", L.sh_gate).c_str(), dim3(div_up(T, 128), FF / 64), 256, st, s.a16, L.sh_gate.w, L.sh_up.w, T, x.sh);
        product(L.sh_down, x.sh, row16(FF), T, x.shared, row32(E));
        tick("shared expert");
        if (gone > 0) {
            fed[il & 1].hold(st);
            tick("wait for experts");
            gate_up(&x.ranges->away, most_away);
            if (split == 1) down(&x.ranges->away, most_away, 0);
        }
        for (int c0 = 0; c0 < E; c0 += nc) {
            if (split > 1) down(&x.ranges->all, most, c0);
            op("pf_moe_combine", dim3(T), 256, x.y, x.slot, x.wts, x.shared, x.gate, s.y, c0, nc);
        }
        tick("experts");
        if (!cache) return;
        used[il & 1].record(st);
        feed(il + 2);
    }

    void layer(int il, int T, int pos0, const Input& x) {
        const LayerW& L = layers[static_cast<std::size_t>(il)];
        if (L.has_ple) ple(L, T, pos0, x);
        mix(L.hc_attn, s.H, T, L.gdn ? nullptr : s.abf);   // the BF16 copy is for the indexer
        if (L.gdn) gdn(L, T, pos0);
        else qsa(L, T, pos0);
        add_output(T, true);
        mix(L.hc_ffn, s.H, T, nullptr);
        moe(L, il, T);
        const LayerW* next = il + 1 < n_layer ? &L + 1 : nullptr;
        add_output(T, next && !next->has_ple && !tap);
        if (tap) {
            std::vector<float> h(static_cast<std::size_t>(T) * kToken);
            MAAVO_HIP(hipStreamSynchronize(st));
            MAAVO_HIP(hipMemcpy(h.data(), s.H, h.size() * 4, hipMemcpyDeviceToHost));
            for (std::size_t i = 0; i < static_cast<std::size_t>(T) * 4; ++i) std::memmove(&h[i * E], &h[i / 4 * kToken + i % 4 * kStream], E * 4);
            tap(il, T, pos0, h.data());
        }
    }

    // The KV cache of the MTP block. Its input at a position is made of the embedding there and the hidden state behind the position in front of it. Overwrites the residual
    void fill_mtp(int T, int pos0) {
        const LayerW& L = layers.back();
        const auto keep = [&](void* to, int tokens) {   // the hidden state behind so many tokens of the chunk
            op("pf_copy_rows", dim3(2, 4), 256, to, s.H + std::size_t(tokens - 1) * kToken, E * 4ull, E * 4ull, kStream * 4ull);
        };
        op("pf_mtp_prep", dim3(T), 256, s.emb, s.H, b.mtp_hprev, b.mtp_enorm, b.mtp_hnorm, eps, s.mtp.X, T);
        if (saved > 0) keep(b.image + StateImage::size(b.state->blocks()), saved);
        keep(b.mtp_hprev, T);
        for (int i = 0; i < 4; ++i) product(b.mtp_eh, s.mtp.X + std::size_t(i) * T * row16(2 * E), row16(2 * E), T, s.H + i * kStream, kToken);
        to_add = false;
        mix(L.hc_attn, s.H, T, s.abf);
        product(L.k, s.a16, row16(E), T, s.qsa.K, row32(512));
        product(L.v, s.a16, row16(E), T, s.qsa.V, row32(512));
        product(L.idx_k, s.abf, row16(E), T, s.qsa.Ik, row32(128));
        fill_caches(L, T, pos0, true);
        tick("mtp");
    }

    // ---- input and output ------------------------------------------------------------------------------------------------------------------------------------

    std::int32_t token(int pos) const { return pos < 0 ? -1 : pos >= call->pos0 ? call->tokens[pos - call->pos0] : (*call->history)[static_cast<std::size_t>(pos)]; }

    const ImageSpan* image_at(int pos) const {
        if (call->images)
            for (const ImageSpan& x : call->images->spans)
                if (pos >= x.first && pos < x.end()) return &x;
        return nullptr;
    }
    const float* image_row(int pos) const {
        const ImageSpan* x = image_at(pos);
        const auto rows = x ? call->images->rows.at(static_cast<std::size_t>(x - call->images->spans.data())) : nullptr;
        if (!rows) throw std::runtime_error("prefill: no image rows for position " + std::to_string(pos));
        return rows->data() + static_cast<std::size_t>(pos - x->first) * E;
    }

    void gather_embeddings(const Input& x, int pos0, int n) {
        pool.parallel_for(n, 64, [&](std::int64_t i, std::int64_t to, int) {
            for (; i < to; ++i) {
                const int pos = pos0 + static_cast<int>(i);
                float* const out = x.emb.host<float>() + i * E;
                if (const std::int32_t id = token(pos); id >= 0) b.embd_deq(b.tok_embd + static_cast<std::size_t>(id) * b.embd_row_bytes, out, E);
                else std::memcpy(out, image_row(pos), E * 4);
            }
        });
    }
    // The table is a mapped file of many GB and hashes choose the rows, so every row that is not in the page cache is a read of its own. The reads for 16 tokens start together
    void gather_engrams(const Input& x, int pos0, int n) {
        constexpr int kTokens = 16;
        const std::size_t len = b.engram_row_bytes;
        const platform::FaultCounts before = platform::process_faults();
        pool.parallel_for(n, kTokens, [&](std::int64_t i, std::int64_t to, int) {
            std::array<const void*, kTokens * kGram> from{};
            int k = 0;
            for (std::int64_t j = i; j < to; ++j) {
                const int pos = pos0 + static_cast<int>(j);
                std::int64_t rows[kGram];
                cpu::ref::ple_rows(cfg, token(pos), token(pos - 1), token(pos - 2), rows);
                for (const std::int64_t r : rows) {
                    if (r < 0 || static_cast<std::uint64_t>(r) >= b.engram_rows) throw std::runtime_error("prefill: engram row out of range");
                    from[static_cast<std::size_t>(k++)] = b.engram + static_cast<std::size_t>(r) * len;
                }
            }
            if (b.engram_map) platform::prefetch_mapped(*b.engram_map, from.data(), k, len);
            std::uint8_t* out = x.gram.host() + static_cast<std::size_t>(i) * kGram * len;
            for (int j = 0; j < k; ++j, out += len) std::memcpy(out, from[static_cast<std::size_t>(j)], len);
        });
        const platform::FaultCounts after = platform::process_faults();
        if (before.ok && after.ok) stats->major_faults += after.major - before.major;
    }

    // Rotary positions (t, h, w) for a chunk with an image in it or in front of it, from the first member of its first pooled block on
    void place_images(int T, int pos0) {
        with_images = call->images && !call->images->spans.empty() && call->images->spans.front().first < pos0 + T;
        if (!with_images) return;
        if (!image_ops) {
            image_ops.emplace("prefill_image");
            gpu::kv_guard_set_limit(image_ops->module(), kv_limit);
            rope.ensure((static_cast<std::size_t>(chunk) + 4) * 3 * sizeof(int));
        }
        int* out = rope.host<int>();
        for (int r = pos0 & ~3; r < pos0 + T; ++r) {
            const RopePos p = rope_position(call->images->spans, r);
            for (const int v : {p.t, p.h, p.w}) *out++ = v;
        }
        copy(s.rope, rope.dev(), static_cast<std::size_t>(out - rope.host<int>()) * sizeof(int));
    }

    // Logits and greedy tokens behind n rows of the residual
    void head(int row, int n) {
        to_add = false;
        mix(b.head_hc, s.H + static_cast<std::size_t>(row) * kToken, n, nullptr);
        product(b.output, s.a16, row16(E), n, s.head.logits, n_vocab);
        op("pf_argmax_rows", dim3(n), 1024, s.head.logits, n_vocab, s.head.tok);
        tick("head");
    }
    // The logits that the call wants of this chunk. The greedy token behind the last position of the call will be in `tok` when the stream has come so far
    void output(int T, int pos0, bool last) {
        Timer timer(stats->head_ms);
        const PrefillLogits* w = call->want;
        const int hi = w ? std::min(w->hi, pos0 + T) : 0;
        int row = -1;   // of s.head.tok, for the last position
        for (int p = w ? std::max(w->lo, pos0) : 0; p < hi; p += s.head_rows) {
            const int n = std::min(s.head_rows, hi - p);
            head(p - pos0, n);
            const std::size_t bytes = static_cast<std::size_t>(n) * cfg.n_vocab * sizeof(float);
            logits.ensure(bytes);
            MAAVO_HIP(hipMemcpyAsync(logits.host(), s.head.logits, bytes, hipMemcpyDeviceToHost, st));
            MAAVO_HIP(hipStreamSynchronize(st));
            for (int i = 0; i < n; ++i) w->fn(p + i, logits.host<float>() + static_cast<std::size_t>(i) * cfg.n_vocab);
            if (p + n == pos0 + T) row = n - 1;
        }
        if (!last || !call->argmax_last) return;
        if (row < 0) { head(T - 1, 1); row = 0; }
        MAAVO_HIP(hipMemcpyAsync(tok.host(), s.head.tok + row, sizeof(std::int32_t), hipMemcpyDeviceToHost, st));
    }

    // Sends the routes of the last tokens of the call to the host
    void send_routes(int T, int pos0) {
        const int first = end - kLearn, from = std::max(pos0, first);
        if (from >= pos0 + T) return;
        constexpr unsigned long long kToken = 8 * sizeof(int);
        op("pf_copy_rows", dim3(1, n_layer), 256, routes.dev<int>() + (from - first) * 8, s.ids + (from - pos0) * 8, (pos0 + T - from) * kToken, kLearn * kToken, s.cap * kToken);
    }
    // Ends the cache's pass. It learns from the last tokens of the call
    void end_pass(ExpertCache::PassGuard& pass, bool last) {
        if (!last) { pass.end(); return; }
        const int n = std::min(call->n, kLearn);
        std::vector<int> ids;
        ids.reserve(static_cast<std::size_t>(n) * cfg.n_layer * 8);
        for (int t = kLearn - n; t < kLearn; ++t)
            for (int il = 0; il < n_layer; ++il) {
                const int* r = routes.host<int>() + (il * kLearn + t) * 8;
                ids.insert(ids.end(), r, r + 8);
            }
        pass.end({ids.data(), n, 0, n_layer, n_layer});
    }
    // What the kernels say about the experts of the chunk
    void read_tables() {
        if (const unsigned* bad = seen.bad; bad[0] != 0) {
            static constexpr const char* kWhat[4] = {"gate pointer", "up pointer", "down pointer", "pointers contradict the cache"};
            cache->device_errors(bad[0], "last: block " + std::to_string(bad[1]) + " expert " + std::to_string(bad[2]) + " " + kWhat[bad[3] & 3] + " (batched prefill)");
        }
        for (std::size_t il = 0; il < n_away.size(); ++il)
            for (int i = 0; i < n_away[il]; ++i) {
                const std::size_t e = il * kExperts + order.host()[il * kExperts + static_cast<std::size_t>(i)];
                stats->experts_copied += seen.place[e] >= 0;
                stats->experts_missing += seen.pairs[e] > 0;
                stats->experts_direct += seen.pairs[e] > 0 && seen.place[e] < 0;
            }
    }

    // ---- a run -----------------------------------------------------------------------------------------------------------------------------------------------

    // The k-th chunk of the call. next: tokens of the one behind it, 0: it is the last
    void run_chunk(int k, int pos0, int T, int next) {
        const Input &x = in[k & 1], &ahead = in[~k & 1];
        if (k == 0) { Timer t(stats->prep_ms); gather_embeddings(x, pos0, T); }   // the later chunks are gathered during the one in front of them
        ExpertCache::PassGuard pass(cache, st);
        ++epoch;
        tick("");
        const double prep = stats->prep_ms;
        {
            Timer t(stats->enqueue_ms);
            if (cache) {
                find_away();
                feed(0);
                feed(1);
            }
            place_images(T, pos0);
            op("pf_embed", dim3(T), 256, x.emb.dev<float>(), s.H, b.mtp_hprev ? s.emb : nullptr);
            to_add = false;
            tick("input");
            for (int il = 0; il < n_layer; ++il) {
                if (k == 0 && layers[static_cast<std::size_t>(il)].has_ple) { Timer g(stats->prep_ms); gather_engrams(x, pos0, T); }   // while the GPU works on the layers in front of it
                layer(il, T, pos0, x);
            }
        }
        stats->enqueue_ms -= stats->prep_ms - prep;
        output(T, pos0, next == 0);
        if (b.mtp_hprev) fill_mtp(T, pos0);
        if (cache) {
            send_routes(T, pos0);
            MAAVO_HIP(hipMemcpyAsync(h_tables.host(), d_tables.data(), tab.to_host, hipMemcpyDeviceToHost, st));
        }
        tick("end");
        if (next > 0) {
            gather_embeddings(ahead, pos0 + T, next);
            gather_engrams(ahead, pos0 + T, next);
        }
        {
            Timer t(stats->sync_ms);
            MAAVO_HIP(hipStreamSynchronize(st));
            if (feed_st) MAAVO_HIP(hipStreamSynchronize(feed_st));
        }
        add_phases();
        if (cache) read_tables();
        end_pass(pass, cache && next == 0);
        if (next == 0 && call->argmax_last) *call->argmax_last = *tok.host<std::int32_t>();
    }

    void check(const PrefillCall& c) const {
        if (c.n < 1) throw std::runtime_error("prefill: no tokens");
        if (c.pos0 + c.n > b.max_ctx) throw std::runtime_error("prefill: positions up to " + std::to_string(c.pos0 + c.n - 1) + " exceed max_ctx " + std::to_string(b.max_ctx));
        if (c.run_start > c.pos0 || c.run_end < c.pos0 + c.n || c.history->size() < static_cast<std::size_t>(c.pos0)) throw std::logic_error("prefill: the call does not fit its run or the sequence");
        if (!b.stores.empty() && !cache) throw std::logic_error("prefill: no expert cache");
        if (b.state->behind(c.pos0) != 0) throw std::logic_error("prefill: the recurrent state does not stand in front of position " + std::to_string(c.pos0));
        for (int i = 0; i < c.n; ++i) {
            const int pos = c.pos0 + i;
            const ImageSpan* x = image_at(pos);
            if (x ? c.tokens[i] != image_token_id(x->hash, pos - x->first) : c.tokens[i] < 0 || c.tokens[i] >= n_vocab)
                throw std::runtime_error("prefill: token id " + std::to_string(c.tokens[i]) + " at position " + std::to_string(pos) +
                                         (x ? " is not the image token that belongs there" : " is outside the vocabulary"));
        }
    }

    void run(const PrefillCall& c, PrefillStats& out) {
        out = {};
        Timer total(out.ms);
        call = &c;
        stats = &out;
        end = c.pos0 + c.n;
        check(c);
        c.history->resize(static_cast<std::size_t>(c.pos0));
        marks.clear();
        const std::uint64_t launched = launches();
        const PrefillCuts cuts(c.run_start, chunk);
        const auto cut = [&](int pos) { return std::min(end, cuts.next(pos)); };

        Shape z;
        z.blocks = end / 4;
        int longest = 0;
        for (int p = c.pos0; p < end; p = cut(p)) {
            longest = std::max(longest, cut(p) - p);
            z.cap = std::max(z.cap, div_up((p & 63) + cut(p) - p, 64) * 64);
        }
        z.stage = stage_room = stage_bytes(longest);
        const bool encode = c.images && c.images->encode;
        const std::size_t most = size_of(largest());
        out.scratch_bytes = encode ? most : size_of(z);
        std::optional<Loan> loan;
        if (cache) loan.emplace(*this, out.scratch_bytes);
        std::uint8_t* const memory = loan ? loan->memory : own.as<std::uint8_t>();
        if (encode) {   // in the same memory
            MAAVO_HIP(hipStreamSynchronize(st));
            out.cancelled = !c.images->encode(*c.images, memory, most);
        }
        lay_out(s, memory, z);
        for (int k = 0, p = c.pos0; p < end && !out.cancelled; ++k) {
            const int q = cut(p);
            // The state can be saved behind a multiple of 64 only. If the run ends elsewhere, its last chunk saves the state behind the last such position on the way
            saved = hook && q == c.run_end && (q & 63) != 0 && (q & ~63) > p ? (q & ~63) - p : 0;
            b.state->lose();   // until the chunk is complete
            run_chunk(k, p, q - p, q < end ? cut(q) - q : 0);
            b.state->rebase(q);
            c.history->insert(c.history->end(), c.tokens + (p - c.pos0), c.tokens + (q - c.pos0));
            ++out.chunks;
            out.tokens_done = q - c.pos0;
            if (progress) progress(q);
            if (hook) {
                Timer t(out.hook_ms);
                if (saved > 0) hook(q & ~63, true);
                if (q < end) hook(q, false);   // the end of the call is the caller's
            }
            p = q;
            out.cancelled = p < end && cancel && cancel();
        }
        if (loan) loan->give_back();
        out.launches = launches() - launched;
    }
    std::uint64_t launches() const { return ops.launches + gemm.launches + (gram_ops ? gram_ops->launches : 0) + (image_ops ? image_ops->launches : 0); }
};

Prefiller::Prefiller(PrefillBinding b, int chunk, bool profile) : p_(std::make_unique<Impl>(std::move(b), chunk, profile)) {}
Prefiller::~Prefiller() = default;
std::size_t Prefiller::memory() const { return p_->size_of(p_->largest()); }
void Prefiller::bind_cache(ExpertCache* c) { p_->cache = c; }
void Prefiller::run(const PrefillCall& call, PrefillStats& st) { p_->run(call, st); }
void Prefiller::set_cancel(std::function<bool()> f) { p_->cancel = std::move(f); }
bool Prefiller::cancelled() const { return p_->cancel && p_->cancel(); }
void Prefiller::set_progress(std::function<void(int)> f) { p_->progress = std::move(f); }
void Prefiller::set_chunk_hook(std::function<void(int, bool)> f) {
    if (!p_->b.image) throw std::logic_error("prefill: a chunk hook needs memory for the state inside a chunk");
    p_->hook = std::move(f);
}
void Prefiller::set_tap(std::function<void(int, int, int, const float*)> f) { p_->tap = std::move(f); }
void Prefiller::debug_limit_staging(int experts) { p_->stage_limit = experts; }
void Prefiller::debug_fail_feed() { p_->fail_feed = true; }
void Prefiller::kv_guard_set_limit(int positions) {
    p_->kv_limit = positions;
    gpu::kv_guard_set_limit(p_->ops.module(), positions);
    if (p_->image_ops) gpu::kv_guard_set_limit(p_->image_ops->module(), positions);
}
gpu::KvGuardHit Prefiller::kv_guard_take() {
    const gpu::KvGuardHit h = gpu::kv_guard_take(p_->ops.module());
    return h.count || !p_->image_ops ? h : gpu::kv_guard_take(p_->image_ops->module());
}

} // namespace maavo::engine
