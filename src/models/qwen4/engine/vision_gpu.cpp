#include "models/qwen4/engine/vision_gpu.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <map>
#include <stdexcept>

#include <emmintrin.h>

#include "cpu/ref/ops.h"
#include "gpu/device.h"
#include "gpu/prefill_launch.h"

namespace maavo::engine {

namespace ref = cpu::ref;

namespace {

typedef std::uint16_t half;   // F16 bits; kernels take pointers, so only the size matters here

constexpr std::uint32_t kF16 = 1, kBF16 = 30;   // ggml type ids
constexpr int kHeadDim = 72;                    // fixed in vision_ops.hip
constexpr std::size_t kCopyBlocks = 8;          // workgroups of a weight copy: enough for the full PCIe rate; more only slow down the products beside it
constexpr std::size_t kAlign = 256;
constexpr std::size_t kTail = 256;              // the matrix kernels may read up to 96 bytes past a matrix

std::size_t up(std::size_t n, std::size_t a = kAlign) { return (n + a - 1) / a * a; }
double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// memcpy with non-temporal stores: the caches need not fetch the destination first. dst 16-byte aligned.
void copy_nt(std::uint8_t* dst, const std::uint8_t* src, std::size_t n) {
    std::size_t i = 0;
    for (; i + 64 <= n; i += 64)
        for (std::size_t j = 0; j < 64; j += 16) _mm_stream_si128(reinterpret_cast<__m128i*>(dst + i + j), _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + j)));
    _mm_sfence();
    std::memcpy(dst + i, src + i, n - i);
}

// Pinned host memory with its device-visible address.
struct Pinned {
    std::uint8_t *host = nullptr, *dev = nullptr;
    std::size_t bytes = 0;
    ~Pinned() { release(); }
    void release() { if (host) (void)hipHostFree(host); host = dev = nullptr; bytes = 0; }
    void ensure(std::size_t n) {
        if (n <= bytes) return;
        release();
        void *h = nullptr, *d = nullptr;
        MAAVO_HIP(hipHostMalloc(&h, n, hipHostMallocDefault));
        host = static_cast<std::uint8_t*>(h);
        MAAVO_HIP(hipHostGetDevicePointer(&d, h, 0));
        dev = static_cast<std::uint8_t*>(d);
        bytes = n;
    }
};

// The weights that one step of the encoder needs, as they lie in a weight buffer: F32 tensors first, then the 16-bit matrices (F16 on the device).
struct Part {
    const std::uint8_t *src = nullptr, *add = nullptr;   // src null: only reserves the place; add: a second F32 tensor to add (the two patch kernels)
    std::size_t bytes = 0, off = 0;
};
struct Stage {
    std::vector<Part> parts;
    std::size_t f32_bytes = 0, bytes = 0;   // [0, f32_bytes) F32, [f32_bytes, bytes) matrices

    std::size_t add(const std::uint8_t* src, std::size_t n, const std::uint8_t* second = nullptr) {
        const std::size_t off = bytes;
        parts.push_back({src, second, n, off});
        bytes = up(off + n);
        return off;
    }
    void end_f32() { f32_bytes = bytes; }
};

struct BlockOffsets { std::size_t ln1w, ln1b, ln2w, ln2b, qkvb, outb, upb, downb, qkv, out, up, down; };

// Places inside the caller's block. The scratch area is used in turn for the pixels, q k v, the FFN and the merger.
struct Layout {
    std::size_t slot[2], h, x16, scratch, meta, total;
};

} // namespace

struct VisionGpu::Plan {
    ref::VisionConfig c;
    VisionGpuOptions opt;
    bool bf16 = false;
    int E = 0, FF = 0, P = 0, M4 = 0, split = 0;   // M4 = 4 E: width of the merger; split: rows of mm.0 in the first half
    std::vector<Stage> stages;                     // embedding, blocks, mm.0 (two halves), mm.2
    BlockOffsets bo{};
    std::size_t e_w = 0, e_b = 0, e_table = 0, pn_w = 0, pn_b = 0, m_bias = 0, m_w = 0;   // offsets in the embedding and merger stages
    std::size_t slot_bytes = 0;

    // ------------------------------------------------------------------------------------------------------------------ weights
    void bind(const gguf::GgufFile& f) {
        auto tensor = [&](const std::string& n) -> const gguf::TensorInfo& {
            const gguf::TensorInfo* t = f.find_tensor(n);
            if (!t || !t->data) throw std::runtime_error("tensor " + n + " is missing");
            return *t;
        };
        bool first = true;
        auto matrix = [&](const std::string& n) -> const gguf::TensorInfo& {
            const gguf::TensorInfo& t = tensor(n);
            if (t.type_id != kBF16 && t.type_id != kF16) throw std::runtime_error("tensor " + n + ": unsupported type " + quant::type_name(t.type_id) + " (the GPU encoder needs BF16 or F16)");
            if (!first && bf16 != (t.type_id == kBF16)) throw std::runtime_error("unsupported: the file mixes BF16 and F16 matrices (tensor " + n + ")");
            first = false;
            bf16 = t.type_id == kBF16;
            return t;
        };
        auto put = [](Stage& s, const gguf::TensorInfo& t) { return s.add(t.data, static_cast<std::size_t>(t.n_bytes)); };
        {
            Stage s;
            const auto &w0 = tensor("v.patch_embd.weight"), &w1 = tensor("v.patch_embd.weight.1");
            e_w = s.add(w0.data, static_cast<std::size_t>(w0.n_bytes), w1.data);
            e_b = put(s, tensor("v.patch_embd.bias"));
            e_table = put(s, tensor("v.position_embd.weight"));
            s.end_f32();
            stages.push_back(s);
        }
        for (int il = 0; il < c.n_layer; ++il) {
            const std::string b = "v.blk." + std::to_string(il) + ".";
            Stage s;
            bo.ln1w = put(s, tensor(b + "ln1.weight"));  bo.ln1b = put(s, tensor(b + "ln1.bias"));
            bo.ln2w = put(s, tensor(b + "ln2.weight"));  bo.ln2b = put(s, tensor(b + "ln2.bias"));
            bo.qkvb = put(s, tensor(b + "attn_qkv.bias"));  bo.outb = put(s, tensor(b + "attn_out.bias"));
            bo.upb = put(s, tensor(b + "ffn_up.bias"));  bo.downb = put(s, tensor(b + "ffn_down.bias"));
            s.end_f32();
            bo.qkv = put(s, matrix(b + "attn_qkv.weight"));  bo.out = put(s, matrix(b + "attn_out.weight"));
            bo.up = put(s, matrix(b + "ffn_up.weight"));  bo.down = put(s, matrix(b + "ffn_down.weight"));
            stages.push_back(s);
        }
        // mm.0 is larger than a block: two stages of about half its rows, so that the two weight buffers stay the size of a block
        split = static_cast<int>(up(static_cast<std::size_t>(M4 / 2), 128));
        const std::size_t row = static_cast<std::size_t>(M4) * 2;
        const auto &w = matrix("mm.0.weight"), &w2 = matrix("mm.2.weight");
        for (int half_no = 0; half_no < 2; ++half_no) {
            Stage s;
            if (half_no == 0) { pn_w = put(s, tensor("v.post_ln.weight")); pn_b = put(s, tensor("v.post_ln.bias")); }
            else { s.add(nullptr, up(static_cast<std::size_t>(E) * 4)); s.add(nullptr, up(static_cast<std::size_t>(E) * 4)); }   // the same offsets in both halves
            m_bias = put(s, tensor("mm.0.bias"));
            s.end_f32();
            m_w = half_no == 0 ? s.add(w.data, row * static_cast<std::size_t>(split)) : s.add(w.data + row * static_cast<std::size_t>(split), row * static_cast<std::size_t>(M4 - split));
            stages.push_back(s);
        }
        Stage s;
        const std::size_t b0 = put(s, tensor("mm.2.bias"));
        s.end_f32();
        if (b0 != 0) throw std::logic_error("vision: mm.2 layout");
        put(s, w2);   // at f32_bytes
        stages.push_back(s);
        for (const Stage& x : stages) slot_bytes = std::max(slot_bytes, x.bytes + kTail);
        slot_bytes = up(slot_bytes);
    }

    Layout layout(int T) const {
        const std::size_t N = static_cast<std::size_t>(T) * 4, N16 = up(N, 16), e = static_cast<std::size_t>(E);
        Layout l;
        std::size_t p = 0;
        auto take = [&](std::size_t n) { const std::size_t o = p; p = up(p + n); return o; };
        l.slot[0] = take(slot_bytes);
        l.slot[1] = take(slot_bytes);
        l.h = take(N * e * 4);
        l.x16 = take(N * e * 2 + kTail);
        const std::size_t attn = 3 * up(N16 * e * 2), ffn = N * static_cast<std::size_t>(FF) * 2;
        const std::size_t patches = 2 * up(N * static_cast<std::size_t>(3 * P * P) * 4);
        const std::size_t merger = up(N * e * 2 + kTail) + static_cast<std::size_t>(T) * static_cast<std::size_t>(c.n_out) * 4;
        l.scratch = take(std::max({attn, ffn, patches, merger}) + kTail);
        l.meta = take(meta_bytes(T, 2 * T, 2));   // the longest grid: 1 x T tokens
        l.total = p;
        return l;
    }
    // Per image: patch positions, interpolation taps of both axes, rotary table. a, b: the longer and shorter side in patches.
    static std::size_t meta_bytes(int T, int a, int b) {
        return up(static_cast<std::size_t>(T) * 4 * 8) + 2 * up(static_cast<std::size_t>(std::max(a, b)) * sizeof(ref::PosTap)) + up(static_cast<std::size_t>(std::max(a, b)) * (kHeadDim / 4) * 8);
    }
};

struct VisionGpu::Impl : VisionGpu::Plan {
    ref::ThreadPool pool;
    gpu::PfLauncher ops{"vision_ops"}, gemm{"prefill_gemm"};
    hipStream_t st = nullptr, cs = nullptr;        // compute, weight copies
    gpu::Event copied[2], used[2];
    Pinned stage_mem, io;
    std::vector<std::unique_ptr<gpu::Event>> events;
    std::vector<std::pair<const char*, std::size_t>> marks;   // label, index of its start event

    explicit Impl(const Plan& p) : Plan(p), pool(std::max(1, p.opt.copy_threads)) {
        MAAVO_HIP(hipStreamCreateWithFlags(&st, hipStreamNonBlocking));
        int lo = 0, hi = 0;
        MAAVO_HIP(hipDeviceGetStreamPriorityRange(&lo, &hi));
        MAAVO_HIP(hipStreamCreateWithPriority(&cs, hipStreamNonBlocking, lo));
    }
    ~Impl() {
        for (hipStream_t s : {st, cs})
            if (s) { (void)hipStreamSynchronize(s); (void)hipStreamDestroy(s); }
    }

    // ------------------------------------------------------------------------------------------------------------------ launches
    template <class... A>
    void launch(const gpu::PfLauncher& L, const char* label, const char* kernel, dim3 grid, hipStream_t s, A... a) {
        if (opt.profile) { marks.push_back({label, next_event}); event().record(s); }
        L.launch(kernel, grid, 256, s, a...);
        if (opt.profile) event().record(s);
    }
    std::size_t next_event = 0;
    gpu::Event& event() {
        if (next_event == events.size()) events.push_back(std::make_unique<gpu::Event>());
        return *events[next_event++];
    }
    void copy(const char* label, const char* kernel, void* dst, const void* src, std::size_t n, hipStream_t s) {
        launch(ops, label, kernel, dim3(static_cast<unsigned>(std::clamp<std::size_t>((n + 4095) / 4096, 1, s == cs ? kCopyBlocks : 64))), s, dst, src, static_cast<unsigned long long>((n + 15) / 16));
    }
    static dim3 tiles(int m, int n) { return dim3(static_cast<unsigned>((m + 127) / 128), static_cast<unsigned>((n + 127) / 128)); }
    template <class Out>
    void product(const char* label, const char* kernel, const half* A, int lda, const std::uint8_t* slot, std::size_t w, std::size_t bias, int M, int N, int K, Out* C, int ldc) {
        launch(ops, label, kernel, tiles(M, N), st, A, lda, reinterpret_cast<const half*>(slot + w), reinterpret_cast<const float*>(slot + bias), M, N, K, C, ldc);
    }

    // Copies the weights of a stage from the file mapping into a staging buffer (host).
    void fill(const Stage& s, std::uint8_t* dst) {
        for (const Part& p : s.parts) {
            if (!p.src) continue;
            pool.parallel_for(static_cast<std::int64_t>(p.bytes), 1 << 20, [&](std::int64_t b, std::int64_t e, int) {
                if (!p.add) { copy_nt(dst + p.off + b, p.src + b, static_cast<std::size_t>(e - b)); return; }
                const float *x = reinterpret_cast<const float*>(p.src), *y = reinterpret_cast<const float*>(p.add);
                float* o = reinterpret_cast<float*>(dst + p.off);
                for (std::int64_t i = b / 4; i < e / 4; ++i) o[i] = x[i] + y[i];
            });
        }
    }

    // ------------------------------------------------------------------------------------------------------------------ encode
    void run(const ref::PreprocessedImage& img, std::uint8_t* mem, VisionGpuStats& s, const Tap& tap);
};

VisionGpu::VisionGpu() = default;
VisionGpu::~VisionGpu() = default;
const ref::VisionConfig& VisionGpu::config() const { return plan_->c; }

std::unique_ptr<VisionGpu> VisionGpu::open(const gguf::GgufFile& f, const VisionGpuOptions& opt, std::string& error) {
    const auto cpu = ref::VisionEncoder::open(f, {}, error);   // checks every key, tensor name, shape and type
    if (!cpu) return nullptr;
    try {
        std::unique_ptr<VisionGpu> v(new VisionGpu());
        v->plan_ = std::make_unique<Plan>();
        Plan& I = *v->plan_;
        I.opt = opt;
        I.c = cpu->config();
        I.E = I.c.n_embd; I.FF = I.c.n_ff; I.P = I.c.patch; I.M4 = 4 * I.E;
        auto need = [](bool ok, const std::string& what) { if (!ok) throw std::runtime_error("unsupported by the GPU encoder: " + what); };
        need(I.c.head_dim() == kHeadDim, "head size " + std::to_string(I.c.head_dim()));
        need(I.c.merge == 2, "merge size " + std::to_string(I.c.merge));
        need(I.E <= 1152 && I.E % 64 == 0, "width " + std::to_string(I.E));
        need(I.FF % 16 == 0, "FFN width " + std::to_string(I.FF));
        need(3 * I.P * I.P % 32 == 0, "patch size " + std::to_string(I.P));
        I.bind(f);
        return v;
    } catch (const std::exception& e) {
        error = e.what();
        return nullptr;
    }
}

std::size_t VisionGpu::required_bytes(int n_tokens) const {
    if (n_tokens <= 0) throw std::runtime_error("vision: token count " + std::to_string(n_tokens) + " is not positive");
    return plan_->layout(n_tokens).total;
}

void VisionGpu::Impl::run(const ref::PreprocessedImage& img, std::uint8_t* mem, VisionGpuStats& s, const Tap& tap) {
    const int T = img.n_tokens(), N = 4 * T, N16 = static_cast<int>(up(static_cast<std::size_t>(N), 16)), gw = img.grid_w * 2, gh = img.grid_h * 2;
    const int pd = 3 * P * P, H = c.n_head;
    const std::size_t Ns = static_cast<std::size_t>(N), Es = static_cast<std::size_t>(E);
    const Layout lay = layout(T);

    // Host side of the image: pixels, patch positions, interpolation taps, rotary table (values of the CPU reference)
    const std::size_t px_bytes = img.pixels.size() * 4, meta_b = meta_bytes(T, gw, gh), out_bytes = static_cast<std::size_t>(T) * static_cast<std::size_t>(c.n_out) * 4;
    io.ensure(std::max(up(px_bytes) + meta_b, out_bytes));
    std::memcpy(io.host, img.pixels.data(), px_bytes);
    const std::size_t side = static_cast<std::size_t>(std::max(gw, gh)), m_tx = up(Ns * 8), m_ty = m_tx + up(side * sizeof(ref::PosTap)), m_rope = m_ty + up(side * sizeof(ref::PosTap));
    std::uint8_t* mh = io.host + up(px_bytes);
    static_assert(sizeof(ref::PatchPos) == 8 && sizeof(ref::PosTap) == 12, "layouts shared with vision_ops.hip");
    const auto pos = ref::patch_order(gw, gh, 2);
    std::memcpy(mh, pos.data(), Ns * 8);
    const auto tx = ref::position_taps(gw, c.pos_side), ty = ref::position_taps(gh, c.pos_side);
    std::memcpy(mh + m_tx, tx.data(), tx.size() * sizeof(ref::PosTap));
    std::memcpy(mh + m_ty, ty.data(), ty.size() * sizeof(ref::PosTap));
    float* rope = reinterpret_cast<float*>(mh + m_rope);
    for (std::size_t p = 0; p < side; ++p) {   // rotating (1, 0) leaves (cos, sin)
        float v[kHeadDim] = {};
        std::fill(v, v + kHeadDim / 2, 1.0f);
        ref::rope_vision(v, kHeadDim, static_cast<int>(p), 0, c.rope_base);
        for (std::size_t i = 0; i < kHeadDim / 4; ++i) { rope[(p * (kHeadDim / 4) + i) * 2] = v[i]; rope[(p * (kHeadDim / 4) + i) * 2 + 1] = v[i + kHeadDim / 2]; }
    }

    std::uint8_t *meta = mem + lay.meta, *scratch = mem + lay.scratch;
    float* h = reinterpret_cast<float*>(mem + lay.h);
    half* x16 = reinterpret_cast<half*>(mem + lay.x16);
    const std::uint8_t *d_pos = meta, *d_tx = meta + m_tx, *d_ty = meta + m_ty, *d_rope = meta + m_rope;
    copy("input", "vi_copy", meta, io.dev + up(px_bytes), meta_b, st);
    float *px = reinterpret_cast<float*>(scratch), *patches = reinterpret_cast<float*>(scratch + up(Ns * static_cast<std::size_t>(pd) * 4));
    copy("input", "vi_copy", px, io.dev, px_bytes, st);

    std::vector<float> hh;
    auto do_tap = [&](int layer) {
        if (!tap) return;
        MAAVO_HIP(hipStreamSynchronize(st));
        hh.resize(Ns * Es);
        MAAVO_HIP(hipMemcpy(hh.data(), h, hh.size() * 4, hipMemcpyDeviceToHost));
        tap(layer, hh.data(), N, E);
    };
    auto norm = [&](const std::uint8_t* w, std::size_t ow, std::size_t ob) {
        launch(ops, "norm", "vi_norm", dim3(static_cast<unsigned>((N + 7) / 8)), st, static_cast<const float*>(h), reinterpret_cast<const float*>(w + ow), reinterpret_cast<const float*>(w + ob), x16, N, E, c.eps);
    };
    half* merged = reinterpret_cast<half*>(scratch);
    float* out = reinterpret_cast<float*>(scratch + up(Ns * Es * 2 + kTail));

    const int n_stage = static_cast<int>(stages.size());
    bool pending[2] = {false, false};
    for (int k = 0; k < n_stage; ++k) {
        const Stage& g = stages[static_cast<std::size_t>(k)];
        const int b = k & 1;
        std::uint8_t* w = mem + lay.slot[b];
        const double t0 = now_ms();
        if (pending[b]) copied[b].sync();   // the staging buffer is free once its last copy is done
        const double t1 = now_ms();
        fill(g, stage_mem.host + static_cast<std::size_t>(b) * slot_bytes);
        s.ms_wait += t1 - t0;
        s.ms_stage += now_ms() - t1;
        for (const Part& p : g.parts) if (p.src) s.weight_bytes += p.bytes;
        if (pending[b]) MAAVO_HIP(hipStreamWaitEvent(cs, used[b].get(), 0));   // the weight buffer is free once its last stage has run
        const std::uint8_t* src = stage_mem.dev + static_cast<std::size_t>(b) * slot_bytes;
        copy("copy", "vi_copy", w, src, g.f32_bytes, cs);
        if (g.bytes > g.f32_bytes) copy("copy", bf16 ? "vi_copy_bf16" : "vi_copy", w + g.f32_bytes, src + g.f32_bytes, g.bytes - g.f32_bytes, cs);
        copied[b].record(cs);
        MAAVO_HIP(hipStreamWaitEvent(st, copied[b].get(), 0));
        pending[b] = true;

        if (k == 0) {
            launch(ops, "embed", "vi_patches", dim3(static_cast<unsigned>(N)), st, static_cast<const float*>(px), d_pos, patches, P, img.size.w);
            launch(gemm, "embed", "pf_sgemm_f32v", dim3(static_cast<unsigned>((N + 63) / 64), static_cast<unsigned>((E + 63) / 64)), st, static_cast<const float*>(patches), reinterpret_cast<const float*>(w + e_w), N, E, pd, h, E);
            launch(ops, "embed", "vi_positions", dim3(static_cast<unsigned>(N)), st, h, reinterpret_cast<const float*>(w + e_b), reinterpret_cast<const float*>(w + e_table), d_tx, d_ty, d_pos, c.pos_side, E);
            do_tap(-1);
        } else if (k <= c.n_layer) {
            const std::size_t part = up(static_cast<std::size_t>(N16) * Es * 2);
            half *q = reinterpret_cast<half*>(scratch), *kk = reinterpret_cast<half*>(scratch + part), *v = reinterpret_cast<half*>(scratch + 2 * part);
            norm(w, bo.ln1w, bo.ln1b);
            launch(ops, "qkv", "vi_qkv", dim3(static_cast<unsigned>((N + 127) / 128), static_cast<unsigned>((3 * ((E + 31) / 32) + 3) / 4)), st, static_cast<const half*>(x16), reinterpret_cast<const half*>(w + bo.qkv),
                   reinterpret_cast<const float*>(w + bo.qkvb), d_rope, d_pos, q, kk, v, N, N16, E);
            launch(ops, "attention", "vi_attn", dim3(static_cast<unsigned>((N + 127) / 128), static_cast<unsigned>(H)), st, static_cast<const half*>(q), static_cast<const half*>(kk), static_cast<const half*>(v), x16, N, N16, E);
            product("attn_out", "vi_gemm_add", x16, E, w, bo.out, bo.outb, N, E, E, h, E);
            norm(w, bo.ln2w, bo.ln2b);
            half* u = reinterpret_cast<half*>(scratch);
            product("ffn", "vi_gemm_gelu_tanh", x16, E, w, bo.up, bo.upb, N, FF, E, u, FF);
            product("ffn", FF % 64 ? "vi_gemm_add_tail" : "vi_gemm_add", u, FF, w, bo.down, bo.downb, N, E, FF, h, E);
            do_tap(k - 1);
        } else if (k <= c.n_layer + 2) {
            const int r0 = k == c.n_layer + 1 ? 0 : split, rows = r0 ? M4 - split : split;
            if (r0 == 0) norm(w, pn_w, pn_b);
            product("merger", opt.merger_gelu == ref::MergerGelu::Erf ? "vi_gemm_gelu_erf" : "vi_gemm_gelu_tanh", x16, M4, w, m_w, m_bias + static_cast<std::size_t>(r0) * 4, T, rows, M4, merged + r0, M4);
        } else {
            product("merger", "vi_gemm_bias", merged, M4, w, g.f32_bytes, 0, T, c.n_out, M4, out, c.n_out);
        }
        used[b].record(st);
    }
    copy("output", "vi_copy", io.dev, out, out_bytes, st);
    MAAVO_HIP(hipStreamSynchronize(st));
}

const float* VisionGpu::encode(const ref::PreprocessedImage& img, void* mem, std::size_t bytes, VisionGpuStats* stats, const Tap& tap) {
    const int a = plan_->c.align();
    if (img.grid_w <= 0 || img.grid_h <= 0 || img.size.w != img.grid_w * a || img.size.h != img.grid_h * a ||
        img.pixels.size() != static_cast<std::size_t>(img.size.w) * static_cast<std::size_t>(img.size.h) * 3)
        throw std::runtime_error("vision: the image is not preprocessed (size " + std::to_string(img.size.w) + "x" + std::to_string(img.size.h) + ")");
    const std::size_t want = required_bytes(img.n_tokens());
    if (!mem || reinterpret_cast<std::uintptr_t>(mem) % kAlign != 0) throw std::runtime_error("vision: the memory block is null or not 256-byte aligned");
    if (bytes < want) throw std::runtime_error("vision: " + std::to_string(img.n_tokens()) + " tokens need a block of " + std::to_string(want) + " bytes, got " + std::to_string(bytes));
    VisionGpuStats s;
    const double t0 = now_ms();
    if (!p_) p_ = std::make_unique<Impl>(*plan_);
    Impl& I = *p_;
    const std::uint64_t l0 = I.ops.launches + I.gemm.launches;
    I.stage_mem.ensure(2 * I.slot_bytes);
    I.marks.clear();
    I.next_event = 0;
    try {
        I.run(img, static_cast<std::uint8_t*>(mem), s, tap);
    } catch (...) {   // nothing may still run in the caller's block
        (void)hipStreamSynchronize(I.cs);
        (void)hipStreamSynchronize(I.st);
        throw;
    }
    s.ms_total = now_ms() - t0;
    s.launches = I.ops.launches + I.gemm.launches - l0;
    if (I.opt.profile) {
        MAAVO_HIP(hipStreamSynchronize(I.cs));
        std::map<std::string, std::size_t> at;
        for (const auto& [label, i] : I.marks) {
            const auto [it, fresh] = at.emplace(label, s.phase_ms.size());
            if (fresh) s.phase_ms.push_back({label, 0.0});
            s.phase_ms[it->second].second += static_cast<double>(I.events[i + 1]->since(*I.events[i]));
        }
    }
    if (stats) *stats = std::move(s);
    return reinterpret_cast<const float*>(I.io.host);
}

} // namespace maavo::engine
