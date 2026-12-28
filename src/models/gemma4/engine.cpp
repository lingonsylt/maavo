#include "models/gemma4/engine.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "gpu/device.h"
#include "gpu/prefill_launch.h"
#include "platform/platform.h"

namespace maavo::gemma4 {

using gpu::DeviceBuffer;

namespace {

constexpr std::size_t kMiB = std::size_t{1} << 20;
constexpr std::size_t kPad = 64;            // the Q4_0 kernels read whole 32-bit words around a block
constexpr int kRewindRows = 512;            // positions a sliding layer keeps beyond its window, so that a client can change the end of a conversation
constexpr std::size_t kHostFree = std::size_t{4} << 30;   // RAM that must stay available

const char* const kF32 = "F32";
const char* const kQ4 = "Q4_0";

const gguf::TensorInfo& tensor(const gguf::GgufFile& f, const std::string& name, const char* type, std::uint64_t ne0, std::uint64_t ne1 = 1, std::uint64_t ne2 = 1) {
    const gguf::TensorInfo* t = f.find_tensor(name);
    if (!t) throw std::runtime_error("tensor " + name + " is missing");
    if (!t->type || std::strcmp(t->type->name, type) != 0) throw std::runtime_error("tensor " + name + " is " + (t->type ? t->type->name : "of an unknown type") + ", this engine reads " + type + " there");
    if (t->ne[0] != ne0 || t->ne[1] != ne1 || t->ne[2] != ne2 || t->ne[3] != 1) throw std::runtime_error("tensor " + name + " has an unexpected shape");
    return *t;
}

DeviceBuffer upload(const gguf::GgufFile& f, const gguf::TensorInfo& t) {
    DeviceBuffer b(t.n_bytes + kPad);
    b.upload(t.data, t.n_bytes);
    f.evict_tensor(t);
    return b;
}

class PinnedBuffer {
public:
    PinnedBuffer() = default;
    explicit PinnedBuffer(std::size_t bytes) { MAAVO_HIP(hipHostMalloc(&p_, bytes, hipHostMallocDefault)); }
    ~PinnedBuffer() { if (p_) (void)hipHostFree(p_); }
    PinnedBuffer(PinnedBuffer&& o) noexcept : p_(o.p_) { o.p_ = nullptr; }
    PinnedBuffer& operator=(PinnedBuffer&& o) noexcept { std::swap(p_, o.p_); return *this; }
    void* data() const { return p_; }
private:
    void* p_ = nullptr;
};

// The weights of one expert tensor, in VRAM or in pinned host memory.
struct Experts {
    DeviceBuffer vram;
    PinnedBuffer host;
    const std::uint8_t* data() const { return static_cast<const std::uint8_t*>(vram.data() ? vram.data() : host.data()); }
    void load(const gguf::GgufFile& f, const gguf::TensorInfo& t, bool in_vram) {
        if (in_vram) { vram = upload(f, t); return; }
        host = PinnedBuffer(t.n_bytes + kPad);
        std::memcpy(host.data(), t.data, t.n_bytes);
        f.evict_tensor(t);
    }
};

struct Layer {
    DeviceBuffer attn_norm, q, k, v, o, q_norm, k_norm, post_attn_norm;
    DeviceBuffer ffn_norm, gate, up, down, post_norm_1;                        // the dense part
    DeviceBuffer pre_norm_2, router_scale, router, expert_scale, post_norm_2;   // the expert part
    DeviceBuffer post_norm;
    Experts gate_up_exps, down_exps;
    float scale = 1;
    DeviceBuffer key, value;   // F16 [rows][kv_heads * head_dim]
    int rows = 0;
};

} // namespace

struct Engine::Impl {
    Config c;
    int ctx = 0, position = 0, highest = 0;   // highest: end of the positions written since reset(); it decides what a ring still holds
    int in_vram = 0;
    std::unique_ptr<gpu::PfLauncher> ops;
    hipStream_t s = nullptr;
    std::vector<Layer> layers;
    DeviceBuffer embedding, output_norm, freq, freq_sliding;
    DeviceBuffer ids, h, a, b, attn, q, k, v, dense, moe, gate, up, route_logits, expert_ids, expert_weights, expert_h, scores, logits;
    PinnedBuffer host_ids, host_logits;

    ~Impl() { if (s) (void)hipStreamDestroy(s); }

    void open(const gguf::GgufFile& f, const EngineOptions& opt);
    void layer(const Layer& l, const LayerShape& shape, int n);

    static dim3 grid(std::size_t x, std::size_t y = 1) { return dim3(static_cast<std::uint32_t>(x), static_cast<std::uint32_t>(y)); }
    static std::size_t groups(std::size_t n, std::size_t per) { return (n + per - 1) / per; }

    void matmul(const DeviceBuffer& w, const DeviceBuffer& x, const DeviceBuffer& y, int rows, int cols, int n) {
        const bool one = n == 1;
        ops->launch(one ? "g4_matmul_q4_0_n1" : "g4_matmul_q4_0_n8", grid(groups(rows, 8), one ? 1 : groups(n, 8)), 256, s, w.data(), x.data(), y.data(), rows, cols);
    }
    void norm(const DeviceBuffer& x, const void* w, const DeviceBuffer& y, int width, int n, float scale = 1.0f) {
        ops->launch("g4_rms_norm", grid(n), 256, s, x.data(), w, y.data(), width, c.rms_eps, scale);
    }
    void add(const DeviceBuffer& x, const DeviceBuffer& y, const DeviceBuffer& out, int n, float scale = 1.0f) {
        const int count = n * c.n_embd;
        ops->launch("g4_add", grid(groups(count, 256)), 256, s, x.data(), y.data(), out.data(), count, scale);
    }
};

void Engine::Impl::open(const gguf::GgufFile& f, const EngineOptions& opt) {
    std::string error;
    if (!Config::from_gguf(f, c, error)) throw std::runtime_error(error);
    if (opt.ctx < 1 || opt.ctx > c.context_train) throw std::runtime_error("--ctx must be 1.." + std::to_string(c.context_train));
    ctx = opt.ctx;
    gpu::select_gfx1101();
    ops = std::make_unique<gpu::PfLauncher>("gemma4_ops");
    MAAVO_HIP(hipStreamCreate(&s));

    const std::uint64_t E = c.n_embd, F = c.n_ff, X = c.n_expert, FX = c.n_ff_exp;
    auto f32 = [&](const std::string& name, std::uint64_t ne0, std::uint64_t ne1 = 1) { return upload(f, tensor(f, name, kF32, ne0, ne1)); };
    auto q4 = [&](const std::string& name, std::uint64_t ne0, std::uint64_t ne1) { return upload(f, tensor(f, name, kQ4, ne0, ne1)); };
    embedding = q4("token_embd.weight", E, c.n_vocab);
    output_norm = f32("output_norm.weight", E);

    // angle per position of the pair i: base^(-2i/dim), divided by the factor that the file gives for the global layers
    auto frequencies = [&](int dim, float base, const float* factors) {
        std::vector<float> v(dim / 2);
        for (int i = 0; i < dim / 2; ++i) v[i] = static_cast<float>(std::pow(static_cast<double>(base), -2.0 * i / dim) / (factors ? factors[i] : 1.0f));
        DeviceBuffer d(v.size() * sizeof(float));
        d.upload(v.data(), d.size());
        return d;
    };
    int dim_global = 0, dim_sliding = 0;
    for (const LayerShape& l : c.layers) (l.sliding ? dim_sliding : dim_global) = l.head_dim;
    if (dim_sliding) freq_sliding = frequencies(dim_sliding, c.rope_base_sliding, nullptr);
    if (dim_global) freq = frequencies(dim_global, c.rope_base, reinterpret_cast<const float*>(tensor(f, "rope_freqs.weight", kF32, dim_global / 2).data));

    layers.resize(c.n_layer);
    std::size_t expert_bytes = 0;
    int max_kv = 0;
    for (int i = 0; i < c.n_layer; ++i) {
        const std::string p = "blk." + std::to_string(i) + ".";
        const LayerShape& shape = c.layers[i];
        const std::uint64_t heads = static_cast<std::uint64_t>(c.n_head) * shape.head_dim, kv = static_cast<std::uint64_t>(shape.n_head_kv) * shape.head_dim;
        Layer& l = layers[i];
        l.attn_norm = f32(p + "attn_norm.weight", E);
        l.q = q4(p + "attn_q.weight", E, heads);
        l.k = q4(p + "attn_k.weight", E, kv);
        if (f.find_tensor(p + "attn_v.weight")) l.v = q4(p + "attn_v.weight", E, kv);   // the global layers have none: their values are the keys before the key norm
        l.o = q4(p + "attn_output.weight", heads, E);
        l.q_norm = f32(p + "attn_q_norm.weight", shape.head_dim);
        l.k_norm = f32(p + "attn_k_norm.weight", shape.head_dim);
        l.post_attn_norm = f32(p + "post_attention_norm.weight", E);
        l.ffn_norm = f32(p + "ffn_norm.weight", E);
        l.gate = q4(p + "ffn_gate.weight", E, F);
        l.up = q4(p + "ffn_up.weight", E, F);
        l.down = q4(p + "ffn_down.weight", F, E);
        l.post_norm_1 = f32(p + "post_ffw_norm_1.weight", E);
        l.pre_norm_2 = f32(p + "pre_ffw_norm_2.weight", E);
        l.router_scale = f32(p + "ffn_gate_inp.scale", E);
        l.router = f32(p + "ffn_gate_inp.weight", E, X);
        l.expert_scale = f32(p + "ffn_down_exps.scale", X);
        l.post_norm_2 = f32(p + "post_ffw_norm_2.weight", E);
        l.post_norm = f32(p + "post_ffw_norm.weight", E);
        std::memcpy(&l.scale, tensor(f, p + "layer_output_scale.weight", kF32, 1).data, sizeof l.scale);
        l.rows = shape.sliding ? std::min(ctx, c.window + kBatch + kRewindRows) : ctx;
        l.key.alloc(l.rows * kv * 2);
        l.value.alloc(l.rows * kv * 2);
        l.key.zero();
        l.value.zero();
        max_kv = std::max(max_kv, static_cast<int>(kv));
        expert_bytes += tensor(f, p + "ffn_gate_up_exps.weight", kQ4, E, 2 * FX, X).n_bytes + tensor(f, p + "ffn_down_exps.weight", kQ4, FX, E, X).n_bytes;
    }

    const std::size_t heads = static_cast<std::size_t>(c.n_head) * c.max_head_dim(), row = kBatch * sizeof(float);
    for (DeviceBuffer* t : {&h, &a, &b, &attn, &dense, &moe}) t->alloc(row * E);
    q.alloc(row * heads);
    k.alloc(row * max_kv);
    v.alloc(row * max_kv);
    gate.alloc(row * F);
    up.alloc(row * F);
    route_logits.alloc(row * X);
    ids.alloc(row);
    expert_ids.alloc(row * 8);
    expert_weights.alloc(row * 8);
    expert_h.alloc(row * 8 * FX);
    scores.alloc(row * c.n_head * ctx);
    logits.alloc(row * c.n_vocab);
    host_ids = PinnedBuffer(row);
    host_logits = PinnedBuffer(row * c.n_vocab);

    const std::size_t per_layer = expert_bytes / c.n_layer, reserve = static_cast<std::size_t>(opt.vram_reserve_mib) * kMiB;
    std::size_t free = 0, total = 0;
    gpu::vram_info(free, total);
    in_vram = free > reserve ? static_cast<int>(std::min<std::size_t>((free - reserve) / (per_layer + 4 * kMiB), c.n_layer)) : 0;   // 4 MiB: allocation granularity
    if (const std::size_t host = (c.n_layer - in_vram) * per_layer) {
        const platform::MemoryStatus m = platform::memory_status();
        if (!m.ok) throw std::runtime_error("unavailable: free RAM is unknown (" + m.error + ")");
        if (m.available_bytes < host + kHostFree)
            throw std::runtime_error("unavailable: " + std::to_string(host / kMiB) + " MiB of experts do not fit in VRAM, and of " + std::to_string(m.available_bytes / kMiB) + " MiB of free RAM " + std::to_string(kHostFree / kMiB) + " MiB must stay free");
    }
    for (int i = 0; i < c.n_layer; ++i) {
        const std::string p = "blk." + std::to_string(i) + ".";
        layers[i].gate_up_exps.load(f, *f.find_tensor(p + "ffn_gate_up_exps.weight"), i < in_vram);
        layers[i].down_exps.load(f, *f.find_tensor(p + "ffn_down_exps.weight"), i < in_vram);
    }
}

void Engine::Impl::layer(const Layer& l, const LayerShape& shape, int n) {
    const int E = c.n_embd, F = c.n_ff, FX = c.n_ff_exp, dim = shape.head_dim, kv = shape.n_head_kv * dim, heads = c.n_head * dim;
    // attention
    norm(h, l.attn_norm.data(), a, E, n);
    matmul(l.q, a, q, heads, E, n);
    matmul(l.k, a, k, kv, E, n);
    if (l.v.data()) matmul(l.v, a, v, kv, E, n);
    norm(l.v.data() ? v : k, nullptr, v, dim, n * shape.n_head_kv);
    norm(q, l.q_norm.data(), q, dim, n * c.n_head);
    norm(k, l.k_norm.data(), k, dim, n * shape.n_head_kv);
    const DeviceBuffer& fr = shape.sliding ? freq_sliding : freq;
    ops->launch("g4_rope", grid(n * c.n_head), 256, s, q.data(), fr.data(), c.n_head, dim, position);
    ops->launch("g4_rope", grid(n * shape.n_head_kv), 256, s, k.data(), fr.data(), shape.n_head_kv, dim, position);
    ops->launch("g4_cache_store", grid(n), 256, s, k.data(), l.key.data(), kv, position, l.rows);
    ops->launch("g4_cache_store", grid(n), 256, s, v.data(), l.value.data(), kv, position, l.rows);
    ops->launch("g4_attention", grid(n * c.n_head), 256, s, q.data(), l.key.data(), l.value.data(), q.data(), scores.data(), ctx, c.n_head, shape.n_head_kv, dim, position,
                shape.sliding ? c.window : ctx, l.rows);
    matmul(l.o, q, a, E, heads, n);
    norm(a, l.post_attn_norm.data(), a, E, n);
    add(a, h, attn, n);
    // dense part
    norm(attn, l.ffn_norm.data(), a, E, n);
    matmul(l.gate, a, gate, F, E, n);
    matmul(l.up, a, up, F, E, n);
    ops->launch("g4_geglu", grid(groups(static_cast<std::size_t>(n) * F, 256)), 256, s, gate.data(), up.data(), gate.data(), n * F);
    matmul(l.down, gate, dense, E, F, n);
    norm(dense, l.post_norm_1.data(), dense, E, n);
    // experts: the router reads the same activations with its own scale
    norm(attn, l.router_scale.data(), a, E, n, 1.0f / std::sqrt(static_cast<float>(E)));
    ops->launch("g4_matmul_f32", grid(groups(c.n_expert, 8), n), 256, s, l.router.data(), a.data(), route_logits.data(), c.n_expert, E);
    ops->launch("g4_route", grid(n), 256, s, route_logits.data(), expert_ids.data(), expert_weights.data(), c.n_expert);
    norm(attn, l.pre_norm_2.data(), b, E, n);
    ops->launch("g4_experts_gate_up", grid(groups(FX, 8), n * 8), 256, s, l.gate_up_exps.data(), expert_ids.data(), b.data(), expert_h.data(), E, FX);
    ops->launch("g4_experts_down", grid(groups(E, 8), n), 256, s, l.down_exps.data(), l.expert_scale.data(), expert_ids.data(), expert_weights.data(), expert_h.data(), moe.data(), E, FX);
    norm(moe, l.post_norm_2.data(), moe, E, n);
    // sum
    add(dense, moe, a, n);
    norm(a, l.post_norm.data(), a, E, n);
    add(a, attn, h, n, l.scale);
}

Engine::Engine(std::unique_ptr<Impl> impl) : d_(std::move(impl)) {}
Engine::~Engine() = default;

std::unique_ptr<Engine> Engine::open(const gguf::GgufFile& f, const EngineOptions& opt, std::string& error) {
    auto d = std::make_unique<Impl>();
    try {
        d->open(f, opt);
    } catch (const std::exception& e) {
        error = e.what();
        return nullptr;
    }
    return std::unique_ptr<Engine>(new Engine(std::move(d)));
}

const Config& Engine::config() const { return d_->c; }
int Engine::context() const { return d_->ctx; }
int Engine::position() const { return d_->position; }
int Engine::expert_layers_in_vram() const { return d_->in_vram; }

const float* Engine::eval(const std::int32_t* tokens, int n, Logits want) {
    Impl& d = *d_;
    if (n < 1 || n > kBatch) throw std::runtime_error("eval takes 1.." + std::to_string(kBatch) + " tokens");
    if (d.position + n > d.ctx) throw std::runtime_error("the context is full");
    for (int i = 0; i < n; ++i)
        if (tokens[i] < 0 || tokens[i] >= d.c.n_vocab) throw std::runtime_error("token " + std::to_string(tokens[i]) + " is outside the vocabulary");
    std::memcpy(d.host_ids.data(), tokens, n * sizeof(std::int32_t));
    MAAVO_HIP(hipMemcpyAsync(d.ids.data(), d.host_ids.data(), n * sizeof(std::int32_t), hipMemcpyHostToDevice, d.s));
    d.ops->launch("g4_embed", Impl::grid(n), 256, d.s, d.embedding.data(), d.ids.data(), d.h.data(), d.c.n_embd, std::sqrt(static_cast<float>(d.c.n_embd)));
    for (int i = 0; i < d.c.n_layer; ++i) d.layer(d.layers[i], d.c.layers[i], n);
    const float* out = nullptr;
    if (want != Logits::None) {
        d.norm(d.h, d.output_norm.data(), d.a, d.c.n_embd, n);
        const int rows = want == Logits::All ? n : 1;
        if (rows != n) MAAVO_HIP(hipMemcpyAsync(d.a.data(), d.a.as<float>() + static_cast<std::size_t>(n - 1) * d.c.n_embd, d.c.n_embd * sizeof(float), hipMemcpyDeviceToDevice, d.s));
        d.matmul(d.embedding, d.a, d.logits, d.c.n_vocab, d.c.n_embd, rows);
        const int count = rows * d.c.n_vocab;
        d.ops->launch("g4_softcap", Impl::grid(Impl::groups(count, 256)), 256, d.s, d.logits.data(), count, d.c.logit_softcap);
        MAAVO_HIP(hipMemcpyAsync(d.host_logits.data(), d.logits.data(), count * sizeof(float), hipMemcpyDeviceToHost, d.s));
        out = static_cast<const float*>(d.host_logits.data());
    }
    MAAVO_HIP(hipStreamSynchronize(d.s));
    d.position += n;
    d.highest = std::max(d.highest, d.position);
    return out;
}

void Engine::reset() { d_->position = d_->highest = 0; }

bool Engine::rewind(int position) {
    Impl& d = *d_;
    if (position < 0 || position > d.position) return false;
    for (int i = 0; i < d.c.n_layer; ++i) {   // the next token reads the window - 1 positions before it
        if (d.c.layers[i].sliding && std::max(0, position - d.c.window + 1) < d.highest - d.layers[i].rows) return false;
    }
    d.position = position;
    return true;
}

} // namespace maavo::gemma4
