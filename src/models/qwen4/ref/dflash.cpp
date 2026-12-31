#include "models/qwen4/ref/dflash.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <sstream>
#include <stdexcept>

#include "core/quant/types.h"

namespace maavo::cpu::ref {

std::string DflashConfig::describe() const {
    std::ostringstream o;
    o << "dflash2 layers=" << n_layer << " n_embd=" << n_embd << " n_ff=" << n_ff << " heads=" << n_head << "/" << n_head_kv
      << " head_dim=" << head_dim << " rope_base=" << rope_base << " block=" << block_size << " conv=" << conv_kernel << "x"
      << conv_group << " selector rank=" << sel_rank << " top_k=" << sel_topk << " causal=" << (causal ? "yes" : "no")
      << " swa=" << n_swa << " mask_token=" << mask_token << " target_layers=[";
    for (std::size_t i = 0; i < target_layers.size(); ++i) o << (i ? "," : "") << target_layers[i];
    o << "]";
    return o.str();
}

namespace {

struct LayerW {
    std::vector<float> attn_norm, ffn_norm, q_norm, k_norm, attn_conv_base, ffn_conv_base;
    Mat wq, wk, wv, wo, attn_conv_proj, ffn_conv_proj, ffn_gate, ffn_up, ffn_down;
    std::vector<float> ctx_k, ctx_v;  // context cells [n_ctx][kvd]
};

struct Binder {
    const gguf::GgufFile& f;
    std::uint64_t bytes_total = 0;
    const gguf::TensorInfo* find(const std::string& name) {
        const gguf::TensorInfo* t = f.find_tensor(name);
        if (!t) throw std::runtime_error("dflash: tensor not found: " + name);
        if (t->unknown_type() || !t->data) throw std::runtime_error("unsupported: dflash tensor " + name + " has an unknown ggml type");
        return t;
    }
    Mat mat(const std::string& name, std::uint64_t n_in, std::uint64_t n_out) {
        const gguf::TensorInfo* t = find(name);
        if (t->ne[0] != n_in || t->ne[1] != n_out || t->ne[2] != 1 || t->ne[3] != 1)
            throw std::runtime_error("dflash tensor " + name + " has shape [" + std::to_string(t->ne[0]) + "," + std::to_string(t->ne[1]) +
                                     "," + std::to_string(t->ne[2]) + "], expected [" + std::to_string(n_in) + "," + std::to_string(n_out) + "]");
        try {
            return Mat::make(t->data, t->type_id, static_cast<std::int64_t>(n_in), static_cast<std::int64_t>(n_out));
        } catch (const std::exception& e) {
            throw std::runtime_error("dflash tensor " + name + ": " + e.what());
        }
    }
    std::vector<float> vec(const std::string& name, std::uint64_t n) {
        const gguf::TensorInfo* t = find(name);
        if (t->n_elements() != n) throw std::runtime_error("dflash tensor " + name + " has " + std::to_string(t->n_elements()) + " elements, expected " + std::to_string(n));
        quant::DequantFn fn = quant::dequant_fn(t->type_id);
        if (!fn) throw std::runtime_error("unsupported: dflash tensor " + name + " has type " + quant::type_name(t->type_id));
        std::vector<float> out(n);
        const std::uint64_t row = t->ne[0];
        const std::uint64_t rb = (row / t->type->block_elems) * t->type->block_bytes;
        for (std::uint64_t r = 0; r < n / row; ++r) fn(t->data + r * rb, out.data() + r * row, row);
        return out;
    }
};

std::uint64_t kv_u(const gguf::GgufFile& f, const char* key) {
    const gguf::Kv* k = f.kv(key);
    if (!k) throw std::runtime_error(std::string("dflash: missing KV ") + key);
    auto v = k->as_u64();
    if (!v) throw std::runtime_error(std::string("dflash: KV ") + key + " has the wrong type");
    return *v;
}
double kv_f(const gguf::GgufFile& f, const char* key) {
    const gguf::Kv* k = f.kv(key);
    if (!k) throw std::runtime_error(std::string("dflash: missing KV ") + key);
    auto v = k->as_f64();
    if (!v) throw std::runtime_error(std::string("dflash: KV ") + key + " has the wrong type");
    return *v;
}

} // namespace

struct DflashDrafter::Impl {
    DflashConfig cfg;
    RefModel* target = nullptr;
    const gguf::GgufFile* file = nullptr;
    Mat fc, sel_hidden, sel_pred, sel_succ;
    std::vector<float> enc_norm, out_norm;
    std::vector<LayerW> L;
    int n_ctx = 0;
    Bytes bytes;

    int kvd() const { return cfg.n_head_kv * cfg.head_dim; }
    int qd() const { return cfg.n_head * cfg.head_dim; }

    // y[t][c] = sum_tap (dyn[t][g(c) + G*(tap + K*side)] + base[c + E*(tap + K*side)]) * x[t-tap][c]  (x[<0] = 0)
    void conv(const float* x, const float* dyn, const std::vector<float>& base, int side, int B, float* y) const {
        const int E = cfg.n_embd, K = cfg.conv_kernel, gs = cfg.conv_group, G = E / gs;
        const int ndyn = 2 * K * G;
        for (int t = 0; t < B; ++t) {
            for (int c = 0; c < E; ++c) {
                const int g = c / gs;
                float acc = 0.0f;
                for (int tap = 0; tap < K && tap <= t; ++tap) {
                    const float w = dyn[static_cast<std::size_t>(t) * ndyn + g + G * (tap + K * side)] +
                                    base[static_cast<std::size_t>(c) + static_cast<std::size_t>(E) * (tap + K * side)];
                    acc += w * x[static_cast<std::size_t>(t - tap) * E + c];
                }
                y[static_cast<std::size_t>(t) * E + c] = acc;
            }
        }
    }

    void head_norm(float* x, int n_tok, int n_h, const std::vector<float>& w) const {
        for (int t = 0; t < n_tok; ++t)
            for (int h = 0; h < n_h; ++h) {
                float* p = x + (static_cast<std::size_t>(t) * n_h + h) * cfg.head_dim;
                rmsnorm(p, w.data(), p, cfg.head_dim, cfg.rms_eps);
            }
    }
    void rope(float* x, int n_tok, int n_h, int pos0) const {
        for (int t = 0; t < n_tok; ++t)
            for (int h = 0; h < n_h; ++h) rope_neox(x + (static_cast<std::size_t>(t) * n_h + h) * cfg.head_dim, cfg.n_rot, pos0 + t, cfg.rope_base);
    }
};

DflashDrafter::DflashDrafter() = default;
DflashDrafter::~DflashDrafter() = default;
const DflashConfig& DflashDrafter::config() const { return impl_->cfg; }
DflashDrafter::Bytes DflashDrafter::bytes() const { return impl_->bytes; }
int DflashDrafter::n_ctx() const { return impl_->n_ctx; }

void DflashDrafter::reset() {
    impl_->n_ctx = 0;
    for (auto& l : impl_->L) { l.ctx_k.clear(); l.ctx_v.clear(); }
}

std::unique_ptr<DflashDrafter> DflashDrafter::open(const gguf::GgufFile& f, RefModel& target, std::string& error) {
    std::unique_ptr<DflashDrafter> d(new DflashDrafter());
    d->impl_ = std::make_unique<Impl>();
    Impl& I = *d->impl_;
    I.target = &target;
    I.file = &f;
    try {
        auto arch = f.kv_string("general.architecture");
        if (!arch || *arch != "dflash") throw std::runtime_error("dflash: general.architecture is not 'dflash'");
        DflashConfig& c = I.cfg;
        c.n_layer = static_cast<int>(kv_u(f, "dflash.block_count"));
        c.n_embd = static_cast<int>(kv_u(f, "dflash.embedding_length"));
        c.n_ff = static_cast<int>(kv_u(f, "dflash.feed_forward_length"));
        c.n_head = static_cast<int>(kv_u(f, "dflash.attention.head_count"));
        c.n_head_kv = static_cast<int>(kv_u(f, "dflash.attention.head_count_kv"));
        c.head_dim = static_cast<int>(kv_u(f, "dflash.attention.key_length"));
        if (static_cast<int>(kv_u(f, "dflash.attention.value_length")) != c.head_dim) throw std::runtime_error("dflash: value_length != key_length");
        c.n_rot = static_cast<int>(kv_u(f, "dflash.rope.dimension_count"));
        c.rope_base = static_cast<float>(kv_f(f, "dflash.rope.freq_base"));
        c.rms_eps = static_cast<float>(kv_f(f, "dflash.attention.layer_norm_rms_epsilon"));
        c.block_size = static_cast<int>(kv_u(f, "dflash.block_size"));
        c.conv_kernel = static_cast<int>(kv_u(f, "dflash.conv_kernel_size"));
        c.conv_group = static_cast<int>(kv_u(f, "dflash.conv_group_size"));
        c.sel_rank = static_cast<int>(kv_u(f, "dflash.selector_rank"));
        c.sel_topk = static_cast<int>(kv_u(f, "dflash.selector_top_k"));
        if (const gguf::Kv* k = f.kv("dflash.attention.causal")) { auto b = k->as_bool(); if (!b) throw std::runtime_error("dflash: causal has the wrong type"); c.causal = *b; }
        else throw std::runtime_error("dflash: dflash.attention.causal is missing (the llama.cpp default for it is non-causal; not guessed)");
        if (!c.causal) throw std::runtime_error("unsupported: dflash non-causal block attention (this file is causal)");
        if (const gguf::Kv* k = f.kv("dflash.attention.sliding_window")) {
            c.n_swa = static_cast<int>(*k->as_u64());
            const gguf::Kv* pat = f.kv("dflash.attention.sliding_window_pattern");
            if (!pat || !pat->is_array() || pat->arr.count != static_cast<std::uint64_t>(c.n_layer))
                throw std::runtime_error("dflash: sliding_window_pattern missing or of the wrong length");
            for (int i = 0; i < c.n_layer; ++i)
                if (pat->arr.u64_at(static_cast<std::uint64_t>(i)) != 1) throw std::runtime_error("unsupported: dflash layer without a sliding window (mixed pattern)");
        }
        if (const gguf::Kv* k = f.kv("dflash.logit_scale")) { if (*k->as_f64() != 1.0) throw std::runtime_error("unsupported: dflash logit_scale != 1"); }
        for (const char* key : {"dflash.final_logit_softcapping", "dflash.embedding_scale", "dflash.attention.value_scale", "dflash.selector_softcap_after_correction", "dflash.has_markov_context"})
            if (f.kv(key)) throw std::runtime_error(std::string("unsupported: dflash KV ") + key + " is present");
        const gguf::Kv* tl = f.kv("dflash.target_layers");
        if (!tl || !tl->is_array() || tl->arr.count == 0) throw std::runtime_error("dflash: target_layers missing");
        for (std::uint64_t i = 0; i < tl->arr.count; ++i) c.target_layers.push_back(static_cast<int>(tl->arr.i64_at(i)));
        const gguf::Kv* mk = f.kv("tokenizer.ggml.mask_token_id");
        if (!mk || !mk->as_u64()) throw std::runtime_error("dflash: tokenizer.ggml.mask_token_id missing");
        c.mask_token = static_cast<std::int32_t>(*mk->as_u64());
        c.n_target_embd = static_cast<int>(target.config().n_embd);
        c.n_vocab = static_cast<int>(target.config().n_vocab);
        if (c.n_embd % c.conv_group) throw std::runtime_error("dflash: n_embd not divisible by conv_group");
        if (c.n_head % c.n_head_kv) throw std::runtime_error("dflash: n_head not a multiple of n_head_kv");
        if (c.n_rot != c.head_dim) throw std::runtime_error("unsupported: dflash partial RoPE (n_rot != head_dim)");
        if (c.n_embd != c.n_target_embd) throw std::runtime_error("unsupported: dflash n_embd differs from the target's");
        if (c.sel_topk * (c.sel_topk + 1) > c.n_embd) throw std::runtime_error("dflash: n_embd too small for the selector lattice");
        for (int tlid : c.target_layers)
            if (tlid < 1 || tlid > static_cast<int>(target.config().n_layer) - 1) throw std::runtime_error("dflash: target layer id outside the target's trunk");
        if (c.mask_token < 0 || c.mask_token >= c.n_vocab) throw std::runtime_error("dflash: mask token id outside the vocabulary");

        // optional tensors this implementation does not support: fail loudly
        for (const char* name : {"token_embd.weight", "output.weight", "d2t", "token_embd_norm.weight"})
            if (f.find_tensor(name)) throw std::runtime_error(std::string("unsupported: dflash file carries its own ") + name);
        for (int il = 0; il < c.n_layer; ++il)
            for (const char* suf : {"attn_post_norm.weight", "ffn_post_norm.weight", "layer_output_scale.weight", "attn_sinks.weight", "ctx_mix.weight", "rope_freqs.weight"})
                if (f.find_tensor("blk." + std::to_string(il) + "." + suf)) throw std::runtime_error(std::string("unsupported: dflash tensor blk.N.") + suf);

        Binder b{f};
        const std::uint64_t E = static_cast<std::uint64_t>(c.n_embd);
        const std::uint64_t NT = c.target_layers.size();
        I.fc = b.mat("fc.weight", NT * static_cast<std::uint64_t>(c.n_target_embd), E);
        I.enc_norm = b.vec("enc.output_norm.weight", E);
        I.out_norm = b.vec("output_norm.weight", E);
        I.sel_hidden = b.mat("selector_hidden.weight", E, static_cast<std::uint64_t>(c.sel_rank));
        I.sel_pred = b.mat("selector_predecessor.weight", static_cast<std::uint64_t>(c.sel_rank), static_cast<std::uint64_t>(c.n_vocab));
        I.sel_succ = b.mat("selector_successor.weight", static_cast<std::uint64_t>(c.sel_rank), static_cast<std::uint64_t>(c.n_vocab));
        const std::uint64_t QD = static_cast<std::uint64_t>(I.qd()), KVD = static_cast<std::uint64_t>(I.kvd());
        const std::uint64_t proj = static_cast<std::uint64_t>(2 * c.conv_kernel * (c.n_embd / c.conv_group));
        I.L.resize(static_cast<std::size_t>(c.n_layer));
        for (int il = 0; il < c.n_layer; ++il) {
            auto nm = [&](const char* s) { return "blk." + std::to_string(il) + "." + s; };
            LayerW& l = I.L[static_cast<std::size_t>(il)];
            l.attn_norm = b.vec(nm("attn_norm.weight"), E);
            l.ffn_norm = b.vec(nm("ffn_norm.weight"), E);
            l.q_norm = b.vec(nm("attn_q_norm.weight"), static_cast<std::uint64_t>(c.head_dim));
            l.k_norm = b.vec(nm("attn_k_norm.weight"), static_cast<std::uint64_t>(c.head_dim));
            l.attn_conv_base = b.vec(nm("attn_conv_base"), E * static_cast<std::uint64_t>(c.conv_kernel) * 2);
            l.ffn_conv_base = b.vec(nm("ffn_conv_base"), E * static_cast<std::uint64_t>(c.conv_kernel) * 2);
            l.wq = b.mat(nm("attn_q.weight"), E, QD);
            l.wk = b.mat(nm("attn_k.weight"), E, KVD);
            l.wv = b.mat(nm("attn_v.weight"), E, KVD);
            l.wo = b.mat(nm("attn_output.weight"), QD, E);
            l.attn_conv_proj = b.mat(nm("attn_conv_proj.weight"), E, proj);
            l.ffn_conv_proj = b.mat(nm("ffn_conv_proj.weight"), E, proj);
            l.ffn_gate = b.mat(nm("ffn_gate.weight"), E, static_cast<std::uint64_t>(c.n_ff));
            l.ffn_up = b.mat(nm("ffn_up.weight"), E, static_cast<std::uint64_t>(c.n_ff));
            l.ffn_down = b.mat(nm("ffn_down.weight"), static_cast<std::uint64_t>(c.n_ff), E);
        }
        // every tensor of the file must be one we bound (nothing silently ignored)
        // per layer: attn_norm ffn_norm q_norm k_norm attn_conv_base ffn_conv_base wq wk wv wo attn_conv_proj ffn_conv_proj gate up down = 15
        // globals: fc, enc.output_norm, output_norm, selector_hidden, selector_predecessor, selector_successor = 6
        const std::size_t expect = 6 + static_cast<std::size_t>(c.n_layer) * 15;
        if (f.tensors().size() != expect) throw std::runtime_error("dflash: the file has " + std::to_string(f.tensors().size()) + " tensors, " + std::to_string(expect) + " were bound (unknown extra tensors)");

        // bytes by role, from the file
        auto tb = [&](const std::string& n) { return f.find_tensor(n)->n_bytes; };
        I.bytes.fc = tb("fc.weight");
        I.bytes.selector_hidden = tb("selector_hidden.weight");
        I.bytes.selector_tables = tb("selector_predecessor.weight") + tb("selector_successor.weight");
        I.bytes.norms_other = tb("enc.output_norm.weight") + tb("output_norm.weight");
        for (const auto& t : f.tensors())
            if (t.name.rfind("blk.", 0) == 0) I.bytes.layers += t.n_bytes;
    } catch (const std::exception& e) {
        error = e.what();
        return nullptr;
    }
    I.n_ctx = 0;
    return d;
}

void DflashDrafter::inject(const float* feats, int n) {
    Impl& I = *impl_;
    const DflashConfig& c = I.cfg;
    const int E = c.n_embd, KVD = I.kvd();
    const int in_w = static_cast<int>(c.target_layers.size()) * c.n_target_embd;
    ThreadPool& pool = I.target->pool();
    std::vector<float> g(static_cast<std::size_t>(n) * E);
    matmul(pool, I.fc, feats, in_w, nullptr, n, g.data(), E);
    for (int t = 0; t < n; ++t) rmsnorm(g.data() + static_cast<std::size_t>(t) * E, I.enc_norm.data(), g.data() + static_cast<std::size_t>(t) * E, E, c.rms_eps);
    std::vector<float> K(static_cast<std::size_t>(n) * KVD), V(static_cast<std::size_t>(n) * KVD);
    for (auto& l : I.L) {
        matmul(pool, l.wk, g.data(), E, nullptr, n, K.data(), KVD);
        matmul(pool, l.wv, g.data(), E, nullptr, n, V.data(), KVD);
        I.head_norm(K.data(), n, c.n_head_kv, l.k_norm);
        I.rope(K.data(), n, c.n_head_kv, I.n_ctx);
        l.ctx_k.insert(l.ctx_k.end(), K.begin(), K.end());
        l.ctx_v.insert(l.ctx_v.end(), V.begin(), V.end());
    }
    I.n_ctx += n;
}

void DflashDrafter::block_forward(std::int32_t anchor, int p, int B, std::vector<float>& hidden) {
    Impl& I = *impl_;
    const DflashConfig& c = I.cfg;
    if (B < 2 || B > 64) throw std::runtime_error("block_forward: B out of range");
    if (p < 0 || p > I.n_ctx) throw std::runtime_error("block_forward: the context holds fewer than p cells");
    const int E = c.n_embd, QD = I.qd(), KVD = I.kvd(), HD = c.head_dim, NH = c.n_head, NK = c.n_head_kv;
    const int gq = NH / NK;
    const int proj = 2 * c.conv_kernel * (E / c.conv_group);
    ThreadPool& pool = I.target->pool();
    const Mat& emb = I.target->token_embd_mat();

    std::vector<float> X(static_cast<std::size_t>(B) * E);
    for (int t = 0; t < B; ++t) {
        const std::int32_t tok = t == 0 ? anchor : c.mask_token;
        emb.deq(emb.data + static_cast<std::size_t>(tok) * emb.row_bytes, X.data() + static_cast<std::size_t>(t) * E, E);
    }
    std::vector<float> N(static_cast<std::size_t>(B) * E), Nc(N.size()), dyn(static_cast<std::size_t>(B) * proj), Q(static_cast<std::size_t>(B) * QD),
        K(static_cast<std::size_t>(B) * KVD), V(K.size()), A(Q.size()), O(N.size()), Oc(N.size()), F(N.size()), Fc(N.size()),
        fdyn(dyn.size()), G(static_cast<std::size_t>(B) * c.n_ff), U(G.size()), D(N.size()), Dc(N.size());
    const float scale = 1.0f / std::sqrt(static_cast<float>(HD));

    for (int il = 0; il < c.n_layer; ++il) {
        LayerW& l = I.L[static_cast<std::size_t>(il)];
        for (int t = 0; t < B; ++t) rmsnorm(X.data() + static_cast<std::size_t>(t) * E, l.attn_norm.data(), N.data() + static_cast<std::size_t>(t) * E, E, c.rms_eps);
        matmul(pool, l.attn_conv_proj, N.data(), E, nullptr, B, dyn.data(), proj);
        I.conv(N.data(), dyn.data(), l.attn_conv_base, 0, B, Nc.data());
        matmul(pool, l.wq, Nc.data(), E, nullptr, B, Q.data(), QD);
        matmul(pool, l.wk, Nc.data(), E, nullptr, B, K.data(), KVD);
        matmul(pool, l.wv, Nc.data(), E, nullptr, B, V.data(), KVD);
        I.head_norm(Q.data(), B, NH, l.q_norm);
        I.head_norm(K.data(), B, NK, l.k_norm);
        I.rope(Q.data(), B, NH, p);
        I.rope(K.data(), B, NK, p);
        // causal sliding-window attention over [context cells < p, block cells <= own]
        pool.parallel_for(static_cast<std::int64_t>(B) * NH, 1, [&](std::int64_t b0, std::int64_t b1, int) {
            std::vector<float> sc(static_cast<std::size_t>(p + B));
            for (std::int64_t w = b0; w < b1; ++w) {
                const int t = static_cast<int>(w / NH), h = static_cast<int>(w % NH), kh = h / gq;
                const int qpos = p + t;
                const int k_lo = c.n_swa > 0 ? std::max(0, qpos - c.n_swa + 1) : 0;
                const float* q = Q.data() + static_cast<std::size_t>(t) * QD + static_cast<std::size_t>(h) * HD;
                int n = 0;
                // keys: positions k_lo .. qpos (context first, then the block cells up to and including t)
                for (int kp = k_lo; kp <= qpos; ++kp) {
                    const float* kk = kp < p ? l.ctx_k.data() + static_cast<std::size_t>(kp) * KVD + static_cast<std::size_t>(kh) * HD
                                             : K.data() + static_cast<std::size_t>(kp - p) * KVD + static_cast<std::size_t>(kh) * HD;
                    sc[static_cast<std::size_t>(n++)] = dot_f32(q, kk, HD) * scale;
                }
                softmax_inplace(sc.data(), n);
                float* out = A.data() + static_cast<std::size_t>(t) * QD + static_cast<std::size_t>(h) * HD;
                std::fill(out, out + HD, 0.0f);
                n = 0;
                for (int kp = k_lo; kp <= qpos; ++kp) {
                    const float* vv = kp < p ? l.ctx_v.data() + static_cast<std::size_t>(kp) * KVD + static_cast<std::size_t>(kh) * HD
                                             : V.data() + static_cast<std::size_t>(kp - p) * KVD + static_cast<std::size_t>(kh) * HD;
                    const float pr = sc[static_cast<std::size_t>(n++)];
                    for (int i = 0; i < HD; ++i) out[i] += pr * vv[i];
                }
            }
        });
        matmul(pool, l.wo, A.data(), QD, nullptr, B, O.data(), E);
        I.conv(O.data(), dyn.data(), l.attn_conv_base, 1, B, Oc.data());
        for (std::size_t i = 0; i < Oc.size(); ++i) Oc[i] += X[i];  // ffn_inp
        for (int t = 0; t < B; ++t) rmsnorm(Oc.data() + static_cast<std::size_t>(t) * E, l.ffn_norm.data(), F.data() + static_cast<std::size_t>(t) * E, E, c.rms_eps);
        matmul(pool, l.ffn_conv_proj, F.data(), E, nullptr, B, fdyn.data(), proj);
        I.conv(F.data(), fdyn.data(), l.ffn_conv_base, 0, B, Fc.data());
        matmul(pool, l.ffn_gate, Fc.data(), E, nullptr, B, G.data(), c.n_ff);
        matmul(pool, l.ffn_up, Fc.data(), E, nullptr, B, U.data(), c.n_ff);
        for (std::size_t i = 0; i < G.size(); ++i) G[i] = silu(G[i]) * U[i];
        matmul(pool, l.ffn_down, G.data(), c.n_ff, nullptr, B, D.data(), E);
        I.conv(D.data(), fdyn.data(), l.ffn_conv_base, 1, B, Dc.data());
        for (std::size_t i = 0; i < X.size(); ++i) X[i] = Dc[i] + Oc[i];
    }
    hidden.resize(static_cast<std::size_t>(B) * E);
    for (int t = 0; t < B; ++t) rmsnorm(X.data() + static_cast<std::size_t>(t) * E, I.out_norm.data(), hidden.data() + static_cast<std::size_t>(t) * E, E, c.rms_eps);
}

void DflashDrafter::head_logits(const std::vector<float>& hidden, int B, std::vector<float>& logits) {
    Impl& I = *impl_;
    logits.resize(static_cast<std::size_t>(B - 1) * I.cfg.n_vocab);
    matmul(I.target->pool(), I.target->output_mat(), hidden.data() + I.cfg.n_embd, I.cfg.n_embd, nullptr, B - 1, logits.data(), I.cfg.n_vocab);
}

void DflashDrafter::gates(const std::vector<float>& hidden, int B, std::vector<float>& gate) {
    Impl& I = *impl_;
    gate.resize(static_cast<std::size_t>(B - 1) * I.cfg.sel_rank);
    matmul(I.target->pool(), I.sel_hidden, hidden.data() + I.cfg.n_embd, I.cfg.n_embd, nullptr, B - 1, gate.data(), I.cfg.sel_rank);
}

DflashDraft DflashDrafter::walk(std::int32_t anchor, int B, const std::vector<float>& logits, const std::vector<float>& gate,
                                const std::int32_t* order, int V) const {
    const Impl& I = *impl_;
    const int NV = I.cfg.n_vocab, R = I.cfg.sel_rank, TK = I.cfg.sel_topk;
    if (V < TK || V > NV) throw std::runtime_error("walk: head size outside [top_k, n_vocab]");
    DflashDraft out;
    std::vector<std::int32_t> prev_cand(static_cast<std::size_t>(TK)), cand(static_cast<std::size_t>(TK));
    std::vector<float> pred(static_cast<std::size_t>(R)), succ(static_cast<std::size_t>(R)), cond(static_cast<std::size_t>(R)), s(static_cast<std::size_t>(TK));
    std::int32_t chosen_prev_tok = anchor;  // the predecessor of position 1 is the anchor token
    std::vector<std::int32_t> idx(static_cast<std::size_t>(V));
    for (int i = 1; i < B; ++i) {
        const float* lg = logits.data() + static_cast<std::size_t>(i - 1) * NV;
        // candidates: the TK best logits among the V allowed tokens (ties: lower id first, as ggml's top_k is unordered anyway)
        for (int j = 0; j < V; ++j) idx[static_cast<std::size_t>(j)] = order ? order[j] : j;
        auto better = [&](std::int32_t a, std::int32_t b) { return lg[a] > lg[b] || (lg[a] == lg[b] && a < b); };
        std::partial_sort(idx.begin(), idx.begin() + TK, idx.end(), better);
        for (int k = 0; k < TK; ++k) cand[static_cast<std::size_t>(k)] = idx[static_cast<std::size_t>(k)];
        out.argmax.push_back(cand[0]);
        // score_k = succ[cand_k] . (pred[chosen_prev_tok] * gate_i) + logit(cand_k)
        I.sel_pred.deq(I.sel_pred.data + static_cast<std::size_t>(chosen_prev_tok) * I.sel_pred.row_bytes, pred.data(), R);
        const float* gt = gate.data() + static_cast<std::size_t>(i - 1) * R;
        for (int r = 0; r < R; ++r) cond[static_cast<std::size_t>(r)] = pred[static_cast<std::size_t>(r)] * gt[r];
        for (int k = 0; k < TK; ++k) {
            I.sel_succ.deq(I.sel_succ.data + static_cast<std::size_t>(cand[static_cast<std::size_t>(k)]) * I.sel_succ.row_bytes, succ.data(), R);
            s[static_cast<std::size_t>(k)] = dot_f32(succ.data(), cond.data(), R) + lg[cand[static_cast<std::size_t>(k)]];
        }
        int best = 0;
        for (int k = 1; k < TK; ++k)
            if (s[static_cast<std::size_t>(k)] > s[static_cast<std::size_t>(best)]) best = k;
        double sum = 0;
        for (int k = 0; k < TK; ++k) sum += std::exp(static_cast<double>(s[static_cast<std::size_t>(k)] - s[static_cast<std::size_t>(best)]));
        out.conf.push_back(static_cast<float>(1.0 / sum));
        chosen_prev_tok = cand[static_cast<std::size_t>(best)];
        out.tokens.push_back(chosen_prev_tok);
    }
    return out;
}

void DflashDrafter::lattice(std::int32_t anchor, int B, const std::vector<float>& logits, const std::vector<float>& gate, const std::int32_t* order, int V,
                            std::vector<std::int32_t>& ids, std::vector<float>& scores) const {
    const Impl& I = *impl_;
    const std::size_t NV = static_cast<std::size_t>(I.cfg.n_vocab), R = static_cast<std::size_t>(I.cfg.sel_rank), TK = static_cast<std::size_t>(I.cfg.sel_topk);
    const std::size_t n = static_cast<std::size_t>(B - 1);
    ids.assign(n * TK, 0);
    scores.assign(n * TK * TK, 0.0f);
    std::vector<std::int32_t> idx(static_cast<std::size_t>(V));
    std::vector<float> pred(R), succ(TK * R);
    for (std::size_t i = 0; i < n; ++i) {
        const float* lg = logits.data() + i * NV;
        for (int j = 0; j < V; ++j) idx[static_cast<std::size_t>(j)] = order ? order[j] : j;
        auto better = [&](std::int32_t a, std::int32_t b) { return lg[a] > lg[b] || (lg[a] == lg[b] && a < b); };
        std::partial_sort(idx.begin(), idx.begin() + static_cast<std::ptrdiff_t>(TK), idx.end(), better);
        std::copy_n(idx.begin(), TK, ids.begin() + static_cast<std::ptrdiff_t>(i * TK));
        for (std::size_t k = 0; k < TK; ++k) I.sel_succ.deq(I.sel_succ.data + static_cast<std::size_t>(idx[k]) * I.sel_succ.row_bytes, succ.data() + k * R, static_cast<int>(R));
        const float* gt = gate.data() + i * R;
        for (std::size_t a = 0; a < TK; ++a) {
            const std::int32_t prev = i == 0 ? anchor : ids[(i - 1) * TK + a];
            I.sel_pred.deq(I.sel_pred.data + static_cast<std::size_t>(prev) * I.sel_pred.row_bytes, pred.data(), static_cast<int>(R));
            for (std::size_t r = 0; r < R; ++r) pred[r] *= gt[r];
            for (std::size_t k = 0; k < TK; ++k) scores[(i * TK + a) * TK + k] = dot_f32(succ.data() + k * R, pred.data(), static_cast<int>(R)) + lg[idx[k]];
        }
    }
}

} // namespace maavo::cpu::ref
