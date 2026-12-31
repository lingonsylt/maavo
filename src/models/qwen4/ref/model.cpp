#include "models/qwen4/ref/model.h"

#include <cstdio>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <stdexcept>

#include "core/quant/types.h"

namespace maavo::cpu::ref {

using model::ModelConfig;

namespace {

struct Binder {
    const gguf::GgufFile& f;
    std::string err;
    const gguf::GgufFile* mf = nullptr;   // M5.4: tensors whose name starts with mpre come from this file
    std::string mpre{};

    const gguf::TensorInfo* find(const std::string& name) {
        const bool from_m = mf && name.rfind(mpre, 0) == 0;
        const gguf::TensorInfo* t = (from_m ? *mf : f).find_tensor(name);
        if (!t) throw std::runtime_error("tensor not found: " + name + (from_m ? " (in the --mtp-file)" : ""));
        if (t->unknown_type() || !t->data) throw std::runtime_error("unsupported: tensor " + name + " has an unknown ggml type");
        return t;
    }
    void check_shape(const gguf::TensorInfo* t, std::uint64_t a, std::uint64_t b, std::uint64_t c) {
        if (t->ne[0] != a || t->ne[1] != b || t->ne[2] != c || t->ne[3] != 1)
            throw std::runtime_error("tensor " + t->name + " has shape [" + std::to_string(t->ne[0]) + "," +
                                     std::to_string(t->ne[1]) + "," + std::to_string(t->ne[2]) + "," +
                                     std::to_string(t->ne[3]) + "], expected [" + std::to_string(a) + "," +
                                     std::to_string(b) + "," + std::to_string(c) + ",1]");
    }
    // [n_in, n_out]
    Mat mat(const std::string& name, std::uint64_t n_in, std::uint64_t n_out) {
        const gguf::TensorInfo* t = find(name);
        check_shape(t, n_in, n_out, 1);
        try {
            return Mat::make(t->data, t->type_id, static_cast<std::int64_t>(n_in), static_cast<std::int64_t>(n_out));
        } catch (const std::exception& e) {
            throw std::runtime_error("tensor " + name + ": " + e.what());
        }
    }
    // [n_in, n_out, n_expert]: Mat is one plane, plane(e) selects the expert
    Mat experts(const std::string& name, std::uint64_t n_in, std::uint64_t n_out, std::uint64_t n_expert) {
        const gguf::TensorInfo* t = find(name);
        check_shape(t, n_in, n_out, n_expert);
        try {
            return Mat::make(t->data, t->type_id, static_cast<std::int64_t>(n_in), static_cast<std::int64_t>(n_out));
        } catch (const std::exception& e) {
            throw std::runtime_error("tensor " + name + ": " + e.what());
        }
    }
    // small vector tensor, dequantized to an owned F32 copy. dims: product of ne[] must be n.
    std::vector<float> vec(const std::string& name, std::uint64_t n) {
        const gguf::TensorInfo* t = find(name);
        if (t->n_elements() != n)
            throw std::runtime_error("tensor " + name + " has " + std::to_string(t->n_elements()) + " elements, expected " + std::to_string(n));
        quant::DequantFn fn = quant::dequant_fn(t->type_id);
        if (!fn) throw std::runtime_error("unsupported: tensor " + name + " has type " + quant::type_name(t->type_id));
        std::vector<float> out(n);
        // row by row so that block-aligned rows work for any 1..4D shape
        const std::uint64_t row = t->ne[0];
        const std::uint64_t rb = (row / t->type->block_elems) * t->type->block_bytes;
        for (std::uint64_t r = 0; r < n / row; ++r) fn(t->data + r * rb, out.data() + r * row, row);
        return out;
    }
};

std::string blk(int il, const char* suffix) { return "blk." + std::to_string(il) + "." + suffix; }

struct LayerW {
    HcWeights hc_attn, hc_ffn;
    GdnWeights gdn;
    QsaWeights qsa;
    MoeWeights moe;
    PleWeights ple;
    bool has_ple = false;
};

struct MtpW {
    Mat eh_proj;
    std::vector<float> enorm, hnorm;
    HcWeights head;
};

} // namespace

struct RefModel::Impl {
    const gguf::GgufFile* file = nullptr;
    ModelConfig cfg;
    RefOptions opt;
    std::unique_ptr<ThreadPool> pool;
    Hooks hooks;

    Mat token_embd, output;
    quant::DequantFn engram_deq = nullptr;
    const std::uint8_t* engram_data = nullptr;
    std::size_t engram_row_bytes = 0;
    std::uint64_t engram_rows = 0;
    HcWeights head;
    std::vector<LayerW> layers;  // 0..n_layer-1 trunk, then the MTP block (index n_layer)
    MtpW mtp;

    // state
    std::vector<GdnState> gdn_state;     // per layer (only GDN layers used)
    std::vector<QsaState> qsa_state;     // per layer incl. the MTP block
    PleState ple_state;
    std::vector<std::int32_t> history;   // tokens evaluated (PLE context)
    int n_past = 0;
    int n_past_mtp = 0;

    Ctx ctx() { return Ctx{*pool, cfg, &hooks, opt.kv_f16}; }
    void tap(const char* name, int il, int pos0, int n, int width, const float* data) {
        if (hooks.tensor) hooks.tensor(name, il, pos0, n, width, data);
    }

    void bind(Binder& b);
    void bind_layer(Binder& b, int il);
    void run_block(Ctx& c, int il, int pos0, int n, float* H, bool trunk, const RopePos* rope);
    void input_row(const std::int32_t* tokens, const RefInputs& in, std::int64_t t, float* x) const {
        if (in.rows && in.rows[t]) std::memcpy(x, in.rows[t], sizeof(float) * cfg.n_embd);
        else token_embd.deq(token_embd.data + static_cast<std::size_t>(tokens[t]) * token_embd.row_bytes, x, cfg.n_embd);
    }
    void predict_next(Ctx& c, int layer, int variant, int pos0, int n, const float* H);
    void compute_logits(Ctx& c, const HcWeights& hw, const float* H, int n, const std::uint8_t* want,
                        std::vector<float>* logits_out);
};

RefModel::RefModel() = default;
RefModel::~RefModel() = default;

void RefModel::Impl::bind_layer(Binder& b, int il) {
    const std::uint64_t E = cfg.n_embd, HD = cfg.hc_dim();
    LayerW& L = layers[static_cast<std::size_t>(il)];
    auto hcw = [&](HcWeights& h, const char* norm, const char* down, const char* up) {
        h.norm = b.vec(blk(il, norm), HD);
        h.down = b.mat(blk(il, down), HD, cfg.hc_lr + cfg.hc);
        h.up = b.mat(blk(il, up), cfg.hc_lr, HD);
    };
    hcw(L.hc_attn, "hc_attn_norm.weight", "hc_attn_down_inject.weight", "hc_attn_up.weight");
    hcw(L.hc_ffn, "hc_ffn_norm.weight", "hc_ffn_down_inject.weight", "hc_ffn_up.weight");
    MoeWeights& M = L.moe;
    M.router = b.mat(blk(il, "ffn_gate_inp.weight"), E, cfg.n_expert);
    M.shexp_gate = b.vec(blk(il, "ffn_gate_inp_shexp.weight"), E);
    M.gate_exps = b.experts(blk(il, "ffn_gate_exps.weight"), E, cfg.n_ff_exp, cfg.n_expert);
    M.up_exps = b.experts(blk(il, "ffn_up_exps.weight"), E, cfg.n_ff_exp, cfg.n_expert);
    M.down_exps = b.experts(blk(il, "ffn_down_exps.weight"), cfg.n_ff_exp, E, cfg.n_expert);
    M.sh_gate = b.mat(blk(il, "ffn_gate_shexp.weight"), E, cfg.n_ff_shexp);
    M.sh_up = b.mat(blk(il, "ffn_up_shexp.weight"), E, cfg.n_ff_shexp);
    M.sh_down = b.mat(blk(il, "ffn_down_shexp.weight"), cfg.n_ff_shexp, E);
    if (cfg.is_recurrent(static_cast<std::uint32_t>(il))) {
        GdnWeights& G = L.gdn;
        G.qkvz = b.mat(blk(il, "attn_qkv_gate.weight"), E, cfg.gdn_conv_dim() + cfg.ssm_d_inner);
        G.beta_alpha = b.mat(blk(il, "ssm_beta_alpha.weight"), E, 2ull * cfg.ssm_dt_rank);
        G.out = b.mat(blk(il, "ssm_out.weight"), cfg.ssm_d_inner, E);
        G.conv1d = b.vec(blk(il, "ssm_conv1d.weight"), static_cast<std::uint64_t>(cfg.gdn_conv_dim()) * cfg.ssm_conv_kernel);
        G.dt = b.vec(blk(il, "ssm_dt.bias"), cfg.ssm_dt_rank);
        G.a = b.vec(blk(il, "ssm_a"), cfg.ssm_dt_rank);
        G.norm = b.vec(blk(il, "ssm_norm.weight"), cfg.ssm_d_state);
    } else {
        QsaWeights& Q = L.qsa;
        Q.q = b.mat(blk(il, "attn_q.weight"), E, 2ull * cfg.q_total());
        Q.k = b.mat(blk(il, "attn_k.weight"), E, cfg.kv_total());
        Q.v = b.mat(blk(il, "attn_v.weight"), E, cfg.kv_total());
        Q.o = b.mat(blk(il, "attn_output.weight"), cfg.q_total(), E);
        Q.q_norm = b.vec(blk(il, "attn_q_norm.weight"), cfg.head_dim);
        Q.k_norm = b.vec(blk(il, "attn_k_norm.weight"), cfg.head_dim);
        Q.idx_q = b.mat(blk(il, "indexer.q_proj.weight"), E, static_cast<std::uint64_t>(cfg.idx_n_head) * cfg.idx_head_dim);
        Q.idx_k = b.mat(blk(il, "indexer.k_proj.weight"), E, cfg.idx_head_dim);
        Q.idx_q_norm = b.vec(blk(il, "indexer.q_norm.weight"), cfg.idx_head_dim);
        Q.idx_k_norm = b.vec(blk(il, "indexer.k_norm.weight"), cfg.idx_head_dim);
    }
    if (cfg.is_ple(static_cast<std::uint32_t>(il))) {
        L.has_ple = true;
        PleWeights& P = L.ple;
        P.key = b.mat(blk(il, "ple_key.weight"), E, HD);
        P.value = b.mat(blk(il, "ple_value.weight"), E, E);
        P.norm_key = b.vec(blk(il, "ple_norm_key.weight"), HD);
        P.norm_query = b.vec(blk(il, "ple_norm_query.weight"), HD);
        P.norm_conv = b.vec(blk(il, "ple_norm_conv.weight"), HD);
        P.conv1d = b.vec(blk(il, "ple_conv1d.weight"), HD * cfg.ple_conv_kernel);
    }
}

void RefModel::Impl::bind(Binder& b) {
    const std::uint64_t E = cfg.n_embd, HD = cfg.hc_dim();
    token_embd = b.mat("token_embd.weight", E, cfg.n_vocab);
    output = b.mat("output.weight", E, cfg.n_vocab);
    head.norm = b.vec("output_hc_norm.weight", HD);
    head.down = b.mat("output_hc_down.weight", HD, cfg.hc_lr);
    head.up = b.mat("output_hc_up.weight", cfg.hc_lr, HD);
    {
        const gguf::TensorInfo* t = b.find("per_layer_token_embd.weight");
        if (t->ne[0] != cfg.ple_head_dim || t->n_dims != 2)
            throw std::runtime_error("per_layer_token_embd.weight has an unexpected shape");
        engram_deq = quant::dequant_fn(t->type_id);
        if (!engram_deq) throw std::runtime_error("unsupported: per_layer_token_embd.weight type " + quant::type_name(t->type_id));
        engram_data = t->data;
        engram_rows = t->ne[1];
        engram_row_bytes = (t->ne[0] / t->type->block_elems) * t->type->block_bytes;
        for (std::size_t h = 0; h < cfg.ple_head_vocab.size(); ++h)
            if (cfg.ple_head_offsets[h] + cfg.ple_head_vocab[h] > engram_rows)
                throw std::runtime_error("engram head range exceeds the per_layer_token_embd table");
    }
    layers.resize(cfg.n_layer_all);
    for (int il = 0; il < static_cast<int>(cfg.n_layer); ++il) bind_layer(b, il);
    if (cfg.n_nextn > 0) {
        const int il = cfg.mtp_layer();
        bind_layer(b, il);
        mtp.eh_proj = b.mat(blk(il, "nextn.eh_proj.weight"), 2ull * E, E);
        mtp.enorm = b.vec(blk(il, "nextn.enorm.weight"), E);
        mtp.hnorm = b.vec(blk(il, "nextn.hnorm.weight"), HD);
        mtp.head.norm = b.vec(blk(il, "nextn.hc_head_norm.weight"), HD);
        mtp.head.down = b.mat(blk(il, "nextn.hc_head_down.weight"), HD, cfg.hc_lr);
        mtp.head.up = b.mat(blk(il, "nextn.hc_head_up.weight"), cfg.hc_lr, HD);
    }
}

std::unique_ptr<RefModel> RefModel::open(const gguf::GgufFile& f, const RefOptions& opt, std::string& error) {
    std::unique_ptr<RefModel> m(new RefModel());
    m->impl_ = std::make_unique<Impl>();
    Impl& I = *m->impl_;
    I.file = &f;
    I.opt = opt;
    if (!ModelConfig::from_gguf(f, I.cfg, error)) return nullptr;
    if (!I.cfg.validate(error)) return nullptr;
    try {
        Binder b{f, {}};
        if (opt.mtp_file) {
            if (I.cfg.n_nextn == 0) throw std::runtime_error("unavailable: --mtp-file given but the model has no MTP block");
            b.mf = opt.mtp_file;
            b.mpre = blk(I.cfg.mtp_layer(), "");
            for (const auto& t : opt.mtp_file->tensors())
                if (t.name.rfind(b.mpre, 0) != 0) std::fprintf(stderr, "ref: --mtp-file tensor %s is not a block-%d tensor and is ignored\n", t.name.c_str(), I.cfg.mtp_layer());
        }
        I.bind(b);
    } catch (const std::exception& e) {
        error = e.what();
        return nullptr;
    }
    I.pool = std::make_unique<ThreadPool>(opt.n_threads);
    I.gdn_state.resize(I.cfg.n_layer_all);
    I.qsa_state.resize(I.cfg.n_layer_all);
    m->reset();
    m->reset_mtp();
    return m;
}

const ModelConfig& RefModel::config() const { return impl_->cfg; }
void RefModel::set_hooks(Hooks hooks) { impl_->hooks = std::move(hooks); }
int RefModel::n_past() const { return impl_->n_past; }
int RefModel::n_past_mtp() const { return impl_->n_past_mtp; }

void RefModel::reset() {
    Impl& I = *impl_;
    for (std::uint32_t il = 0; il < I.cfg.n_layer; ++il) {
        if (I.cfg.is_recurrent(il)) I.gdn_state[il].reset(I.cfg);
        else I.qsa_state[il].reset();
    }
    I.ple_state.reset(I.cfg);
    I.history.clear();
    I.n_past = 0;
}

void RefModel::reset_mtp() {
    Impl& I = *impl_;
    if (I.cfg.n_nextn > 0) I.qsa_state[static_cast<std::size_t>(I.cfg.mtp_layer())].reset();
    I.n_past_mtp = 0;
}

const QsaState& RefModel::qsa_state(int il) const { return impl_->qsa_state.at(static_cast<std::size_t>(il)); }

void RefModel::truncate_mtp(int n) {
    Impl& I = *impl_;
    if (I.cfg.n_nextn == 0) throw std::runtime_error("truncate_mtp: the model has no MTP block");
    if (n < 0 || n > I.n_past_mtp) throw std::runtime_error("truncate_mtp: n outside [0, n_past_mtp]");
    const int il = I.cfg.mtp_layer();
    QsaState& st = I.qsa_state[static_cast<std::size_t>(il)];
    const std::size_t KVT = static_cast<std::size_t>(I.cfg.n_head_kv) * I.cfg.head_dim;
    const std::size_t ID = static_cast<std::size_t>(I.cfg.idx_head_dim);
    const int KP = I.cfg.kpool(static_cast<std::uint32_t>(il));
    st.n = n;
    st.K.resize(static_cast<std::size_t>(n) * KVT);
    st.V.resize(static_cast<std::size_t>(n) * KVT);
    st.idx_raw.resize(static_cast<std::size_t>(n) * ID);
    st.pooled.resize(static_cast<std::size_t>(n / KP) * ID);  // only complete blocks are pooled
    st.rope.resize(static_cast<std::size_t>(n));
    I.n_past_mtp = n;
}

std::string RefModel::output_type_name() const { return quant::type_name(impl_->output.type); }
std::size_t RefModel::output_row_bytes() const { return impl_->output.row_bytes; }
ThreadPool& RefModel::pool() { return *impl_->pool; }
const Mat& RefModel::token_embd_mat() const { return impl_->token_embd; }
const Mat& RefModel::output_mat() const { return impl_->output; }

// One block (mixer + MoE) with the hyper-connection residual, in place on H [n][hc*n_embd].
void RefModel::Impl::run_block(Ctx& c, int il, int pos0, int n, float* H, bool trunk, const RopePos* rope) {
    const int E = static_cast<int>(cfg.n_embd);
    const int hc = static_cast<int>(cfg.hc);
    LayerW& L = layers[static_cast<std::size_t>(il)];
    std::vector<float> a(static_cast<std::size_t>(n) * E), inj(static_cast<std::size_t>(n) * hc), y(static_cast<std::size_t>(n) * E);

    hc_mix(c, L.hc_attn, H, n, a.data(), inj.data(), il, pos0, trunk ? "attn" : nullptr);
    if (trunk) tap("hc_mixed_attn", il, pos0, n, E, a.data());
    if (cfg.is_recurrent(static_cast<std::uint32_t>(il)))
        gdn_forward(c, L.gdn, gdn_state[static_cast<std::size_t>(il)], a.data(), n, y.data(), il, pos0);
    else
        qsa_forward(c, L.qsa, qsa_state[static_cast<std::size_t>(il)], il, a.data(), pos0, n, y.data(), rope);
    if (trunk) tap("mixer_out", il, pos0, n, E, y.data());
    hc_combine(c, H, y.data(), inj.data(), n);

    hc_mix(c, L.hc_ffn, H, n, a.data(), inj.data(), il, pos0, trunk ? "ffn" : nullptr);
    if (trunk) tap("hc_mixed_ffn", il, pos0, n, E, a.data());
    moe_forward(c, L.moe, il, pos0, a.data(), n, y.data());
    if (trunk) tap("ffn_out", il, pos0, n, E, y.data());
    hc_combine(c, H, y.data(), inj.data(), n);
}

// Router-prediction experiment (see PredictTap in layers.h).
void RefModel::Impl::predict_next(Ctx& c, int layer, int variant, int pos0, int n, const float* H) {
    const int target = layer + 1;
    const int E = static_cast<int>(cfg.n_embd);
    const int NE = static_cast<int>(cfg.n_expert);
    LayerW& T = layers[static_cast<std::size_t>(target)];
    std::vector<float> a(static_cast<std::size_t>(n) * E), logits(static_cast<std::size_t>(n) * NE);
    hc_mix(c, T.hc_ffn, H, n, a.data(), nullptr);
    matmul(c.pool, T.moe.router, a.data(), E, nullptr, n, logits.data(), NE);
    std::vector<std::uint8_t> ids(static_cast<std::size_t>(n) * PredictTap::kMax);
    c.pool.parallel_for(n, 1, [&](std::int64_t b, std::int64_t e, int) {
        std::vector<std::int32_t> idx(static_cast<std::size_t>(NE));
        for (std::int64_t t = b; t < e; ++t) {
            const float* l = logits.data() + t * NE;
            std::iota(idx.begin(), idx.end(), 0);
            std::partial_sort(idx.begin(), idx.begin() + PredictTap::kMax, idx.end(),
                              [&](std::int32_t x, std::int32_t y) { return l[x] > l[y] || (l[x] == l[y] && x < y); });
            for (int i = 0; i < PredictTap::kMax; ++i) ids[static_cast<std::size_t>(t) * PredictTap::kMax + i] = static_cast<std::uint8_t>(idx[i]);
        }
    });
    PredictTap tap;
    tap.layer = layer; tap.target = target; tap.variant = variant; tap.pos0 = pos0; tap.n = n; tap.ids = ids.data();
    hooks.predict(tap);
}

void RefModel::Impl::compute_logits(Ctx& c, const HcWeights& hw, const float* H, int n,
                                    const std::uint8_t* want, std::vector<float>* logits_out) {
    if (!logits_out) return;
    std::vector<std::int32_t> sel;
    for (int t = 0; t < n; ++t)
        if (want && want[t]) sel.push_back(t);
    const int m = static_cast<int>(sel.size());
    logits_out->clear();
    if (m == 0) return;
    const int E = static_cast<int>(cfg.n_embd);
    const int hd = static_cast<int>(cfg.hc_dim());
    std::vector<float> Hs(static_cast<std::size_t>(m) * hd);
    for (int i = 0; i < m; ++i) std::memcpy(Hs.data() + static_cast<std::size_t>(i) * hd, H + static_cast<std::size_t>(sel[i]) * hd, sizeof(float) * hd);
    std::vector<float> o(static_cast<std::size_t>(m) * E);
    hc_mix(c, hw, Hs.data(), m, o.data(), nullptr);
    if (hooks.tensor) hooks.tensor("result_norm", -1, 0, m, E, o.data());
    logits_out->resize(static_cast<std::size_t>(m) * cfg.n_vocab);
    matmul(c.pool, output, o.data(), E, nullptr, m, logits_out->data(), cfg.n_vocab);
}

void RefModel::eval(const std::int32_t* tokens, const std::int32_t* positions, int n,
                    const std::uint8_t* want, std::vector<float>* logits_out, std::vector<float>* h_nextn_out, const RefInputs& in) {
    Impl& I = *impl_;
    const ModelConfig& cfg = I.cfg;
    if (n <= 0) throw std::runtime_error("eval: no tokens");
    for (int i = 0; i < n; ++i) {
        if (positions[i] != I.n_past + i)
            throw std::runtime_error("eval: positions must be " + std::to_string(I.n_past) + ", " + std::to_string(I.n_past + 1) +
                                     ", ... (one sequence from position 0); got " + std::to_string(positions[i]) + " at index " + std::to_string(i));
        if (!(in.rows && in.rows[i]) && (tokens[i] < 0 || static_cast<std::uint32_t>(tokens[i]) >= cfg.n_vocab))
            throw std::runtime_error("eval: token id " + std::to_string(tokens[i]) + " is outside the vocabulary");
    }
    const int pos0 = I.n_past;
    const int E = static_cast<int>(cfg.n_embd);
    const int hd = static_cast<int>(cfg.hc_dim());
    const int hc = static_cast<int>(cfg.hc);
    Ctx c = I.ctx();
    I.history.insert(I.history.end(), tokens, tokens + n);

    // token embedding, replicated into the hc streams
    std::vector<float> H(static_cast<std::size_t>(n) * hd);
    c.pool.parallel_for(n, 4, [&](std::int64_t b, std::int64_t e, int) {
        for (std::int64_t t = b; t < e; ++t) {
            float* h = H.data() + t * hd;
            I.input_row(tokens, in, t, h);
            for (int s = 1; s < hc; ++s) std::memcpy(h + s * E, h, sizeof(float) * E);
        }
    });
    I.tap("inp_hc", -1, pos0, n, hd, H.data());

    const bool predict = static_cast<bool>(I.hooks.predict);
    for (int il = 0; il < static_cast<int>(cfg.n_layer); ++il) {
        if (predict && il + 1 < static_cast<int>(cfg.n_layer)) I.predict_next(c, il, 1, pos0, n, H.data());
        if (I.layers[static_cast<std::size_t>(il)].has_ple) {
            // engram vectors: head-major concat of the ple_n_heads rows (dequantized from IQ4_NL)
            const int nh = static_cast<int>(cfg.ple_n_heads());
            const int hdim = static_cast<int>(cfg.ple_head_dim);
            std::vector<float> Ev(static_cast<std::size_t>(n) * E);
            c.pool.parallel_for(n, 4, [&](std::int64_t b, std::int64_t e, int) {
                std::vector<std::int64_t> rows(static_cast<std::size_t>(nh));
                for (std::int64_t t = b; t < e; ++t) {
                    const int p = pos0 + static_cast<int>(t);
                    const std::int32_t p1 = p >= 1 ? I.history[static_cast<std::size_t>(p - 1)] : -1;
                    const std::int32_t p2 = p >= 2 ? I.history[static_cast<std::size_t>(p - 2)] : -1;
                    ple_rows(cfg, tokens[t], p1, p2, rows.data());
                    for (int h = 0; h < nh; ++h)
                        I.engram_deq(I.engram_data + static_cast<std::size_t>(rows[h]) * I.engram_row_bytes,
                                     Ev.data() + t * E + h * hdim, hdim);
                }
            });
            ple_forward(c, I.layers[static_cast<std::size_t>(il)].ple, I.ple_state, Ev.data(), H.data(), n);
        }
        I.run_block(c, il, pos0, n, H.data(), true, in.rope);
        I.tap("l_last", il, pos0, n, hd, H.data());
        if (predict && il + 1 < static_cast<int>(cfg.n_layer)) I.predict_next(c, il, 0, pos0, n, H.data());
    }
    I.n_past += n;
    if (h_nextn_out) h_nextn_out->assign(H.begin(), H.end());
    I.compute_logits(c, I.head, H.data(), n, want, logits_out);
}

void RefModel::eval_mtp(const std::int32_t* tokens, const std::int32_t* positions, int n, const float* h_prev,
                        const std::uint8_t* want, std::vector<float>* logits_out, std::vector<float>* h_nextn_out, const RefInputs& in) {
    Impl& I = *impl_;
    const ModelConfig& cfg = I.cfg;
    if (cfg.n_nextn == 0) throw std::runtime_error("eval_mtp: the model has no MTP block");
    if (n <= 0) throw std::runtime_error("eval_mtp: no tokens");
    for (int i = 0; i < n; ++i) {
        if (positions[i] != I.n_past_mtp + i)
            throw std::runtime_error("eval_mtp: positions must continue the MTP cache (expected " + std::to_string(I.n_past_mtp + i) + ")");
        if (!(in.rows && in.rows[i]) && (tokens[i] < 0 || static_cast<std::uint32_t>(tokens[i]) >= cfg.n_vocab))
            throw std::runtime_error("eval_mtp: token id outside the vocabulary");
    }
    const int pos0 = I.n_past_mtp;
    const int E = static_cast<int>(cfg.n_embd);
    const int hd = static_cast<int>(cfg.hc_dim());
    const int hc = static_cast<int>(cfg.hc);
    const int il = cfg.mtp_layer();
    Ctx c = I.ctx();
    // eh_proj input per (token, stream): [rmsnorm(embd) * enorm | hnorm(h)[stream]]
    std::vector<float> X(static_cast<std::size_t>(n) * hc * 2 * E);
    c.pool.parallel_for(n, 1, [&](std::int64_t b, std::int64_t e, int) {
        std::vector<float> emb(E), hn(hd);
        for (std::int64_t t = b; t < e; ++t) {
            I.input_row(tokens, in, t, emb.data());
            std::vector<float> en(E);
            rmsnorm(emb.data(), I.mtp.enorm.data(), en.data(), E, cfg.rms_eps);
            rmsnorm(h_prev + t * hd, I.mtp.hnorm.data(), hn.data(), hd, cfg.rms_eps);  // one RMS over all 8192
            for (int s = 0; s < hc; ++s) {
                float* x = X.data() + (t * hc + s) * 2 * E;
                std::memcpy(x, en.data(), sizeof(float) * E);
                std::memcpy(x + E, hn.data() + s * E, sizeof(float) * E);
            }
        }
    });
    std::vector<float> H(static_cast<std::size_t>(n) * hd);
    matmul(c.pool, I.mtp.eh_proj, X.data(), 2 * E, nullptr, n * hc, H.data(), E);
    I.run_block(c, il, pos0, n, H.data(), false, in.rope);
    I.n_past_mtp += n;
    if (h_nextn_out) h_nextn_out->assign(H.begin(), H.end());
    I.compute_logits(c, I.mtp.head, H.data(), n, want, logits_out);
}

} // namespace maavo::cpu::ref
