#pragma once
// Model modules of the CPU reference forward pass. Each module is a free function
// over explicit weights and state so that it can be unit-tested at tiny dimensions
// (the dimensions come from ModelConfig, never from constants).
// Math: docs/spec/qwen4exp_model.md section 3; reference: ref/llama.cpp
// src/models/qwen4exp.cpp. F32 activations and accumulation (spec section 6 of
// docs/spec/engine_architecture.md).
#include <cstdint>
#include <functional>
#include <vector>

#include "core/image_span.h"
#include "models/qwen4/config.h"
#include "cpu/ref/ops.h"

namespace maavo::cpu::ref {

using model::ModelConfig;

// ---------------------------------------------------------------- hooks

struct RoutingTap {
    int il = 0;
    int pos0 = 0;
    int n = 0;                       // tokens
    int n_expert = 0, k = 0;
    const float* logits = nullptr;   // [n][n_expert] router logits (before softmax)
    const std::int32_t* ids = nullptr;   // [n][k] selected experts, selection order
    const float* weights = nullptr;      // [n][k] normalised weights
};

// Offline router-prediction experiment (task M2.3): the trunk layer `target` (= layer + 1) router applied
// to a hidden state that exists earlier than the true router input. Not part of the model's math.
//   variant 0: the residual H at the END of `layer` (= the input of layer `layer`+1)
//   variant 1: the residual H at the START of `layer` (= the output of layer `layer`-1, before the
//              PLE of `layer`, so two blocks before the target)
// In both cases: per-stream grouped RMSNorm with the target layer's hc_ffn norm, the target layer's hc_ffn
// low-rank mix (down, SiLU, up, sigmoid gate, mean over streams), then the target layer's router, i.e.
// exactly moe_forward's input path but skipping the blocks the state has not been through yet.
struct PredictTap {
    int layer = 0;                  // the state belongs to this layer (see the variants)
    int target = 0;                 // layer + 1: the layer whose experts are predicted
    int variant = 0;
    int pos0 = 0, n = 0;
    static constexpr int kMax = 16;
    const std::uint8_t* ids = nullptr;   // [n][kMax] expert ids by descending router logit (ties: lower id first)
};

struct Hooks {
    std::function<void(const PredictTap&)> predict;
    // Named tensor taps: "inp_hc" (il = -1), "mixer_out", "ffn_out", "l_last" (per layer,
    // plus the internal debug taps named after llama.cpp's graph tensors: "hc_mixed_attn", "hc_mixed_ffn",
    // "ffn_moe_logits", "ffn_moe_out" (routed experts only), and the GDN ones listed at gdn_forward;
    // width n_embd for mixer_out/ffn_out, hc*n_embd for l_last and inp_hc), "result_norm" (-1).
    // data is [n][width] row-major for the n tokens starting at position pos0.
    std::function<void(const char* name, int il, int pos0, int n, int width, const float* data)> tensor;
    std::function<void(const RoutingTap&)> routing;
};

struct Ctx {
    ThreadPool& pool;
    const ModelConfig& cfg;
    const Hooks* hooks = nullptr;
    // Round K, V and the indexer keys through F16 when they are stored, as llama.cpp's
    // default F16 caches do. Default off: the reference is F32 everywhere (architecture
    // spec section 6).
    bool kv_f16 = false;
};

// ---------------------------------------------------------------- hyper-connections

struct HcWeights {
    std::vector<float> norm;  // [hc*n_embd] gamma, viewed [n_embd, hc]
    Mat down;                 // [hc*n_embd -> hc_lr (+ hc inject rows)]
    Mat up;                   // [hc_lr -> hc*n_embd]
};

// H: [T][hc*n_embd] stream-major (H[t][s*n_embd + i]). a: [T][n_embd]. inj: [T][hc] or
// nullptr (the final head has no inject rows). Spec 3.4.
// il/pos0/tag only label the debug taps "hc_norm_<tag>", "hc_gate_<tag>", "hc_inject_<tag>" (tag != nullptr).
void hc_mix(Ctx& c, const HcWeights& w, const float* H, int T, float* a, float* inj,
            int il = -1, int pos0 = 0, const char* tag = nullptr);
// H[t][s][i] += 2*sigmoid(inj[t][s]) * y[t][i]
void hc_combine(Ctx& c, float* H, const float* y, const float* inj, int T);

// ---------------------------------------------------------------- PLE / engram

// Rows of the engram table for one token. prev1/prev2 are the tokens 1 and 2 positions
// back, or -1 when the position does not exist (sequence start). Ids below -1 are image tokens (core/image_ids.h) and
// count as <|image_pad|>. Spec 3.2. `rows` has
// ple_n_heads entries.
void ple_rows(const ModelConfig& cfg, std::int32_t tok, std::int32_t prev1, std::int32_t prev2,
              std::int64_t* rows);

struct PleWeights {
    Mat key;    // [n_embd -> hc*n_embd]
    Mat value;  // [n_embd -> n_embd]
    std::vector<float> norm_key, norm_query, norm_conv;  // [hc*n_embd]
    std::vector<float> conv1d;                           // [hc*n_embd][conv_kernel], tap 3 = current token
};
struct PleState {
    std::vector<float> hist;  // [(kernel-1)*ngram][hc*n_embd] oldest first (zeros at sequence start)
    void reset(const ModelConfig& cfg);
};
// E: [T][n_embd] engram vectors (head-major concat of the 16 rows). H: [T][hc*n_embd] in/out.
void ple_forward(Ctx& c, const PleWeights& w, PleState& st, const float* E, float* H, int T);

// ---------------------------------------------------------------- Gated DeltaNet

struct GdnWeights {
    Mat qkvz;                 // [n_embd -> conv_dim + inner] = [q | k | v | z]
    Mat beta_alpha;           // [n_embd -> 2*dt_rank] = [beta | alpha]
    Mat out;                  // [inner -> n_embd]
    std::vector<float> conv1d;  // [conv_dim][kernel], tap kernel-1 multiplies the current token
    std::vector<float> dt;      // [dt_rank]
    std::vector<float> a;       // [dt_rank] (= -exp(A_log))
    std::vector<float> norm;    // [d_state]
};
struct GdnState {
    std::vector<float> S;     // [dt_rank][d_state][d_state], transposed: M[c*D + i] = S[i][c]
    std::vector<float> conv;  // [conv_dim][kernel-1], oldest first
    void reset(const ModelConfig& cfg);
};
// il/pos0 are only used to label the debug taps ("linear_attn_qkvz", "conv_output_silu", "gate",
// "beta_sigmoid", "final_output"); they do not affect the result.
void gdn_forward(Ctx& c, const GdnWeights& w, GdnState& st, const float* a, int T, float* y, int il = -1, int pos0 = 0);

// One recurrence step of one head (spec 3.5): M[c*D+i] = S[i][c].
//   S *= exp(g);  d[c] = beta*(v[c] - sum_i S[i][c] k[i]);  S[i][c] += k[i] d[c];
//   out[c] = (sum_i S[i][c] q[i]) / sqrt(D)
void gdn_head_step(float* M, const float* q, const float* k, const float* v, float g, float beta,
                   float* out, int D);

// ---------------------------------------------------------------- Qwen Sparse Attention

struct QsaWeights {
    Mat q, k, v, o;          // q: [n_embd -> n_head*head_dim*2], k/v: [n_embd -> kv_total], o: [q_total -> n_embd]
    std::vector<float> q_norm, k_norm;      // [head_dim]
    Mat idx_q, idx_k;                       // [n_embd -> idx_n_head*idx_dim], [n_embd -> idx_dim]
    std::vector<float> idx_q_norm, idx_k_norm;  // [idx_dim]
};
struct QsaState {
    int n = 0;                       // tokens stored (cells 0..n-1)
    std::vector<float> K, V;         // [n][kv_total]
    std::vector<float> idx_raw;      // [n][idx_dim]
    std::vector<float> pooled;       // [n/kpool][idx_dim]
    std::vector<RopePos> rope;       // [n] rotary position of every token (the rank, unless the caller gave others)
    void reset() { n = 0; K.clear(); V.clear(); idx_raw.clear(); pooled.clear(); rope.clear(); }
};
// il selects the compress ratio (k-pool size). pos0 must equal st.n (single sequence).
// rope: [T] rotary positions of the tokens (images: docs/spec/qwen4exp_vision.md section 7.3); null: the ranks.
void qsa_forward(Ctx& c, const QsaWeights& w, QsaState& st, int il, const float* a, int pos0, int T, float* y, const RopePos* rope = nullptr);

// Cells attended by the token of rank `rank`: complete visible blocks nv = (rank+1)/kpool with
// `scores[0..nv)`; the min(nv, top_blocks) best blocks (score desc, block index asc on ties),
// as their member cells in ascending block order, followed by the tail ranks kpool*nv..rank.
// `picked` (optional) receives the chosen block indices ascending. Spec 3.6.2.
void qsa_select_cells(const float* scores, int rank, int kpool, int top_blocks,
                      std::vector<int>& cells, std::vector<int>* picked = nullptr);

// ---------------------------------------------------------------- MoE

struct MoeWeights {
    Mat router;                       // [n_embd -> n_expert]
    std::vector<float> shexp_gate;    // [n_embd]
    Mat gate_exps, up_exps, down_exps;  // plane() = one expert
    Mat sh_gate, sh_up, sh_down;
};
// Router: softmax over all experts, top-k (ties -> lower id), weights = P/max(sum, 2^-14).
void moe_route(const float* logits, int n_expert, int k, std::int32_t* ids, float* weights);
// a: [T][n_embd] -> y: [T][n_embd]
void moe_forward(Ctx& c, const MoeWeights& w, int il, int pos0, const float* a, int T, float* y);

} // namespace maavo::cpu::ref
