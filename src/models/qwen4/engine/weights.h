#pragma once
// The weights and caches of a block as they lie on the device. Engine::open fills them in; the kernels read them where they are.
#include "gpu/gemv.h"
#include "models/qwen4/engine/moe.h"

namespace maavo::engine {

// A matrix [rows][cols] in the format of the model file
struct Lin {
    enum Kind { Quant, F32, BF16 } kind = Quant;
    gpu::WType wt = gpu::WType::Q8_0;   // of kind Quant
    const void* w = nullptr;
    int rows = 0, cols = 0;
};

// A hyper-connection: the norm of the four streams, and the two projections that make their gates
struct HcW {
    const float* norm = nullptr;
    Lin down, up;
};

struct LayerW {
    HcW hc_attn, hc_ffn;
    // GDN or QSA
    bool gdn = false;
    Lin qkvz, beta_alpha, ssm_out;
    const float *conv1d = nullptr, *dt = nullptr, *A = nullptr, *ssm_norm = nullptr;
    int gdn_index = -1;                        // place among the GDN blocks (Recurrent)
    Lin q, k, v, o, idx_q, idx_k;
    const float *q_norm = nullptr, *k_norm = nullptr, *idx_q_norm = nullptr, *idx_k_norm = nullptr;
    _Float16 *Kc = nullptr, *Vc = nullptr;     // the KV cache [pos][512]; int8 with EngineOptions::kv_int8,
    _Float16 *Ks = nullptr, *Vs = nullptr;     // and then the scales of its rows [pos][2]
    _Float16 *idxraw = nullptr, *pooled = nullptr;
    // experts
    Lin router, sh_gate, sh_up, sh_down;
    const float* shexp_gate = nullptr;
    gpu::MoeKind moe_kind = gpu::MoeKind::IQ4XS_Q4K;
    const gpu::ExpertPtrsHost* experts = nullptr;   // device table [256]
    // PLE injection
    bool has_ple = false;
    Lin ple_key, ple_value;
    const float *ple_nk = nullptr, *ple_nq = nullptr, *ple_nc = nullptr, *ple_conv = nullptr;
};

} // namespace maavo::engine
