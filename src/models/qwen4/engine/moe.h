#pragma once
// Host side of the decode MoE kernels (src/models/qwen4/kernels/moe_gemv.hip, M3.1).
#include <cstddef>

#include "gpu/gemv.h"

namespace maavo::gpu {

// Per-expert weight pointers (device pointers into raw GGUF blocks: gate/up [512][2048], down [2048][512]).
// A device array of 256 of these stands in for the slot pool of the expert cache.
struct ExpertPtrsHost {
    const void* gate;
    const void* up;
    const void* down;
};

// Expert type combinations with an instantiated kernel (gate/up type, down type).
enum class MoeKind {
    IQ4XS_Q4K,     // UD-IQ4_XS trunk
    Q5K_Q5K,       // MTP block
    IQ2XXS_IQ2XS,  // UD-IQ2_XXS layers 0..23
    IQ2XS_IQ2S,    // layers 24..31
    IQ2S_IQ3XXS,   // layers 32..39
    IQ3XXS_IQ3S,   // UD-IQ3_XXS layers 0..23 (layers 24..31 are IQ4XS_Q4K)
    IQ3S_IQ4XS,    // UD-IQ3_XXS layers 32..39
};
// false when the (gate, up, down) ggml type ids have no instantiated MoE kernel
bool moe_kind_from_ggml(unsigned gate_id, unsigned up_id, unsigned down_id, MoeKind& out);

class MoeKernels {
public:
    MoeKernels();
    // Activation terms of the input xq/xm and of the intermediate quantization: 2 (default) or 1 (A/B). Must match quantize_x.
    void set_act_terms(int terms);
    // Workspace sizes for ntok tokens (padded to the instantiation's N).
    static std::size_t h_bytes(int ntok);
    static std::size_t part_bytes(int ntok);
    // x: quantized layer input (quantize_x of the F32 input). ids/wts: device [ntok*8], selection order.
    // out: device F32 [ntok][2048] = sum_k wts * expert output (shared expert and residual are not included).
    void run(MoeKind kind, const ExpertPtrsHost* experts, const int* ids, const float* wts, const void* xq,
             const void* xm, float* h, float* part, float* out, int ntok, hipStream_t s = nullptr, int rpw_gu = 1,
             int rpw_down = 1) const;
private:
    Launcher ops_{"moe_gemv"};
    int act_terms_ = 2;
};

} // namespace maavo::gpu
