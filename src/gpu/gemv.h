#pragma once
// Host side of the decode-path quantized GEMV kernels (M3.1): module loading, kernel selection,
// launch geometry. Device code: src/kernels/hip/gemv_*.hip, quantize_x.hip.
//
//   y[n][row] = sum_col W[row][col] * x[n][col]   for n < ntok (1..8), F32 output, F32 accumulation.
//
// Weights stay in raw GGUF block layout (pack v0). Activations are quantized to int8 per 32-block
// first (quantize_x), once per x and shared by every GEMV that reads it.
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "gpu/hip_check.h"
#include "gpu/module.h"

namespace maavo::gpu {

enum class WType { Q8_0, Q5_K, Q6_K, IQ4_XS, Q4_K, IQ3_XXS, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_S };

struct WTypeInfo {
    WType type;
    const char* name;        // "q8_0": suffix of the kernel/module names
    unsigned ggml_id;        // GGUF tensor type id
    int block_elems;
    int block_bytes;
    int lanes_per_block;     // LPB of the device policy
};
const WTypeInfo& wtype_info(WType t);
// false for a ggml type id without a decode kernel (the caller must fail loudly)
bool wtype_from_ggml(unsigned ggml_id, WType& out);

// Activation storage (two-term int8, M2.4): term t of token n is "virtual token" 2n+t:
// int8 q[ntok][2][cols] and 8-byte meta {float d; int16 s0, s1;}[ntok][2][cols/32].
struct XMetaHost {
    float d;
    std::int16_t s0, s1;
};
static_assert(sizeof(XMetaHost) == 8, "XMeta layout");
inline std::size_t xq_bytes(int ntok, int cols) { return std::size_t(ntok) * 2 * cols; }
inline std::size_t xmeta_bytes(int ntok, int cols) { return std::size_t(ntok) * 2 * (cols / 32) * sizeof(XMetaHost); }

// Launch geometry tunables. rpw = rows per row slot (x registers are reused across them),
// ks = waves splitting the columns of the same rows (needs >= 16 lanes per row).
struct GemvConfig {
    int rpw = 1;
    int ks = 1;
};

// Padded token count of the instantiation that serves `ntok` (1, 2, 4 or 8).
int padded_tokens(int ntok);

class GemvKernels {
public:
    GemvKernels();   // loads all embedded modules (throws if one is missing)

    // Activation terms used by quantize_x and gemv: 2 (default, two-term int8) or 1 (single-term A/B).
    // The same value must be used for quantize_x and the kernels that read its output.
    void set_act_terms(int terms);
    int act_terms() const { return act_terms_; }

    // x: device F32 [ntok][cols]; writes xq/xm. cols % 32 == 0.
    void quantize_x(const float* x, void* xq, void* xm, int cols, int ntok, hipStream_t s = nullptr) const;

    // y: device F32 [ntok][y_stride]. w: row-major raw GGUF blocks, row_bytes = cols/block_elems*block_bytes.
    // cfg == nullptr uses default_config(). Throws if the shape or config is unsupported.
    void gemv(WType t, const void* w, int rows, int cols, const void* xq, const void* xm, float* y, int ntok,
              hipStream_t s = nullptr, const GemvConfig* cfg = nullptr, int y_stride = 0) const;

    GemvConfig default_config(WType t, int rows, int cols, int ntok) const;
    // true if an instantiation exists for (t, padded n, cfg)
    bool has_config(WType t, int ntok, const GemvConfig& cfg) const;
    // Geometry used by gemv() (exposed for the benchmark's reports).
    static int lrow_log2(WType t, int cols);

    const Module& module(const std::string& name) const { return *modules_.at(name); }

private:
    int act_terms_ = 2;
    std::map<std::string, std::unique_ptr<Module>> modules_;
    mutable std::map<std::string, Kernel> kernels_;   // those launched so far
    const Kernel& find(WType t, int npad, const GemvConfig& cfg) const;
};

} // namespace maavo::gpu
