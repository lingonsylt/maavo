#include "models/qwen4/engine/moe.h"

#include <cstdio>
#include <stdexcept>

namespace maavo::gpu {
namespace {
// mirrors MoeParams in moe_gemv.hip
struct MoeParamsHost {
    const ExpertPtrsHost* experts;
    const int* ids;
    const float* wts;
    const void* xq;
    const void* xm;
    float* h;
    float* part;
    float* out;
    std::size_t rowbytes_gu, rowbytes_down;
    int ntok, rows_gu, cols_gu, rows_down, cols_down, lrow_gu, lrow_down, terms;
};
} // namespace

struct KindInfo { MoeKind kind; const char* name; WType gu, down; };
const KindInfo kKinds[] = {
    {MoeKind::IQ4XS_Q4K, "iq4xs_q4k", WType::IQ4_XS, WType::Q4_K},
    {MoeKind::Q5K_Q5K, "q5k_q5k", WType::Q5_K, WType::Q5_K},
    {MoeKind::IQ2XXS_IQ2XS, "iq2xxs_iq2xs", WType::IQ2_XXS, WType::IQ2_XS},
    {MoeKind::IQ2XS_IQ2S, "iq2xs_iq2s", WType::IQ2_XS, WType::IQ2_S},
    {MoeKind::IQ2S_IQ3XXS, "iq2s_iq3xxs", WType::IQ2_S, WType::IQ3_XXS},
    {MoeKind::IQ3XXS_IQ3S, "iq3xxs_iq3s", WType::IQ3_XXS, WType::IQ3_S},
    {MoeKind::IQ3S_IQ4XS, "iq3s_iq4xs", WType::IQ3_S, WType::IQ4_XS},
};
const KindInfo& kind_info(MoeKind k) {
    for (const auto& i : kKinds)
        if (i.kind == k) return i;
    throw std::logic_error("bad MoeKind");
}

bool moe_kind_from_ggml(unsigned g, unsigned u, unsigned d, MoeKind& out) {
    if (g != u) return false;
    for (const auto& i : kKinds)
        if (wtype_info(i.gu).ggml_id == g && wtype_info(i.down).ggml_id == d) { out = i.kind; return true; }
    return false;
}

MoeKernels::MoeKernels() = default;

void MoeKernels::set_act_terms(int terms) {
    if (terms != 1 && terms != 2) throw std::invalid_argument("act terms must be 1 or 2");
    act_terms_ = terms;
}

std::size_t MoeKernels::h_bytes(int ntok) { return std::size_t(8) * ntok * padded_tokens(ntok) * 512 * 4; }
std::size_t MoeKernels::part_bytes(int ntok) { return std::size_t(8) * ntok * padded_tokens(ntok) * 2048 * 4; }

void MoeKernels::run(MoeKind kind, const ExpertPtrsHost* experts, const int* ids, const float* wts, const void* xq,
                     const void* xm, float* h, float* part, float* out, int ntok, hipStream_t s, int rpw_gu,
                     int rpw_down) const {
    const int N = padded_tokens(ntok);
    const KindInfo& ki = kind_info(kind);
    const WTypeInfo& gu = wtype_info(ki.gu);
    const WTypeInfo& dn = wtype_info(ki.down);
    MoeParamsHost p{};
    p.experts = experts; p.ids = ids; p.wts = wts; p.xq = xq; p.xm = xm; p.h = h; p.part = part; p.out = out;
    p.rows_gu = 512; p.cols_gu = 2048; p.rows_down = 2048; p.cols_down = 512; p.ntok = ntok;
    p.rowbytes_gu = std::size_t(p.cols_gu / gu.block_elems) * gu.block_bytes;
    p.rowbytes_down = std::size_t(p.cols_down / dn.block_elems) * dn.block_bytes;
    p.lrow_gu = GemvKernels::lrow_log2(ki.gu, p.cols_gu);
    p.lrow_down = GemvKernels::lrow_log2(ki.down, p.cols_down);
    p.terms = act_terms_;
    const char* nm = ki.name;
    char name[96];
    void* argv[1] = {&p};
    const int pairs = 8 * ntok;

    std::snprintf(name, sizeof name, "moe_gu_%s_n%d_r%d", nm, N, rpw_gu);
    int rows_per_wg = 8 * (32 >> p.lrow_gu) * rpw_gu;
    MAAVO_HIP(hipModuleLaunchKernel(mod_.function(name), (p.rows_gu + rows_per_wg - 1) / rows_per_wg, pairs, 1, 256, 1, 1,
                                    0, s, argv, nullptr));
    std::snprintf(name, sizeof name, "moe_down_%s_n%d_r%d", nm, N, rpw_down);
    rows_per_wg = 8 * (32 >> p.lrow_down) * rpw_down;
    MAAVO_HIP(hipModuleLaunchKernel(mod_.function(name), (p.rows_down + rows_per_wg - 1) / rows_per_wg, pairs, 1, 256, 1, 1,
                                    0, s, argv, nullptr));
    struct { MoeParamsHost p; int N; } cb{p, N};
    void* argv2[2] = {&cb.p, &cb.N};
    MAAVO_HIP(hipModuleLaunchKernel(mod_.function("moe_combine"), (p.rows_down + 255) / 256, ntok, 1, 256, 1, 1, 0, s,
                                    argv2, nullptr));
}

} // namespace maavo::gpu
