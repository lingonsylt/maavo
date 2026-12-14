#include "gpu/gemv.h"

#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace maavo::gpu {

namespace {

// Mirrors maavo_dev::GemvParams in src/kernels/hip/gemv_common.h (checked by static_assert on the size).
struct GemvParamsHost {
    const void* w;
    const void* xq;
    const void* xm;
    float* y;
    std::size_t row_bytes;
    int rows, cols, ntok, y_stride, lrow_log2, terms;
};
static_assert(sizeof(GemvParamsHost) == 64, "GemvParams layout");

constexpr int kWaves = 8;

const WTypeInfo kTypes[] = {
    {WType::Q8_0, "q8_0", 8, 32, 34, 2},
    {WType::Q5_K, "q5_k", 13, 256, 176, 8},
    {WType::Q6_K, "q6_k", 14, 256, 210, 4},
    {WType::IQ4_XS, "iq4_xs", 23, 256, 136, 8},
    {WType::Q4_K, "q4_k", 12, 256, 144, 8},
    {WType::IQ3_XXS, "iq3_xxs", 18, 256, 98, 8},
    {WType::IQ2_XXS, "iq2_xxs", 16, 256, 66, 8},
    {WType::IQ2_XS, "iq2_xs", 17, 256, 74, 8},
    {WType::IQ2_S, "iq2_s", 22, 256, 82, 8},
    {WType::IQ3_S, "iq3_s", 21, 256, 110, 8},
};

std::string kernel_name(WType t, int npad, const GemvConfig& c) {
    char buf[96];
    std::snprintf(buf, sizeof buf, "gemv_%s_n%d_r%d_k%d", wtype_info(t).name, npad, c.rpw, c.ks);
    return buf;
}

} // namespace

const WTypeInfo& wtype_info(WType t) {
    for (const auto& i : kTypes)
        if (i.type == t) return i;
    throw std::logic_error("wtype_info: bad type");
}

bool wtype_from_ggml(unsigned id, WType& out) {
    for (const auto& i : kTypes)
        if (i.ggml_id == id) { out = i.type; return true; }
    return false;
}

int padded_tokens(int n) {
    if (n < 1 || n > 8) throw std::invalid_argument("ntok must be 1..8");
    return n == 1 ? 1 : n == 2 ? 2 : n <= 4 ? 4 : 8;
}

GemvKernels::GemvKernels() {
    for (const auto& i : kTypes) {
        const std::string name = std::string("gemv_") + i.name;
        modules_[name] = std::make_unique<Module>(name);
    }
    modules_["quantize_x"] = std::make_unique<Module>("quantize_x");
}

void GemvKernels::set_act_terms(int terms) {
    if (terms != 1 && terms != 2) throw std::invalid_argument("act terms must be 1 or 2");
    act_terms_ = terms;
}

int GemvKernels::lrow_log2(WType t, int cols) {
    const WTypeInfo& ti = wtype_info(t);
    if (cols % ti.block_elems) throw std::invalid_argument("cols is not a multiple of the block size");
    const int lanes = (cols / ti.block_elems) * ti.lanes_per_block;
    if (lanes & (lanes - 1) && lanes < 32)
        throw std::invalid_argument("unsupported shape: lanes per row is not a power of two");
    if (lanes >= 32) {
        if (lanes % 32) throw std::invalid_argument("unsupported shape: lanes per row not a multiple of 32");
        return 5;
    }
    int l = 0;
    while ((1 << l) < lanes) ++l;
    return l;
}

hipFunction_t GemvKernels::find(WType t, int npad, const GemvConfig& cfg) const {
    const std::string name = kernel_name(t, npad, cfg);
    auto it = fn_cache_.find(name);
    if (it != fn_cache_.end()) return it->second;
    const Module& m = *modules_.at(std::string("gemv_") + wtype_info(t).name);
    if (!m.has_function(name.c_str()))
        throw std::runtime_error("unavailable: kernel " + name + " is not instantiated");
    hipFunction_t f = m.function(name.c_str());
    fn_cache_[name] = f;
    return f;
}

bool GemvKernels::has_config(WType t, int ntok, const GemvConfig& cfg) const {
    const Module& m = *modules_.at(std::string("gemv_") + wtype_info(t).name);
    return m.has_function(kernel_name(t, padded_tokens(ntok), cfg).c_str());
}

GemvConfig GemvKernels::default_config(WType t, int rows, int cols, int ntok) const {
    (void)t; (void)rows; (void)cols; (void)ntok;
    GemvConfig c;
    c.rpw = 2;
    c.ks = 1;
    return c;
}

void GemvKernels::quantize_x(const float* x, void* xq, void* xm, int cols, int ntok, hipStream_t s) const {
    if (cols % 32) throw std::invalid_argument("quantize_x: cols % 32 != 0");
    const Kernel<const float*, void*, void*, int, int, int> k(*modules_.at("quantize_x"), "quantize_x");
    const long long groups = (long long)(cols / 32) * ntok;           // 8 lanes each
    const int threads = 256;
    long long blocks = (groups * 8 + threads - 1) / threads;
    if (blocks > 4096) blocks = 4096;
    k.launch(dim3((unsigned)blocks), dim3(threads), 0, s, x, xq, xm, cols, ntok, act_terms_);
}

void GemvKernels::gemv(WType t, const void* w, int rows, int cols, const void* xq, const void* xm, float* y,
                       int ntok, hipStream_t s, const GemvConfig* cfg, int y_stride) const {
    const int npad = padded_tokens(ntok);
    const WTypeInfo& ti = wtype_info(t);
    const GemvConfig c = cfg ? *cfg : default_config(t, rows, cols, ntok);
    const int ll = lrow_log2(t, cols);
    if (c.ks > 1 && ll < 4) throw std::invalid_argument("ks > 1 needs at least 16 lanes per row");
    hipFunction_t f = find(t, npad, c);
    GemvParamsHost p;
    p.w = w;
    p.xq = xq;
    p.xm = xm;
    p.y = y;
    p.row_bytes = std::size_t(cols / ti.block_elems) * ti.block_bytes;
    p.rows = rows;
    p.cols = cols;
    p.ntok = ntok;
    p.y_stride = y_stride ? y_stride : rows;
    p.lrow_log2 = ll;
    p.terms = act_terms_;
    const int rs = 32 >> ll;
    const int rows_per_wg = (kWaves / c.ks) * rs * c.rpw;
    const unsigned grid = (unsigned)((rows + rows_per_wg - 1) / rows_per_wg);
    void* argv[1] = {&p};
    MAAVO_HIP(hipModuleLaunchKernel(f, grid, 1, 1, kWaves * 32, 1, 1, 0, s, argv, nullptr));
}

} // namespace maavo::gpu
