#include "models/qwen4/ref/vision.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

#include "core/quant/types.h"

namespace maavo::cpu::ref {

namespace {

constexpr std::uint32_t kF32 = 0, kF16 = 1, kBF16 = 30;   // ggml type ids

float round_bf16(float x) { return quant::bf16_to_float(quant::float_to_bf16(x)); }

float gelu_tanh(float x) {
    constexpr float kSqrt2OverPi = 0.79788456080286535587989211986876f, kA = 0.044715f;
    return 0.5f * x * (1.0f + std::tanh(kSqrt2OverPi * x * (1.0f + kA * x * x)));
}
float gelu_erf(float x) {
    constexpr float kSqrt2Inv = 0.70710678118654752440084436210484f;
    return 0.5f * x * (1.0f + std::erf(x * kSqrt2Inv));
}

} // namespace

// ---------------------------------------------------------------- configuration

bool load_vision_config(const gguf::GgufFile& f, VisionConfig& cfg, std::string& error) {
    auto fail = [&](const std::string& m) { error = m; return false; };
    auto str_is = [&](const char* key, const char* want) {
        const auto s = f.kv_string(key);
        if (s && *s == want) return true;
        error = std::string("unsupported: ") + key + " is " + (s ? "'" + std::string(*s) + "'" : std::string("missing")) + ", expected '" + want + "'";
        return false;
    };
    if (!str_is("general.architecture", "clip") || !str_is("clip.projector_type", "qwen3vl_merger")) return false;

    VisionConfig c;
    const struct { const char* key; int* dst; } ints[] = {
        {"clip.vision.embedding_length", &c.n_embd},   {"clip.vision.feed_forward_length", &c.n_ff},
        {"clip.vision.block_count", &c.n_layer},       {"clip.vision.attention.head_count", &c.n_head},
        {"clip.vision.patch_size", &c.patch},          {"clip.vision.spatial_merge_size", &c.merge},
        {"clip.vision.projection_dim", &c.n_out},
    };
    for (const auto& e : ints) {
        const auto v = f.kv_u64(e.key);
        if (!v || *v == 0 || *v > 1000000) return fail(std::string(e.key) + " is missing or out of range");
        *e.dst = static_cast<int>(*v);
    }
    const gguf::Kv* eps = f.kv("clip.vision.attention.layer_norm_epsilon");
    if (!eps || !eps->as_f64()) return fail("clip.vision.attention.layer_norm_epsilon is missing or not a number");
    c.eps = static_cast<float>(*eps->as_f64());
    const struct { const char* key; std::array<float, 3>* dst; } arrs[] = {{"clip.vision.image_mean", &c.mean}, {"clip.vision.image_std", &c.std}};
    for (const auto& e : arrs) {
        const gguf::Kv* kv = f.kv(e.key);
        if (!kv || !kv->is_array() || !kv->arr.is_numeric() || kv->arr.count != 3) return fail(std::string(e.key) + " is missing or not an array of 3 numbers");
        for (int i = 0; i < 3; ++i) (*e.dst)[static_cast<std::size_t>(i)] = static_cast<float>(kv->arr.f64_at(static_cast<std::uint64_t>(i)));
    }
    for (float s : c.std) if (!(s > 0)) return fail("clip.vision.image_std has a value that is not positive");
    const gguf::Kv* gelu = f.kv("clip.use_gelu");
    if (!gelu || !gelu->as_bool() || !*gelu->as_bool()) return fail("unsupported: clip.use_gelu is missing or false");
    if (const gguf::Kv* ds = f.kv("clip.vision.is_deepstack_layers")) {
        if (!ds->is_array() || ds->arr.elem_type != gguf::KvType::Bool) return fail("clip.vision.is_deepstack_layers is not a bool array");
        for (std::uint64_t i = 0; i < ds->arr.count; ++i)
            if (ds->arr.data[i]) return fail("unsupported: deepstack output at vision layer " + std::to_string(i));
    }
    if (c.n_embd % c.n_head != 0 || c.head_dim() % 4 != 0) return fail("unsupported: head size " + std::to_string(c.n_embd) + " / " + std::to_string(c.n_head) + " does not suit the 2D rotary embedding");
    cfg = c;
    return true;
}

// ---------------------------------------------------------------- preprocessing

// Same arithmetic as llama.cpp's img_tool::calc_size_preserved_ratio (tools/mtmd/mtmd-image.cpp, MIT).
ImageSize vision_target_size(ImageSize in, int align, const PixelLimits& lim) {
    if (in.w <= 0 || in.h <= 0) throw std::runtime_error("image size " + std::to_string(in.w) + "x" + std::to_string(in.h) + " is not positive");
    if (align <= 0 || lim.min_pixels <= 0 || lim.max_pixels < lim.min_pixels) throw std::runtime_error("vision_target_size: invalid limits");
    const float f = static_cast<float>(align), w = static_cast<float>(in.w), h = static_cast<float>(in.h);
    auto floor_by = [&](float x) { return std::max(align, static_cast<int>(std::floor(x / f)) * align); };
    auto ceil_by = [&](float x) { return static_cast<int>(std::ceil(x / f)) * align; };
    auto round_by = [&](float x) { return std::max(align, static_cast<int>(std::nearbyint(x / f)) * align); };   // half to even
    ImageSize o{round_by(w), round_by(h)};
    const std::int64_t area = std::int64_t(o.w) * o.h;
    if (area > lim.max_pixels) {
        const float beta = std::sqrt(h * w / static_cast<float>(lim.max_pixels));
        o = {floor_by(w / beta), floor_by(h / beta)};
    } else if (area < lim.min_pixels) {
        const float beta = std::sqrt(static_cast<float>(lim.min_pixels) / (h * w));
        o = {ceil_by(w * beta), ceil_by(h * beta)};
    }
    return o;
}

void check_aspect_ratio(ImageSize in) {
    if (in.w <= 0 || in.h <= 0) throw std::runtime_error("image size " + std::to_string(in.w) + "x" + std::to_string(in.h) + " is not positive");
    if (std::max(in.w, in.h) > std::int64_t(200) * std::min(in.w, in.h))
        throw std::runtime_error("unsupported image: the aspect ratio of " + std::to_string(in.w) + "x" + std::to_string(in.h) + " is above 200:1");
}

namespace {

// Filter weights of one dimension. The method is Pillow's (src/libImaging/Resample.c, HPND licence), as llama.cpp uses
// it (tools/mtmd/mtmd-image.cpp, resize_pillow, MIT).
constexpr int kWeightBits = 22;

struct AxisFilter {
    int taps = 0;
    std::vector<int> first, count;       // per output pixel
    std::vector<std::int32_t> weight;    // out * taps
};

double cubic(double x) {
    constexpr double a = -0.5;
    x = std::fabs(x);
    if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    if (x < 2.0) return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
    return 0.0;
}

AxisFilter make_filter(int in, int out) {
    const double scale = static_cast<double>(in) / out, fscale = std::max(scale, 1.0), support = 2.0 * fscale, inv = 1.0 / fscale;
    AxisFilter f;
    f.taps = static_cast<int>(std::ceil(support)) * 2 + 1;
    f.first.resize(static_cast<std::size_t>(out));
    f.count.resize(static_cast<std::size_t>(out));
    f.weight.assign(static_cast<std::size_t>(out) * static_cast<std::size_t>(f.taps), 0);
    std::vector<double> w(static_cast<std::size_t>(f.taps));
    for (int o = 0; o < out; ++o) {
        const double center = (o + 0.5) * scale;
        const int lo = std::max(0, static_cast<int>(center - support + 0.5));
        const int n = std::min(in, static_cast<int>(center + support + 0.5)) - lo;
        double sum = 0;
        for (int i = 0; i < n; ++i) sum += w[static_cast<std::size_t>(i)] = cubic((i + lo - center + 0.5) * inv);
        for (int i = 0; i < n; ++i) {
            double v = w[static_cast<std::size_t>(i)];
            if (sum != 0.0) v /= sum;
            f.weight[static_cast<std::size_t>(o) * static_cast<std::size_t>(f.taps) + static_cast<std::size_t>(i)] =
                static_cast<std::int32_t>(v * (1 << kWeightBits) + (v < 0 ? -0.5 : 0.5));
        }
        f.first[static_cast<std::size_t>(o)] = lo;
        f.count[static_cast<std::size_t>(o)] = n;
    }
    return f;
}

std::uint8_t clip8(std::int32_t v) { return static_cast<std::uint8_t>(std::clamp(v >> kWeightBits, 0, 255)); }

// Filters along one axis: `lines` independent lines, neighbouring samples `step` values apart, `line_step` between lines.
// Each sample is `width` consecutive values that are filtered alike.
void filter_axis(const AxisFilter& f, const std::uint8_t* src, std::uint8_t* dst, int out, std::size_t lines, std::size_t src_line, std::size_t dst_line, std::size_t width) {
    std::vector<std::int32_t> acc(width);
    for (std::size_t l = 0; l < lines; ++l)
        for (int o = 0; o < out; ++o) {
            std::fill(acc.begin(), acc.end(), 1 << (kWeightBits - 1));
            const std::int32_t* w = f.weight.data() + static_cast<std::size_t>(o) * static_cast<std::size_t>(f.taps);
            const std::uint8_t* s = src + l * src_line + static_cast<std::size_t>(f.first[static_cast<std::size_t>(o)]) * width;
            for (int i = 0; i < f.count[static_cast<std::size_t>(o)]; ++i, s += width)
                for (std::size_t c = 0; c < width; ++c) acc[c] += s[c] * w[i];
            std::uint8_t* d = dst + l * dst_line + static_cast<std::size_t>(o) * width;
            for (std::size_t c = 0; c < width; ++c) d[c] = clip8(acc[c]);
        }
}

} // namespace

std::vector<std::uint8_t> resize_bicubic_rgb8(const std::uint8_t* rgb, ImageSize in, ImageSize out) {
    if (in.w <= 0 || in.h <= 0 || out.w <= 0 || out.h <= 0) throw std::runtime_error("resize: a size is not positive");
    // extreme aspect ratios: the size rule can exceed its own pixel limit there (spec section 3.1); same bound as llama.cpp
    if (out.w > 65536 || out.h > 65536) throw std::runtime_error("resize: target " + std::to_string(out.w) + "x" + std::to_string(out.h) + " is out of range (max 65536)");
    const std::size_t in_row = static_cast<std::size_t>(in.w) * 3, out_row = static_cast<std::size_t>(out.w) * 3;
    const std::size_t in_h = static_cast<std::size_t>(in.h), out_h = static_cast<std::size_t>(out.h);
    std::vector<std::uint8_t> a(rgb, rgb + in_row * in_h);
    if (out.w != in.w) {
        std::vector<std::uint8_t> b(out_row * in_h);
        filter_axis(make_filter(in.w, out.w), a.data(), b.data(), out.w, in_h, in_row, out_row, 3);
        a.swap(b);
    }
    if (out.h != in.h) {   // a whole row is one sample of out_row values
        std::vector<std::uint8_t> b(out_row * out_h);
        filter_axis(make_filter(in.h, out.h), a.data(), b.data(), out.h, 1, 0, 0, out_row);
        a.swap(b);
    }
    return a;
}

PreprocessedImage preprocess_image(const VisionConfig& cfg, const std::uint8_t* rgb, ImageSize in, const PixelLimits& lim) {
    PreprocessedImage p;
    p.size = vision_target_size(in, cfg.align(), lim);
    const std::vector<std::uint8_t> u8 = resize_bicubic_rgb8(rgb, in, p.size);
    p.pixels.resize(u8.size());
    for (std::size_t i = 0; i < u8.size(); ++i) p.pixels[i] = (static_cast<float>(u8[i]) / 255.0f - cfg.mean[i % 3]) / cfg.std[i % 3];
    p.grid_w = p.size.w / cfg.align();
    p.grid_h = p.size.h / cfg.align();
    return p;
}

// ---------------------------------------------------------------- positions

std::vector<PatchPos> patch_order(int patches_w, int patches_h, int merge) {
    if (merge <= 0 || patches_w <= 0 || patches_h <= 0 || patches_w % merge || patches_h % merge) throw std::runtime_error("patch grid is not a multiple of the merge size");
    std::vector<PatchPos> o;
    o.reserve(static_cast<std::size_t>(patches_w) * static_cast<std::size_t>(patches_h));
    for (int by = 0; by < patches_h; by += merge)
        for (int bx = 0; bx < patches_w; bx += merge)
            for (int dy = 0; dy < merge; ++dy)
                for (int dx = 0; dx < merge; ++dx) o.push_back({bx + dx, by + dy});
    return o;
}

std::vector<PosTap> position_taps(int count, int side) {
    // ggml_compute_forward_upscale_f32, bilinear with aligned corners (ggml/src/ggml-cpu/ops.cpp)
    std::vector<PosTap> t(static_cast<std::size_t>(count));
    const float sf = count > 1 && side > 1 ? static_cast<float>(count - 1) / static_cast<float>(side - 1) : static_cast<float>(count) / static_cast<float>(side);
    for (int i = 0; i < count; ++i) {
        const float x = static_cast<float>(i) / sf;
        const int fl = static_cast<int>(std::floor(x));
        const int i0 = std::clamp(fl, 0, side - 1), i1 = std::clamp(fl + 1, 0, side - 1);
        t[static_cast<std::size_t>(i)] = {i0, i1, std::clamp(x - static_cast<float>(i0), 0.0f, 1.0f)};
    }
    return t;
}

void interpolate_positions(const float* table, int side, int n, int patches_w, int patches_h, int merge, float* out) {
    const std::vector<PosTap> tx = position_taps(patches_w, side), ty = position_taps(patches_h, side);
    auto row = [&](int y, int x) { return table + (static_cast<std::size_t>(y) * static_cast<std::size_t>(side) + static_cast<std::size_t>(x)) * static_cast<std::size_t>(n); };
    for (const PatchPos& p : patch_order(patches_w, patches_h, merge)) {
        const PosTap &x = tx[static_cast<std::size_t>(p.x)], &y = ty[static_cast<std::size_t>(p.y)];
        const float *a = row(y.i0, x.i0), *b = row(y.i0, x.i1), *c = row(y.i1, x.i0), *d = row(y.i1, x.i1);
        for (int i = 0; i < n; ++i)
            out[i] = a[i] * (1 - x.d) * (1 - y.d) + b[i] * x.d * (1 - y.d) + c[i] * (1 - x.d) * y.d + d[i] * x.d * y.d;
        out += n;
    }
}

namespace {
inline void rotate_pair(float& a, float& b, float theta) {
    const float c = std::cos(theta), s = std::sin(theta), x0 = a, x1 = b;
    a = x0 * c - x1 * s;
    b = x0 * s + x1 * c;
}
} // namespace

void rope_vision(float* v, int dim, int y, int x, float base) {
    const int half = dim / 2, sect = dim / 4;
    const float step = std::pow(base, -2.0f / static_cast<float>(half));
    float ty = static_cast<float>(y), tx = static_cast<float>(x);
    for (int i = 0; i < sect; ++i, ty *= step, tx *= step) {
        rotate_pair(v[i], v[i + half], ty);
        rotate_pair(v[i + sect], v[i + sect + half], tx);
    }
}

std::vector<MropePos> image_token_positions(int grid_w, int grid_h, int pos0) {
    std::vector<MropePos> p;
    p.reserve(static_cast<std::size_t>(grid_w) * static_cast<std::size_t>(grid_h));
    for (int y = 0; y < grid_h; ++y)
        for (int x = 0; x < grid_w; ++x) p.push_back({pos0, pos0 + y, pos0 + x});
    return p;
}

int image_position_count(int grid_w, int grid_h) { return std::max(grid_w, grid_h); }

void rope_mrope(float* v, int n_rot, const MropePos& p, float freq_base) {
    const float step = std::pow(freq_base, -2.0f / static_cast<float>(n_rot));
    const int half = n_rot / 2;
    float th[3] = {static_cast<float>(p.t), static_cast<float>(p.h), static_cast<float>(p.w)};
    for (int i = 0; i < half; ++i) {
        rotate_pair(v[i], v[i + half], th[i % 3]);
        for (float& t : th) t *= step;
    }
}

// ---------------------------------------------------------------- encoder

std::unique_ptr<VisionEncoder> VisionEncoder::open(const gguf::GgufFile& f, const VisionOptions& opt, std::string& error) {
    std::unique_ptr<VisionEncoder> e(new VisionEncoder());
    e->opt_ = opt;
    if (!load_vision_config(f, e->cfg_, error)) return nullptr;
    VisionConfig& c = e->cfg_;
    std::size_t used = 0;
    auto get = [&](const std::string& name, std::array<std::uint64_t, 4> ne, bool f32) -> const gguf::TensorInfo& {
        const gguf::TensorInfo* t = f.find_tensor(name);
        if (!t) throw std::runtime_error("tensor " + name + " is missing");
        for (std::size_t i = 0; i < 4; ++i)
            if (t->ne[i] != ne[i]) throw std::runtime_error("tensor " + name + ": dimension " + std::to_string(i) + " is " + std::to_string(t->ne[i]) + ", expected " + std::to_string(ne[i]));
        if (!t->data || (f32 && t->type_id != kF32)) throw std::runtime_error("tensor " + name + ": unsupported type " + quant::type_name(t->type_id));
        ++used;
        return *t;
    };
    auto vec = [&](const std::string& name, int n) { return reinterpret_cast<const float*>(get(name, {static_cast<std::uint64_t>(n), 1, 1, 1}, true).data); };
    auto linear = [&](const std::string& name, int n_in, int n_out) {
        const gguf::TensorInfo& t = get(name + ".weight", {static_cast<std::uint64_t>(n_in), static_cast<std::uint64_t>(n_out), 1, 1}, false);
        if (n_in % 16 != 0) throw std::runtime_error("tensor " + t.name + ": input width is not a multiple of 16");
        return Linear{Mat::make(t.data, t.type_id, n_in, n_out), vec(name + ".bias", n_out)};
    };
    auto norm = [&](const std::string& name) { return Norm{vec(name + ".weight", c.n_embd), vec(name + ".bias", c.n_embd)}; };
    try {
        const std::uint64_t P = static_cast<std::uint64_t>(c.patch), E = static_cast<std::uint64_t>(c.n_embd);
        e->patch_w_[0] = reinterpret_cast<const float*>(get("v.patch_embd.weight", {P, P, 3, E}, true).data);
        e->patch_w_[1] = reinterpret_cast<const float*>(get("v.patch_embd.weight.1", {P, P, 3, E}, true).data);
        e->patch_b_ = vec("v.patch_embd.bias", c.n_embd);
        const gguf::TensorInfo* pt = f.find_tensor("v.position_embd.weight");
        const std::uint64_t rows = pt ? pt->ne[1] : 0;
        c.pos_side = static_cast<int>(std::lround(std::sqrt(static_cast<double>(rows))));
        if (rows == 0 || static_cast<std::uint64_t>(c.pos_side) * static_cast<std::uint64_t>(c.pos_side) != rows) throw std::runtime_error("tensor v.position_embd.weight is missing or not a square grid");
        e->pos_table_ = reinterpret_cast<const float*>(get("v.position_embd.weight", {E, rows, 1, 1}, true).data);
        for (int il = 0; il < c.n_layer; ++il) {
            const std::string b = "v.blk." + std::to_string(il) + ".";
            Layer l;
            l.ln1 = norm(b + "ln1");
            l.ln2 = norm(b + "ln2");
            l.qkv = linear(b + "attn_qkv", c.n_embd, 3 * c.n_embd);
            l.out = linear(b + "attn_out", c.n_embd, c.n_embd);
            l.up = linear(b + "ffn_up", c.n_embd, c.n_ff);
            l.down = linear(b + "ffn_down", c.n_ff, c.n_embd);
            e->layers_.push_back(l);
        }
        e->post_ln_ = norm("v.post_ln");
        const int merged = c.n_embd * c.merge * c.merge;
        e->mm0_ = linear("mm.0", merged, merged);
        e->mm2_ = linear("mm.2", merged, c.n_out);
        // A tensor this code does not know would mean a different graph: refuse instead of ignoring it.
        if (used != f.tensors().size()) throw std::runtime_error("unsupported: the file has " + std::to_string(f.tensors().size()) + " tensors, the encoder uses " + std::to_string(used));
    } catch (const std::exception& ex) {
        error = ex.what();
        return nullptr;
    }
    return e;
}

void VisionEncoder::linear(ThreadPool& pool, const Linear& l, const float* x, int n, float* y) const {
    std::vector<float> xr;
    if (opt_.numerics == VisionNumerics::GgmlCpu && (l.w.type == kBF16 || l.w.type == kF16)) {
        const bool bf = l.w.type == kBF16;
        xr.resize(static_cast<std::size_t>(n) * static_cast<std::size_t>(l.w.n_in));
        pool.parallel_for(static_cast<std::int64_t>(xr.size()), 1 << 16, [&](std::int64_t b, std::int64_t e, int) {
            for (std::int64_t i = b; i < e; ++i) xr[static_cast<std::size_t>(i)] = bf ? round_bf16(x[i]) : round_f16(x[i]);
        });
        x = xr.data();
    }
    matmul(pool, l.w, x, l.w.n_in, nullptr, n, y, l.w.n_out);
    pool.parallel_for(n, 64, [&](std::int64_t b, std::int64_t e, int) {
        for (std::int64_t t = b; t < e; ++t) {
            float* r = y + t * l.w.n_out;
            for (std::int64_t i = 0; i < l.w.n_out; ++i) r[i] += l.b[i];
        }
    });
}

void VisionEncoder::layer_norm(ThreadPool& pool, const Norm& l, const float* x, int n, float* y) const {
    const int d = cfg_.n_embd;
    pool.parallel_for(n, 64, [&](std::int64_t b, std::int64_t e, int) {
        for (std::int64_t t = b; t < e; ++t) {
            const float* in = x + t * d;
            float* o = y + t * d;
            double sum = 0, sq = 0;
            for (int i = 0; i < d; ++i) sum += in[i];
            const float mean = static_cast<float>(sum / d);
            for (int i = 0; i < d; ++i) { const float v = in[i] - mean; sq += static_cast<double>(v) * v; }
            const float scale = 1.0f / std::sqrt(static_cast<float>(sq / d) + cfg_.eps);
            for (int i = 0; i < d; ++i) o[i] = (in[i] - mean) * scale * l.w[i] + l.b[i];
        }
    });
}

void VisionEncoder::gelu(ThreadPool& pool, float* x, std::int64_t n, bool erf) const {
    const bool table = opt_.numerics == VisionNumerics::GgmlCpu && !erf;   // ggml's F32 GELU reads an F16 table for |x| < 10
    pool.parallel_for(n, 1 << 14, [&](std::int64_t b, std::int64_t e, int) {
        for (std::int64_t i = b; i < e; ++i) {
            const float v = x[i];
            if (erf) x[i] = gelu_erf(v);
            else if (!table) x[i] = gelu_tanh(v);
            else if (v <= -10.0f) x[i] = 0.0f;
            else if (v < 10.0f) x[i] = round_f16(gelu_tanh(round_f16(v)));
        }
    });
}

void VisionEncoder::attention(ThreadPool& pool, const Layer& l, const std::vector<PatchPos>& pos, const float* x, float* y) const {
    const int n = static_cast<int>(pos.size()), E = cfg_.n_embd, H = cfg_.n_head, D = cfg_.head_dim();
    const std::size_t N = static_cast<std::size_t>(n), Es = static_cast<std::size_t>(E), Ds = static_cast<std::size_t>(D);
    std::vector<float> qkv(N * Es * 3);
    linear(pool, l.qkv, x, n, qkv.data());
    const bool f16 = opt_.numerics == VisionNumerics::GgmlCpu && opt_.kv_f16;
    // K and V by dimension (E rows of n values), so that the scores of a query and the weighted sums run over contiguous rows
    std::vector<float> K(N * Es), V(N * Es);
    pool.parallel_for(n, 16, [&](std::int64_t b, std::int64_t e, int) {
        for (std::int64_t t = b; t < e; ++t) {
            float* q = qkv.data() + static_cast<std::size_t>(t) * Es * 3;
            float* k = q + E;
            const float* v = k + E;
            const PatchPos p = pos[static_cast<std::size_t>(t)];
            for (int h = 0; h < H; ++h) {
                rope_vision(q + h * D, D, p.y, p.x, cfg_.rope_base);
                rope_vision(k + h * D, D, p.y, p.x, cfg_.rope_base);
            }
            for (std::size_t i = 0; i < Es; ++i) {
                K[i * N + static_cast<std::size_t>(t)] = f16 ? round_f16(k[i]) : k[i];
                V[i * N + static_cast<std::size_t>(t)] = f16 ? round_f16(v[i]) : v[i];
            }
        }
    });
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    std::vector<float> o(N * Es);
    pool.parallel_for(static_cast<std::int64_t>(n) * H, 8, [&](std::int64_t b, std::int64_t e, int) {
        std::vector<float> s(N);
        for (std::int64_t j = b; j < e; ++j) {
            const std::size_t h = static_cast<std::size_t>(j / n), t = static_cast<std::size_t>(j % n);
            const float* q = qkv.data() + t * Es * 3 + h * Ds;
            std::fill(s.begin(), s.end(), 0.0f);
            for (std::size_t d = 0; d < Ds; ++d) {
                const float qd = q[d];
                const float* k = K.data() + (h * Ds + d) * N;
                for (std::size_t i = 0; i < N; ++i) s[i] += qd * k[i];
            }
            for (float& v : s) v *= scale;
            softmax_inplace(s.data(), n);
            for (std::size_t d = 0; d < Ds; ++d) o[t * Es + h * Ds + d] = dot_f32(s.data(), V.data() + (h * Ds + d) * N, n);
        }
    });
    linear(pool, l.out, o.data(), n, y);
}

std::vector<float> VisionEncoder::encode(ThreadPool& pool, const PreprocessedImage& img, const Tap& tap) const {
    const VisionConfig& c = cfg_;
    const int P = c.patch, E = c.n_embd, W = img.size.w, gw = W / P, gh = img.size.h / P;
    if (W <= 0 || W % c.align() || img.size.h % c.align() || img.pixels.size() != static_cast<std::size_t>(W) * static_cast<std::size_t>(img.size.h) * 3)
        throw std::runtime_error("encode: the image is not preprocessed (size " + std::to_string(W) + "x" + std::to_string(img.size.h) + ")");
    const std::vector<PatchPos> pos = patch_order(gw, gh, c.merge);
    const int n = static_cast<int>(pos.size());
    const std::size_t Es = static_cast<std::size_t>(E), cells = static_cast<std::size_t>(n) * Es;

    // Patch embedding: both temporal kernels see the same still image. A kernel is [3][P][P], the patch vector likewise.
    const int pd = 3 * P * P;
    std::vector<float> h(cells), y(cells), pe(cells);
    pool.parallel_for(n, 16, [&](std::int64_t b, std::int64_t e, int) {
        std::vector<float> v(static_cast<std::size_t>(pd));
        for (std::int64_t t = b; t < e; ++t) {
            const PatchPos p = pos[static_cast<std::size_t>(t)];
            std::size_t k = 0;
            for (int ch = 0; ch < 3; ++ch)
                for (int yy = 0; yy < P; ++yy)
                    for (int xx = 0; xx < P; ++xx) {
                        const float px = img.pixels[(static_cast<std::size_t>(p.y * P + yy) * static_cast<std::size_t>(W) + static_cast<std::size_t>(p.x * P + xx)) * 3 + static_cast<std::size_t>(ch)];
                        v[k++] = opt_.numerics == VisionNumerics::GgmlCpu ? round_f16(px) : px;
                    }
            for (int o = 0; o < E; ++o) {
                const std::size_t w = static_cast<std::size_t>(o) * static_cast<std::size_t>(pd);
                h[static_cast<std::size_t>(t) * Es + static_cast<std::size_t>(o)] = dot_f32(v.data(), patch_w_[0] + w, pd) + dot_f32(v.data(), patch_w_[1] + w, pd) + patch_b_[o];
            }
        }
    });
    if (tap) tap("patch_embed", -1, h.data(), n, E);
    interpolate_positions(pos_table_, c.pos_side, E, gw, gh, c.merge, pe.data());
    if (tap) tap("pos_embed", -1, pe.data(), n, E);
    for (std::size_t i = 0; i < cells; ++i) h[i] += pe[i];

    std::vector<float> nrm(cells), up(static_cast<std::size_t>(n) * static_cast<std::size_t>(c.n_ff));
    for (int il = 0; il < c.n_layer; ++il) {
        const Layer& l = layers_[static_cast<std::size_t>(il)];
        layer_norm(pool, l.ln1, h.data(), n, nrm.data());
        attention(pool, l, pos, nrm.data(), y.data());
        for (std::size_t i = 0; i < cells; ++i) h[i] += y[i];
        layer_norm(pool, l.ln2, h.data(), n, nrm.data());
        linear(pool, l.up, nrm.data(), n, up.data());
        gelu(pool, up.data(), static_cast<std::int64_t>(up.size()), false);
        linear(pool, l.down, up.data(), n, y.data());
        for (std::size_t i = 0; i < cells; ++i) h[i] += y[i];
        if (tap) tap("layer_out", il, h.data(), n, E);
    }
    layer_norm(pool, post_ln_, h.data(), n, nrm.data());
    if (tap) tap("post_ln", -1, nrm.data(), n, E);

    // Merger: the merge^2 patches of a block are consecutive rows, so the reshape is only a view.
    const int m = n / (c.merge * c.merge);
    std::vector<float> a(cells), out(static_cast<std::size_t>(m) * static_cast<std::size_t>(c.n_out));
    linear(pool, mm0_, nrm.data(), m, a.data());
    gelu(pool, a.data(), static_cast<std::int64_t>(a.size()), opt_.merger_gelu == MergerGelu::Erf);
    linear(pool, mm2_, a.data(), m, out.data());
    return out;
}

// ---------------------------------------------------------------- comparison

EmbeddingDiff compare_embeddings(const float* a, const float* b, int rows, int cols) {
    if (rows <= 0 || cols <= 0) throw std::runtime_error("compare: empty input");
    EmbeddingDiff r;
    r.min_cosine = std::numeric_limits<double>::infinity();
    double ab = 0, aa = 0, bb = 0, sum = 0;
    auto cosine = [](double xy, double xx, double yy) { return xx > 0 && yy > 0 ? xy / std::sqrt(xx * yy) : (xx == yy ? 1.0 : 0.0); };
    for (int t = 0; t < rows; ++t) {
        double tab = 0, taa = 0, tbb = 0;
        for (int i = 0; i < cols; ++i) {
            const double x = *a++, y = *b++;
            if (!std::isfinite(x) || !std::isfinite(y)) throw std::runtime_error("compare: a value is not finite (row " + std::to_string(t) + ", column " + std::to_string(i) + ")");
            const double d = std::fabs(x - y);
            r.max_abs = std::max(r.max_abs, d);
            sum += d;
            tab += x * y; taa += x * x; tbb += y * y;
        }
        r.min_cosine = std::min(r.min_cosine, cosine(tab, taa, tbb));
        ab += tab; aa += taa; bb += tbb;
    }
    const double n = static_cast<double>(rows) * cols;
    r.mean_abs = sum / n;
    r.cosine = cosine(ab, aa, bb);
    r.ref_rms = std::sqrt(bb / n);
    return r;
}

} // namespace maavo::cpu::ref
