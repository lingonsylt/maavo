// CPU reference of the vision path (task M11.1): preprocessing, positions, token counts and a tiny synthetic encoder.
// No model file is needed; the comparison with llama.cpp on the real file is scripts/study/m11_1_parity.sh.
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "core/image_span.h"
#include "models/qwen4/ref/vision.h"
#include "gguf_writer.h"
#include "test_framework.h"

using namespace maavo;
using namespace maavo::cpu::ref;
using maavo_tests::SynthGguf;
using maavo_tests::TempDir;

namespace {

VisionConfig real_shape() {   // the values of the model's mmproj that preprocessing needs
    VisionConfig c;
    c.patch = 16; c.merge = 2;
    c.mean = {0.5f, 0.5f, 0.5f}; c.std = {0.5f, 0.5f, 0.5f};
    return c;
}

void check_size(ImageSize in, ImageSize want, const PixelLimits& lim) {
    const ImageSize got = vision_target_size(in, 32, lim);
    CHECK_EQ(got.w, want.w);
    CHECK_EQ(got.h, want.h);
}

} // namespace

MAAVO_TEST(vision_target_size_and_token_counts) {
    const PixelLimits lim = PixelLimits::llama_cpp(real_shape());
    CHECK_EQ(lim.min_pixels, std::int64_t(8192));
    CHECK_EQ(lim.max_pixels, std::int64_t(2166784));
    check_size({512, 512}, {512, 512}, lim);        // 256 tokens
    check_size({768, 768}, {768, 768}, lim);        // 576
    check_size({640, 427}, {640, 416}, lim);        // 20 x 13 = 260
    check_size({800, 300}, {800, 288}, lim);        // 25 x 9 = 225
    check_size({250, 900}, {256, 896}, lim);        // 8 x 28 = 224
    check_size({333, 517}, {320, 512}, lim);        // 10 x 16 = 160
    check_size({1000, 50}, {992, 64}, lim);         // 31 x 2 = 62
    check_size({40, 30}, {128, 96}, lim);           // below the minimum: 4 x 3 = 12
    check_size({2400, 1600}, {1792, 1184}, lim);    // above the maximum: 56 x 37 = 2072
    // halves round to the even multiple: 1.5 -> 2, 2.5 -> 2, 14.5 -> 14
    check_size({48, 464}, {64, 448}, lim);
    check_size({80, 464}, {64, 448}, lim);
    // the vendor's limits differ from llama.cpp's
    const PixelLimits ven = PixelLimits::vendor(real_shape());
    CHECK_EQ(ven.min_pixels, std::int64_t(65536));
    CHECK_EQ(ven.max_pixels, std::int64_t(16777216));
    check_size({40, 30}, {320, 224}, ven);
    check_size({2400, 1600}, {2400, 1600}, ven);
    // every size in a sweep is aligned and inside the limits
    for (int w = 20; w < 5000; w += 173)
        for (int h = 20; h < 5000; h += 191) {
            const ImageSize s = vision_target_size({w, h}, 32, lim);
            CHECK(s.w % 32 == 0 && s.h % 32 == 0 && s.w > 0 && s.h > 0);
            const std::int64_t a = std::int64_t(s.w) * s.h;
            CHECK(a >= lim.min_pixels && (a <= lim.max_pixels || s.w == 32 || s.h == 32));
        }
    bool threw = false;
    try { vision_target_size({0, 10}, 32, lim); } catch (const std::exception&) { threw = true; }
    CHECK(threw);
}

MAAVO_TEST(vision_resize_bicubic) {
    // same size: bytes unchanged
    std::vector<std::uint8_t> img(5 * 4 * 3);
    for (std::size_t i = 0; i < img.size(); ++i) img[i] = static_cast<std::uint8_t>(i * 37 + 11);
    CHECK(resize_bicubic_rgb8(img.data(), {5, 4}, {5, 4}) == img);
    // a constant image stays constant in both directions (the weights sum to one)
    std::vector<std::uint8_t> flat(31 * 17 * 3);
    for (std::size_t i = 0; i < flat.size(); ++i) flat[i] = static_cast<std::uint8_t>(i % 3 == 0 ? 255 : i % 3 == 1 ? 7 : 128);
    for (const ImageSize out : {ImageSize{64, 32}, ImageSize{8, 5}, ImageSize{31, 40}}) {
        const auto r = resize_bicubic_rgb8(flat.data(), {31, 17}, out);
        CHECK_EQ(r.size(), static_cast<std::size_t>(out.w) * static_cast<std::size_t>(out.h) * 3);
        for (std::size_t i = 0; i < r.size(); ++i) CHECK_EQ(static_cast<int>(r[i]), static_cast<int>(flat[i % 3]));
    }
    // 2 -> 1: both samples weigh 1/2; 127.5 rounds up. The same along the other axis.
    const std::uint8_t two[6] = {0, 10, 100, 255, 20, 101};
    for (const bool wide : {true, false}) {
        const auto r = resize_bicubic_rgb8(two, wide ? ImageSize{2, 1} : ImageSize{1, 2}, {1, 1});
        CHECK_EQ(static_cast<int>(r[0]), 128);
        CHECK_EQ(static_cast<int>(r[1]), 15);
        CHECK_EQ(static_cast<int>(r[2]), 101);
    }
    // 2 -> 4, by hand: first output sample at 0.25, distances 0.25 and 1.25 from the inputs, cubic with a = -0.5
    // gives 0.8671875 and -0.0703125; normalized by their sum 0.796875: 1.088235 and -0.088235. Inputs 100 and 200:
    // 91.18; second sample at 0.75 (distances 0.25, 0.75): 0.8671875, 0.2265625 -> 120.71. The rest is symmetric.
    const std::uint8_t ramp[6] = {100, 100, 100, 200, 200, 200};
    const auto r = resize_bicubic_rgb8(ramp, {2, 1}, {4, 1});
    CHECK_EQ(static_cast<int>(r[0]), 91);
    CHECK_EQ(static_cast<int>(r[3]), 121);
    CHECK_EQ(static_cast<int>(r[6]), 179);
    CHECK_EQ(static_cast<int>(r[9]), 209);
}

MAAVO_TEST(vision_preprocess_normalizes_and_counts) {
    std::vector<std::uint8_t> img(128 * 96 * 3);
    for (std::size_t i = 0; i < img.size(); ++i) img[i] = static_cast<std::uint8_t>(i % 256);
    const VisionConfig c = real_shape();
    const PreprocessedImage p = preprocess_image(c, img.data(), {128, 96}, PixelLimits::llama_cpp(c));
    CHECK(p.size == (ImageSize{128, 96}));
    CHECK_EQ(p.grid_w, 4);
    CHECK_EQ(p.grid_h, 3);
    CHECK_EQ(p.n_tokens(), 12);
    CHECK_EQ(p.pixels[0], -1.0f);
    CHECK_EQ(p.pixels[255], 1.0f);
    CHECK_EQ(p.pixels[51], (51.0f / 255.0f - 0.5f) / 0.5f);
}

MAAVO_TEST(vision_product_limits) {
    const PixelLimits lim = PixelLimits::product(real_shape());
    CHECK_EQ(lim.min_pixels, std::int64_t(64 * 1024));
    CHECK_EQ(lim.max_pixels, std::int64_t(2116 * 1024));
    check_size({40, 30}, {320, 224}, lim);   // b = sqrt(65536 / 1200) = 7.39: 295.6 x 221.7, rounded up
    check_aspect_ratio({20000, 100});        // exactly 200:1
    check_aspect_ratio({100, 20000});
    for (const ImageSize s : {ImageSize{20001, 100}, ImageSize{1, 201}, ImageSize{0, 10}}) {
        bool threw = false;
        try { check_aspect_ratio(s); } catch (const std::exception&) { threw = true; }
        CHECK(threw);
    }
}

MAAVO_TEST(vision_patch_order_is_merge_blocks) {
    const auto o = patch_order(4, 4, 2);
    const int want[16][2] = {{0, 0}, {1, 0}, {0, 1}, {1, 1}, {2, 0}, {3, 0}, {2, 1}, {3, 1}, {0, 2}, {1, 2}, {0, 3}, {1, 3}, {2, 2}, {3, 2}, {2, 3}, {3, 3}};
    CHECK_EQ(o.size(), std::size_t(16));
    for (std::size_t i = 0; i < 16; ++i) { CHECK_EQ(o[i].x, want[i][0]); CHECK_EQ(o[i].y, want[i][1]); }
}

MAAVO_TEST(vision_position_table_interpolation) {
    // table value = 10 * y + x (first column) and a constant (second): bilinear interpolation reproduces a plane exactly
    const int side = 3;
    std::vector<float> table;
    for (int y = 0; y < side; ++y)
        for (int x = 0; x < side; ++x) { table.push_back(static_cast<float>(10 * y + x)); table.push_back(4.0f); }
    std::vector<float> out(6 * 4 * 2);
    interpolate_positions(table.data(), side, 2, 6, 4, 2, out.data());   // corners aligned: step 2/5 in x, 2/3 in y
    const auto o = patch_order(6, 4, 2);
    for (std::size_t i = 0; i < o.size(); ++i) {
        CHECK(std::fabs(out[2 * i] - (10.0 * o[i].y * 2.0 / 3.0 + o[i].x * 2.0 / 5.0)) < 1e-5);
        CHECK(std::fabs(out[2 * i + 1] - 4.0f) < 1e-6f);
    }
    // a grid of the table's own size gives the table back
    std::vector<float> t4(16), o4(16);
    for (std::size_t i = 0; i < 16; ++i) t4[i] = std::sin(static_cast<float>(i));
    interpolate_positions(t4.data(), 4, 1, 4, 4, 2, o4.data());
    const auto p4 = patch_order(4, 4, 2);
    for (std::size_t i = 0; i < 16; ++i) CHECK_EQ(o4[i], t4[static_cast<std::size_t>(p4[i].y * 4 + p4[i].x)]);
}

MAAVO_TEST(vision_rope_uses_y_then_x) {
    // dim 8: pairs (0,4), (1,5) turn with y, (2,6), (3,7) with x; frequencies 1 and 10000^(-1/2) = 0.01
    float v[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    rope_vision(v, 8, 3, 5, 10000.0f);
    const double ang[4] = {3.0, 0.03, 5.0, 0.05};
    for (int i = 0; i < 4; ++i) {
        const double a = i + 1, b = i + 5, c = std::cos(ang[i]), s = std::sin(ang[i]);
        CHECK(std::fabs(v[i] - (a * c - b * s)) < 1e-5);
        CHECK(std::fabs(v[i + 4] - (a * s + b * c)) < 1e-5);
    }
}

MAAVO_TEST(vision_text_positions_mrope) {
    const auto p = image_token_positions(3, 2, 100);
    CHECK_EQ(p.size(), std::size_t(6));
    for (int i = 0; i < 6; ++i) {
        CHECK_EQ(p[static_cast<std::size_t>(i)].t, 100);
        CHECK_EQ(p[static_cast<std::size_t>(i)].h, 100 + i / 3);
        CHECK_EQ(p[static_cast<std::size_t>(i)].w, 100 + i % 3);
    }
    CHECK_EQ(image_position_count(3, 2), 3);
    CHECK_EQ(image_position_count(2, 28), 28);
    // equal components: the text model's ordinary rotary embedding, bit for bit
    std::vector<float> a(96), b;
    for (std::size_t i = 0; i < a.size(); ++i) a[i] = std::cos(static_cast<float>(i) * 0.7f);
    b = a;
    rope_neox(a.data(), 64, 1234, 1e7f);
    rope_mrope(b.data(), 64, {1234, 1234, 1234}, 1e7f);
    CHECK(std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
    // pair i turns with t, h, w for i % 3 = 0, 1, 2
    std::vector<float> u(64, 0.0f);
    for (std::size_t i = 0; i < 32; ++i) u[i] = 1.0f;
    rope_mrope(u.data(), 64, {7, 11, 13}, 1e7f);
    const double pos[3] = {7, 11, 13};
    for (std::size_t i = 0; i < 32; ++i) {
        const double th = pos[i % 3] * std::pow(1e7, -static_cast<double>(i) / 32.0);
        CHECK(std::fabs(u[i] - std::cos(th)) < 1e-5 && std::fabs(u[i + 32] - std::sin(th)) < 1e-5);
    }
}

// Images in a sequence (core/image_span.h): text, 3 x 2 tokens at rank 5, 4 text tokens, 2 x 5 tokens at rank 15, text
MAAVO_TEST(vision_image_spans) {
    const std::vector<ImageSpan> im = {{5, 3, 2, 77}, {15, 2, 5, 78}};
    std::vector<RopePos> want;
    int pos = 0;
    auto text = [&](int n) { for (int i = 0; i < n; ++i, ++pos) want.push_back({pos, pos, pos}); };
    auto image = [&](int nx, int ny) {
        const auto p = image_token_positions(nx, ny, pos);
        want.insert(want.end(), p.begin(), p.end());
        pos += image_position_count(nx, ny);
    };
    text(5); image(3, 2); text(4); image(2, 5); text(9);
    for (int r = 0; r < static_cast<int>(want.size()); ++r) {
        CHECK(rope_position(im, r) == want[static_cast<std::size_t>(r)]);
        CHECK(rope_position({}, r) == (RopePos{r, r, r}));
    }
    CHECK(image_token_fits(im, 4, 9) && !image_token_fits(im, 4, -2) && !image_token_fits(im, 4, -1));
    CHECK(image_token_fits(im, 15, image_token_id(78, 0)) && image_token_fits(im, 24, image_token_id(78, 9)) && !image_token_fits(im, 24, image_token_id(78, 8)) && !image_token_fits(im, 15, 9));
    for (const auto& [n, left] : {std::pair{40, 2}, {16, 2}, {15, 1}, {6, 1}, {5, 0}, {0, 0}}) {
        std::vector<ImageSpan> t = im;
        trim_images(t, n);
        CHECK_EQ(t.size(), static_cast<std::size_t>(left));
    }
    // the engram hash sees <|image_pad|> at every image position, for the token and as a predecessor; -1 stays "no token"
    CHECK(engram_token(-2) == kImagePadId && engram_token(INT32_MIN) == kImagePadId && engram_token(-1) == -1 && engram_token(0) == 0);
}

MAAVO_TEST(vision_compare_embeddings) {
    const float a[4] = {1, 0, 0, 2}, b[4] = {1, 0, 1, 1};
    const EmbeddingDiff d = compare_embeddings(a, b, 2, 2);
    CHECK_EQ(d.max_abs, 1.0);
    CHECK_EQ(d.mean_abs, 0.5);
    CHECK(std::fabs(d.min_cosine - std::sqrt(0.5)) < 1e-12);
    CHECK(std::fabs(d.cosine - 3.0 / std::sqrt(15.0)) < 1e-12);
    bool threw = false;
    const float n[1] = {std::nanf("")};
    try { compare_embeddings(n, n, 1, 1); } catch (const std::exception&) { threw = true; }
    CHECK(threw);
}

// ---------------------------------------------------------------- synthetic encoder

namespace {

constexpr int tE = 16, tFF = 32, tH = 2, tP = 4, tM = 2, tOut = 8, tL = 2, tSide = 3;

struct Tiny {
    std::map<std::string, std::vector<float>> t;
    SynthGguf g;

    void add(const std::string& name, std::vector<std::uint64_t> dims, float scale) {
        std::size_t n = 1;
        for (std::uint64_t d : dims) n *= static_cast<std::size_t>(d);
        std::vector<float> v(n);
        static std::mt19937 rng(5);
        std::normal_distribution<float> nd(0.0f, scale);
        for (float& x : v) x = nd(rng);
        auto& dst = g.add_tensor(name, 0, dims);
        std::memcpy(dst.data.data(), v.data(), n * sizeof(float));
        t[name] = std::move(v);
    }
    explicit Tiny(const char* projector = "qwen3vl_merger", bool deepstack = false) {
        g.kv_str("general.architecture", "clip");
        g.kv_str("clip.projector_type", projector);
        g.kv_u32("clip.vision.embedding_length", tE);
        g.kv_u32("clip.vision.feed_forward_length", tFF);
        g.kv_u32("clip.vision.block_count", tL);
        g.kv_u32("clip.vision.attention.head_count", tH);
        g.kv_u32("clip.vision.patch_size", tP);
        g.kv_u32("clip.vision.spatial_merge_size", tM);
        g.kv_u32("clip.vision.projection_dim", tOut);
        g.kv_f32("clip.vision.attention.layer_norm_epsilon", 1e-6f);
        g.kv_arr<float>("clip.vision.image_mean", 6, {0.5f, 0.4f, 0.3f});
        g.kv_arr<float>("clip.vision.image_std", 6, {0.5f, 0.25f, 0.2f});
        g.kv_bool("clip.use_gelu", true);
        g.kv_arr_bool("clip.vision.is_deepstack_layers", {false, deepstack});
        add("v.patch_embd.weight", {tP, tP, 3, tE}, 0.1f);
        add("v.patch_embd.weight.1", {tP, tP, 3, tE}, 0.1f);
        add("v.patch_embd.bias", {tE}, 0.1f);
        add("v.position_embd.weight", {tE, tSide * tSide}, 0.3f);
        for (int l = 0; l < tL; ++l) {
            const std::string b = "v.blk." + std::to_string(l) + ".";
            for (const char* n : {"ln1", "ln2"}) { add(b + n + ".weight", {tE}, 1.0f); add(b + n + ".bias", {tE}, 0.1f); }
            linear(b + "attn_qkv", tE, 3 * tE);
            linear(b + "attn_out", tE, tE);
            linear(b + "ffn_up", tE, tFF);
            linear(b + "ffn_down", tFF, tE);
        }
        add("v.post_ln.weight", {tE}, 1.0f);
        add("v.post_ln.bias", {tE}, 0.1f);
        linear("mm.0", 4 * tE, 4 * tE);
        linear("mm.2", 4 * tE, tOut);
    }
    void linear(const std::string& n, int in, int out) {
        add(n + ".weight", {static_cast<std::uint64_t>(in), static_cast<std::uint64_t>(out)}, 1.0f / std::sqrt(static_cast<float>(in)));
        add(n + ".bias", {static_cast<std::uint64_t>(out)}, 0.1f);
    }
};

// The spec's formulas once more, in double, without any of the reference's code: patches are kept in raster order and
// only the merger looks at blocks.
using Vec = std::vector<double>;
std::vector<Vec> naive_encode(const std::map<std::string, std::vector<float>>& t, const std::vector<float>& px, int W, int H, bool erf) {
    const int gw = W / tP, gh = H / tP, n = gw * gh;
    auto lin = [&](const std::string& name, const Vec& x) {
        const auto &w = t.at(name + ".weight"), &b = t.at(name + ".bias");
        Vec y(b.size());
        for (std::size_t o = 0; o < y.size(); ++o) {
            y[o] = b[o];
            for (std::size_t i = 0; i < x.size(); ++i) y[o] += double(w[o * x.size() + i]) * x[i];
        }
        return y;
    };
    auto norm = [&](const std::string& name, const Vec& x) {
        const auto &w = t.at(name + ".weight"), &b = t.at(name + ".bias");
        double m = 0, v = 0;
        for (double a : x) m += a / double(x.size());
        for (double a : x) v += (a - m) * (a - m) / double(x.size());
        Vec y(x.size());
        for (std::size_t i = 0; i < x.size(); ++i) y[i] = (x[i] - m) / std::sqrt(v + 1e-6) * w[i] + b[i];
        return y;
    };
    auto act = [](double x, bool e) { return e ? 0.5 * x * std::erfc(-x / std::sqrt(2.0)) : 0.5 * x * (1 + std::tanh(std::sqrt(2 / std::acos(-1.0)) * (x + 0.044715 * x * x * x))); };
    std::vector<Vec> h(static_cast<std::size_t>(n), Vec(tE));
    const auto &w0 = t.at("v.patch_embd.weight"), &w1 = t.at("v.patch_embd.weight.1"), &pb = t.at("v.patch_embd.bias"), &pt = t.at("v.position_embd.weight");
    for (int y = 0; y < gh; ++y)
        for (int x = 0; x < gw; ++x)
            for (int e = 0; e < tE; ++e) {
                double s = pb[static_cast<std::size_t>(e)];
                for (int c = 0; c < 3; ++c)
                    for (int j = 0; j < tP; ++j)
                        for (int i = 0; i < tP; ++i) {
                            const std::size_t k = static_cast<std::size_t>(((e * 3 + c) * tP + j) * tP + i);
                            s += (double(w0[k]) + w1[k]) * px[static_cast<std::size_t>(((y * tP + j) * W + x * tP + i) * 3 + c)];
                        }
                const double fy = double(y) * (tSide - 1) / (gh - 1), fx = double(x) * (tSide - 1) / (gw - 1);
                for (int r = 0; r < tSide; ++r)
                    for (int q = 0; q < tSide; ++q)   // hat functions: the bilinear weights of every table row
                        s += std::max(0.0, 1 - std::fabs(fy - r)) * std::max(0.0, 1 - std::fabs(fx - q)) * pt[static_cast<std::size_t>((r * tSide + q) * tE + e)];
                h[static_cast<std::size_t>(y * gw + x)][static_cast<std::size_t>(e)] = s;
            }
    const int D = tE / tH;
    for (int l = 0; l < tL; ++l) {
        const std::string b = "v.blk." + std::to_string(l) + ".";
        std::vector<Vec> qkv;
        for (int i = 0; i < n; ++i) {
            Vec a = lin(b + "attn_qkv", norm(b + "ln1", h[static_cast<std::size_t>(i)]));
            for (int part = 0; part < 2; ++part)   // q and k
                for (int hd = 0; hd < tH; ++hd)
                    for (int j = 0; j < D / 2; ++j) {
                        const int coord = j < D / 4 ? i / gw : i % gw;
                        const double th = coord * std::pow(10000.0, -double(j % (D / 4)) / (D / 4));
                        double &p = a[static_cast<std::size_t>(part * tE + hd * D + j)], &q = a[static_cast<std::size_t>(part * tE + hd * D + j + D / 2)];
                        const double p0 = p, q0 = q;
                        p = p0 * std::cos(th) - q0 * std::sin(th);
                        q = p0 * std::sin(th) + q0 * std::cos(th);
                    }
            qkv.push_back(a);
        }
        for (int i = 0; i < n; ++i) {
            Vec o(tE, 0.0);
            for (int hd = 0; hd < tH; ++hd) {
                Vec s(static_cast<std::size_t>(n));
                double z = 0;
                for (int j = 0; j < n; ++j) {
                    double d = 0;
                    for (int k = 0; k < D; ++k) d += qkv[static_cast<std::size_t>(i)][static_cast<std::size_t>(hd * D + k)] * qkv[static_cast<std::size_t>(j)][static_cast<std::size_t>(tE + hd * D + k)];
                    z += s[static_cast<std::size_t>(j)] = std::exp(d / std::sqrt(double(D)));
                }
                for (int j = 0; j < n; ++j)
                    for (int k = 0; k < D; ++k) o[static_cast<std::size_t>(hd * D + k)] += s[static_cast<std::size_t>(j)] / z * qkv[static_cast<std::size_t>(j)][static_cast<std::size_t>(2 * tE + hd * D + k)];
            }
            const Vec r = lin(b + "attn_out", o);
            Vec& hi = h[static_cast<std::size_t>(i)];
            for (std::size_t k = 0; k < r.size(); ++k) hi[k] += r[k];
            Vec u = lin(b + "ffn_up", norm(b + "ln2", hi));
            for (double& v : u) v = act(v, false);
            const Vec f = lin(b + "ffn_down", u);
            for (std::size_t k = 0; k < f.size(); ++k) hi[k] += f[k];
        }
    }
    std::vector<Vec> out;
    for (int y = 0; y < gh; y += 2)
        for (int x = 0; x < gw; x += 2) {
            Vec m;
            for (const int p : {y * gw + x, y * gw + x + 1, (y + 1) * gw + x, (y + 1) * gw + x + 1}) {
                const Vec a = norm("v.post_ln", h[static_cast<std::size_t>(p)]);
                m.insert(m.end(), a.begin(), a.end());
            }
            Vec a = lin("mm.0", m);
            for (double& v : a) v = act(v, erf);
            out.push_back(lin("mm.2", a));
        }
    return out;
}

std::string open_error(const Tiny& t, const TempDir& dir) {
    std::string err;
    const auto f = gguf::GgufFile::open(t.g.write(dir.path, "tiny", 1)[0], err);
    CHECK(f != nullptr);
    CHECK(VisionEncoder::open(*f, {}, err) == nullptr);
    return err;
}

} // namespace

MAAVO_TEST(vision_encoder_matches_naive_double_implementation) {
    TempDir dir;
    const Tiny tiny;
    std::string err;
    const auto f = gguf::GgufFile::open(tiny.g.write(dir.path, "tiny", 1)[0], err);
    CHECK(f != nullptr);
    std::vector<std::uint8_t> rgb(24 * 16 * 3);   // 6 x 4 patches, 3 x 2 tokens
    std::mt19937 rng(9);
    for (std::uint8_t& v : rgb) v = static_cast<std::uint8_t>(rng() & 255);
    for (const bool erf : {false, true}) {
        VisionOptions opt;
        opt.merger_gelu = erf ? MergerGelu::Erf : MergerGelu::Tanh;
        const auto enc = VisionEncoder::open(*f, opt, err);
        if (!enc) throw mft::CheckFailure(err);
        CHECK_EQ(enc->config().pos_side, tSide);
        const PreprocessedImage p = preprocess_image(enc->config(), rgb.data(), {24, 16}, PixelLimits::from_tokens(enc->config(), 1, 100));
        CHECK_EQ(p.n_tokens(), 6);
        ThreadPool one(1), four(4);
        int taps = 0;
        const std::vector<float> e = enc->encode(one, p, [&](const char*, int, const float*, int rows, int cols) { ++taps; CHECK_EQ(rows, 24); CHECK_EQ(cols, tE); });
        CHECK_EQ(taps, 3 + tL);
        CHECK(e == enc->encode(four, p));   // independent of the thread count
        const auto want = naive_encode(tiny.t, p.pixels, 24, 16, erf);
        CHECK_EQ(e.size(), want.size() * tOut);
        for (std::size_t i = 0; i < e.size(); ++i) CHECK(std::fabs(e[i] - want[i / tOut][i % tOut]) < 2e-5);
    }
}

MAAVO_TEST(vision_encoder_refuses_unknown_files) {
    TempDir dir;
    CHECK(open_error(Tiny("mlp"), dir).find("clip.projector_type") != std::string::npos);
    CHECK(open_error(Tiny("qwen3vl_merger", true), dir).find("deepstack") != std::string::npos);
    Tiny extra;
    extra.add("v.pre_ln.weight", {tE}, 1.0f);
    CHECK(open_error(extra, dir).find("tensors") != std::string::npos);
    Tiny missing;
    missing.g.tensors().back().name = "mm.2.other";
    CHECK(open_error(missing, dir).find("mm.2.bias") != std::string::npos);
}
