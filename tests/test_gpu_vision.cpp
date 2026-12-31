// Vision encoder on the GPU (M11.2) against the CPU reference, on small random models. No model file is needed.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "core/quant/dequant.h"
#include "cpu/ref/ops.h"
#include "models/qwen4/ref/vision.h"
#include "models/qwen4/engine/vision_gpu.h"
#include "gguf_writer.h"
#include "test_framework.h"

#include "gpu/device.h"

using namespace maavo;
using namespace maavo::cpu::ref;
using maavo_tests::SynthGguf;
using maavo_tests::TempDir;

namespace {

// Same head size as the real model. The FFN width is no multiple of 64 (as in the real model), and no output width of a product is a multiple of 128.
struct Shape {
    int embd = 576, ff = 304, heads = 8, patch = 8, layers = 2, side = 5, out = 40;
    float qkv = 1.0f;               // scale of the q, k, v weights: large values give sharp attention
    std::uint32_t matrix = 30;      // ggml type of the matrices (30 BF16, 1 F16, 0 F32)
};

std::unique_ptr<gguf::GgufFile> write_model(const Shape& s, const TempDir& dir) {
    SynthGguf g;
    std::mt19937 rng(17);
    auto add = [&](const std::string& name, std::vector<std::uint64_t> dims, float scale, std::uint32_t type) {
        std::size_t n = 1;
        for (std::uint64_t d : dims) n *= static_cast<std::size_t>(d);
        std::normal_distribution<float> nd(0.0f, scale);
        auto& t = g.add_tensor(name, type, dims);
        for (std::size_t i = 0; i < n; ++i) {
            const float x = nd(rng);
            if (type == 0) { std::memcpy(t.data.data() + 4 * i, &x, 4); continue; }
            const std::uint16_t b = type == 30 ? quant::float_to_bf16(x) : quant::float_to_half(x);
            std::memcpy(t.data.data() + 2 * i, &b, 2);
        }
    };
    auto u = [](int v) { return static_cast<std::uint64_t>(v); };
    auto linear = [&](const std::string& n, int in, int out, float scale = 1.0f) {
        add(n + ".weight", {u(in), u(out)}, scale / std::sqrt(static_cast<float>(in)), s.matrix);
        add(n + ".bias", {u(out)}, 0.1f, 0);
    };
    g.kv_str("general.architecture", "clip");
    g.kv_str("clip.projector_type", "qwen3vl_merger");
    g.kv_u32("clip.vision.embedding_length", static_cast<std::uint32_t>(s.embd));
    g.kv_u32("clip.vision.feed_forward_length", static_cast<std::uint32_t>(s.ff));
    g.kv_u32("clip.vision.block_count", static_cast<std::uint32_t>(s.layers));
    g.kv_u32("clip.vision.attention.head_count", static_cast<std::uint32_t>(s.heads));
    g.kv_u32("clip.vision.patch_size", static_cast<std::uint32_t>(s.patch));
    g.kv_u32("clip.vision.spatial_merge_size", 2);
    g.kv_u32("clip.vision.projection_dim", static_cast<std::uint32_t>(s.out));
    g.kv_f32("clip.vision.attention.layer_norm_epsilon", 1e-6f);
    g.kv_arr<float>("clip.vision.image_mean", 6, {0.5f, 0.5f, 0.5f});
    g.kv_arr<float>("clip.vision.image_std", 6, {0.5f, 0.5f, 0.5f});
    g.kv_bool("clip.use_gelu", true);
    for (const char* n : {"v.patch_embd.weight", "v.patch_embd.weight.1"}) add(n, {u(s.patch), u(s.patch), 3, u(s.embd)}, 0.1f, 0);
    add("v.patch_embd.bias", {u(s.embd)}, 0.1f, 0);
    add("v.position_embd.weight", {u(s.embd), u(s.side * s.side)}, 0.3f, 0);
    for (int l = 0; l < s.layers; ++l) {
        const std::string b = "v.blk." + std::to_string(l) + ".";
        for (const char* n : {"ln1", "ln2"}) { add(b + n + ".weight", {u(s.embd)}, 1.0f, 0); add(b + n + ".bias", {u(s.embd)}, 0.1f, 0); }
        linear(b + "attn_qkv", s.embd, 3 * s.embd, s.qkv);
        linear(b + "attn_out", s.embd, s.embd);
        linear(b + "ffn_up", s.embd, s.ff);
        linear(b + "ffn_down", s.ff, s.embd);
    }
    add("v.post_ln.weight", {u(s.embd)}, 1.0f, 0);
    add("v.post_ln.bias", {u(s.embd)}, 0.1f, 0);
    linear("mm.0", 4 * s.embd, 4 * s.embd);
    linear("mm.2", 4 * s.embd, s.out);
    std::string err;
    auto f = gguf::GgufFile::open(g.write(dir.path, "vision", 1)[0], err);
    if (!f) throw mft::CheckFailure(err);
    return f;
}

PreprocessedImage random_image(const VisionConfig& c, int grid_w, int grid_h) {
    const ImageSize size{grid_w * c.align(), grid_h * c.align()};
    std::vector<std::uint8_t> rgb(static_cast<std::size_t>(size.w) * static_cast<std::size_t>(size.h) * 3);
    std::mt19937 rng(static_cast<unsigned>(grid_w * 100 + grid_h));
    for (std::uint8_t& v : rgb) v = static_cast<std::uint8_t>(rng() & 255);
    return preprocess_image(c, rgb.data(), size, PixelLimits::from_tokens(c, 1, 1 << 20));
}

std::unique_ptr<engine::VisionGpu> open_gpu(const gguf::GgufFile& f, MergerGelu gelu = MergerGelu::Erf) {
    engine::VisionGpuOptions o;
    o.merger_gelu = gelu;
    std::string err;
    auto v = engine::VisionGpu::open(f, o, err);
    if (!v) throw mft::CheckFailure(err);
    return v;
}

// Grids: 1 x 2 .. several 128-row tiles; 4 x tokens is no multiple of 16 in most of them.
const std::vector<std::pair<int, int>> kGrids = {{1, 2}, {3, 3}, {8, 4}, {5, 9}, {1, 40}, {23, 9}, {24, 23}};

// Every grid: errors of the GPU encoder and of the CPU code with the same number formats (F16 inputs of the matrix products, F16 K and V), both against the F32
// reference. The second is the size of the rounding errors that the model itself allows.
struct GridErrors { EmbeddingDiff gpu, rounding; };
std::vector<GridErrors> compare_all(const Shape& s, MergerGelu gelu) {
    TempDir dir;
    const auto f = write_model(s, dir);
    std::string err;
    VisionOptions exact, rounded;
    exact.merger_gelu = rounded.merger_gelu = gelu;
    rounded.numerics = VisionNumerics::GgmlCpu;
    const auto cpu = VisionEncoder::open(*f, exact, err), cpu16 = VisionEncoder::open(*f, rounded, err);
    if (!cpu || !cpu16) throw mft::CheckFailure(err);
    const auto enc = open_gpu(*f, gelu);
    ThreadPool pool(4);
    std::vector<GridErrors> r;
    for (const auto& [gw, gh] : kGrids) {
        const PreprocessedImage p = random_image(cpu->config(), gw, gh);
        const std::vector<float> want = cpu->encode(pool, p), w16 = cpu16->encode(pool, p);
        gpu::DeviceBuffer mem(enc->required_bytes(p.n_tokens()));
        const float* got = enc->encode(p, mem.data(), mem.size());
        r.push_back({compare_embeddings(got, want.data(), p.n_tokens(), s.out), compare_embeddings(w16.data(), want.data(), p.n_tokens(), s.out)});
        const EmbeddingDiff &d = r.back().gpu, &e = r.back().rounding;
        std::printf("    %2d x %2d: mean_abs / rms %.3g, worst token cosine %.9f (rounding alone: %.3g, %.9f)\n", gw, gh, d.mean_abs / d.ref_rms, d.min_cosine, e.mean_abs / e.ref_rms, e.min_cosine);
    }
    return r;
}

} // namespace

MAAVO_TEST(vision_gpu_matches_reference) {
    for (const MergerGelu g : {MergerGelu::Erf, MergerGelu::Tanh})
        for (const GridErrors& e : compare_all(Shape{}, g)) {
            CHECK(e.gpu.mean_abs / e.gpu.ref_rms < 1e-3);
            CHECK(e.gpu.min_cosine > 0.999999);
        }
}

// Scores far apart: the running maximum moves often, most weights vanish, and the F16 rounding of q and k is amplified. The bound is therefore
// the error of the same formats on the CPU.
MAAVO_TEST(vision_gpu_sharp_attention_and_f16_file) {
    Shape s;
    s.qkv = 6.0f;
    s.matrix = 1;
    for (const GridErrors& e : compare_all(s, MergerGelu::Erf)) CHECK(e.gpu.mean_abs < 2 * e.rounding.mean_abs);
}

// Nothing is written outside the block, and nothing that lay in the block before the call changes the result.
MAAVO_TEST(vision_gpu_stays_inside_its_block) {
    TempDir dir;
    const auto f = write_model(Shape{}, dir);
    const auto enc = open_gpu(*f);
    constexpr std::size_t kGuard = 1 << 16;
    for (const auto& [gw, gh] : {std::pair{3, 3}, std::pair{5, 9}, std::pair{24, 23}}) {
        const PreprocessedImage p = random_image(enc->config(), gw, gh);
        const std::size_t n = enc->required_bytes(p.n_tokens()), cells = static_cast<std::size_t>(p.n_tokens()) * 40;
        gpu::DeviceBuffer mem(n + 2 * kGuard);
        std::vector<float> first;
        for (const int fill : {0x00, 0xFF}) {   // 0xFF..: NaN in every format used
            MAAVO_HIP(hipMemset(mem.data(), fill, mem.size()));
            MAAVO_HIP(hipDeviceSynchronize());   // the fill of device memory is asynchronous and the encoder's streams do not wait for the default one
            const float* e = enc->encode(p, mem.as<char>() + kGuard, n);
            if (first.empty()) first.assign(e, e + cells);
            else CHECK(std::memcmp(first.data(), e, cells * sizeof(float)) == 0);
            std::vector<std::uint8_t> g(2 * kGuard);
            mem.download(g.data(), kGuard, 0);
            mem.download(g.data() + kGuard, kGuard, kGuard + n);
            CHECK(std::all_of(g.begin(), g.end(), [&](std::uint8_t b) { return b == fill; }));
        }
    }
}

MAAVO_TEST(vision_gpu_refuses_what_it_cannot_run) {
    auto open_error = [](const Shape& s) {
        TempDir dir;
        const auto f = write_model(s, dir);
        std::string err;
        CHECK(engine::VisionGpu::open(*f, {}, err) == nullptr);
        return err;
    };
    Shape s;
    s.matrix = 0;
    CHECK(open_error(s).find("unsupported type") != std::string::npos);
    s = Shape{};
    s.heads = 9;   // head size 64
    CHECK(open_error(s).find("head size 64") != std::string::npos);

    TempDir dir;
    const auto f = write_model(Shape{}, dir);
    const auto enc = open_gpu(*f);
    PreprocessedImage p = random_image(enc->config(), 4, 4);
    const std::size_t n = enc->required_bytes(16);
    CHECK(enc->required_bytes(17) >= n);
    gpu::DeviceBuffer mem(n + 256);
    auto fails = [&](void* at, std::size_t bytes, const char* word) {
        try { enc->encode(p, at, bytes); } catch (const std::exception& e) { return std::string(e.what()).find(word) != std::string::npos; }
        return false;
    };
    CHECK(fails(mem.data(), n - 1, "bytes"));
    CHECK(fails(mem.as<char>() + 16, n, "aligned"));
    CHECK(fails(nullptr, n, "null"));
    p.pixels.pop_back();
    CHECK(fails(mem.data(), n, "preprocessed"));
}
