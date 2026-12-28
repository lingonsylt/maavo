#pragma once
// CPU reference of the vision path (task M11.1): image preprocessing, the ViT encoder with its merger, and the
// positions of the image tokens in the text model. Specification: docs/spec/qwen4exp_vision.md.
// F32 activations, weights dequantized per row, no HIP, no image-file decoding (raw RGB8 in).
#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "core/gguf/gguf.h"
#include "core/image_span.h"
#include "cpu/ref/ops.h"

namespace maavo::cpu::ref {

// ---------------------------------------------------------------- configuration

struct VisionConfig {
    int n_embd = 0;        // clip.vision.embedding_length
    int n_ff = 0;          // clip.vision.feed_forward_length
    int n_layer = 0;       // clip.vision.block_count
    int n_head = 0;        // clip.vision.attention.head_count
    int patch = 0;         // clip.vision.patch_size
    int merge = 0;         // clip.vision.spatial_merge_size
    int n_out = 0;         // clip.vision.projection_dim: width of an image token
    int pos_side = 0;      // side of the square learned position table (from v.position_embd.weight)
    float eps = 0;         // clip.vision.attention.layer_norm_epsilon
    float rope_base = 10000.0f;   // not in the file: constant of the architecture (spec section 5)
    std::array<float, 3> mean{}, std{};

    int align() const { return patch * merge; }      // pixels per token side
    int head_dim() const { return n_embd / n_head; }
};

// Reads and checks the metadata. False with `error` naming the key when something is missing or not the supported
// architecture (projector type other than qwen3vl_merger, any deepstack layer, non-GELU activation).
bool load_vision_config(const gguf::GgufFile& f, VisionConfig& cfg, std::string& error);

// ---------------------------------------------------------------- preprocessing

struct ImageSize {
    int w = 0, h = 0;
    bool operator==(const ImageSize& o) const { return w == o.w && h == o.h; }
};

struct PixelLimits {
    std::int64_t min_pixels = 0, max_pixels = 0;
    static PixelLimits from_tokens(const VisionConfig& c, int min_tokens, int max_tokens) {
        const std::int64_t a = std::int64_t(c.align()) * c.align();
        return {min_tokens * a, max_tokens * a};
    }
    static PixelLimits llama_cpp(const VisionConfig& c) { return from_tokens(c, 8, 46 * 46); }   // spec section 3.1
    static PixelLimits vendor(const VisionConfig& c) { return from_tokens(c, 64, 16384); }       // preprocessor_config.json
    static PixelLimits product(const VisionConfig& c) { return from_tokens(c, 64, 46 * 46); }    // plan, entry M11.1: vendor's minimum, llama.cpp's maximum
};

// Size after the resize: both sides multiples of `align`, area inside the limits, aspect ratio kept approximately.
// float32 arithmetic and round-half-even, as llama.cpp's calc_size_preserved_ratio. Throws on a non-positive size.
ImageSize vision_target_size(ImageSize in, int align, const PixelLimits& lim);

// Throws when one side is more than 200 times the other (the vendor's limit; plan, entry M11.1).
void check_aspect_ratio(ImageSize in);

// Bicubic resize of an interleaved RGB8 image: Pillow's separable resampler (a = -0.5, antialiased, 22-bit fixed
// point weights, horizontal pass first, 8-bit intermediate). A dimension that does not change is not filtered.
std::vector<std::uint8_t> resize_bicubic_rgb8(const std::uint8_t* rgb, ImageSize in, ImageSize out);

struct PreprocessedImage {
    ImageSize size;               // pixels, multiples of align()
    std::vector<float> pixels;    // interleaved RGB, (u8 / 255 - mean) / std
    int grid_w = 0, grid_h = 0;   // image tokens per row / column
    int n_tokens() const { return grid_w * grid_h; }
};
PreprocessedImage preprocess_image(const VisionConfig& cfg, const std::uint8_t* rgb, ImageSize in, const PixelLimits& lim);

// ---------------------------------------------------------------- positions

struct PatchPos { int x = 0, y = 0; };
// Patch coordinates in encoder order: merge blocks row by row, inside a block row by row.
std::vector<PatchPos> patch_order(int patches_w, int patches_h, int merge);

// Bilinear interpolation of `side` table entries to `count` positions, corners aligned: out[i] = T[i0] (1 - d) + T[i1] d.
struct PosTap { int i0 = 0, i1 = 0; float d = 0; };
std::vector<PosTap> position_taps(int count, int side);

// The learned position table (side x side rows of n) resampled to the patch grid (bilinear, corners aligned), in
// encoder order. out: patches_w * patches_h rows of n.
void interpolate_positions(const float* table, int side, int n, int patches_w, int patches_h, int merge, float* out);

// 2D rotary embedding of one head vector: pairs (i, i + dim/2); the first half of the pairs turns with y, the second
// with x, each half with angles pos * base^(-i / (dim/4)).
void rope_vision(float* v, int dim, int y, int x, float base);

// Position of an image token in the text model (M-RoPE) and the number of text positions one image consumes.
using MropePos = RopePos;   // core/image_span.h
std::vector<MropePos> image_token_positions(int grid_w, int grid_h, int pos0);
int image_position_count(int grid_w, int grid_h);

// Interleaved M-RoPE of the text model on the first n_rot dims (NeoX pairs): pair i turns with t, h or w for
// i % 3 = 0, 1, 2 (sections 11, 11, 10). With t = h = w it equals rope_neox bit for bit.
void rope_mrope(float* v, int n_rot, const MropePos& p, float freq_base);

// ---------------------------------------------------------------- encoder

enum class VisionNumerics {
    F32,       // the reference: F32 activations everywhere
    GgmlCpu,   // diagnostic: the activation roundings of llama.cpp's CPU backend (F16 pixels, BF16 inputs of BF16
               // matmuls, F16 GELU table, F16 K and V), to separate number formats from real errors in the parity test
};
enum class MergerGelu {
    Tanh,      // llama.cpp
    Erf,       // the vendor's code (nn.GELU()); spec section 7
};

struct VisionOptions {
    VisionNumerics numerics = VisionNumerics::F32;
    bool kv_f16 = true;   // GgmlCpu only: K and V rounded to F16 (flash attention path)
    MergerGelu merger_gelu = MergerGelu::Tanh;
};

class VisionEncoder {
public:
    // The file must outlive the encoder. nullptr with `error` naming the key or tensor on any mismatch.
    static std::unique_ptr<VisionEncoder> open(const gguf::GgufFile& f, const VisionOptions& opt, std::string& error);

    const VisionConfig& config() const { return cfg_; }

    // Optional tap: name, layer (-1: none), data, rows, columns. Names: "patch_embed", "pos_embed", "layer_out", "post_ln".
    using Tap = std::function<void(const char* name, int layer, const float* data, int rows, int cols)>;

    // Image tokens in row-major grid order: n_tokens rows of config().n_out floats.
    std::vector<float> encode(ThreadPool& pool, const PreprocessedImage& img, const Tap& tap = nullptr) const;

private:
    struct Linear { Mat w; const float* b = nullptr; };
    struct Norm { const float* w = nullptr; const float* b = nullptr; };
    struct Layer { Norm ln1, ln2; Linear qkv, out, up, down; };

    void linear(ThreadPool& pool, const Linear& l, const float* x, int n, float* y) const;
    void layer_norm(ThreadPool& pool, const Norm& l, const float* x, int n, float* y) const;
    void gelu(ThreadPool& pool, float* x, std::int64_t n, bool erf) const;
    void attention(ThreadPool& pool, const Layer& l, const std::vector<PatchPos>& pos, const float* x, float* y) const;

    VisionConfig cfg_;
    VisionOptions opt_;
    const float* patch_w_[2] = {nullptr, nullptr};   // [n_embd][3][patch][patch]
    const float* patch_b_ = nullptr;
    const float* pos_table_ = nullptr;
    std::vector<Layer> layers_;
    Norm post_ln_;
    Linear mm0_, mm2_;
};

// ---------------------------------------------------------------- comparison

struct EmbeddingDiff {
    double max_abs = 0, mean_abs = 0;
    double cosine = 0;       // over all values of the image
    double min_cosine = 0;   // lowest per-token cosine
    double ref_rms = 0;      // RMS of b, to relate the absolute errors to
};
// a and b: rows * cols values. NaN or infinity in either throws.
EmbeddingDiff compare_embeddings(const float* a, const float* b, int rows, int cols);

} // namespace maavo::cpu::ref
