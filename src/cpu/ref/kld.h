#pragma once
// llama.cpp `llama-perplexity --kl-divergence-base` file reader and the KL metrics
// computed exactly as llama.cpp's `--kl-divergence` does
// (ref/llama.cpp/tools/perplexity/perplexity.cpp: log_softmax() at line 191,
// kl_divergence() at line 1675, the writer at lines 124-172 and 451-470).
// Platform-independent.
//
// File layout (little endian):
//   "_logits_" (8 B), int32 n_ctx, int32 n_vocab, int32 n_chunk,
//   int32 tokens[n_chunk * n_ctx],
//   then for each chunk, for each scored position j = n_ctx/2 .. n_ctx-2
//   (n_scored = n_ctx - 1 - n_ctx/2 of them; position j predicts tokens[j+1]):
//     nv = 2*((n_vocab+1)/2) + 4 uint16 values:
//       float scale, float min_log_prob (the first 4 uint16), then n_vocab uint16 q[i]:
//       log p_base[i] = scale * q[i] + min_log_prob.
#include <cstdint>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

namespace maavo::cpu::ref {

class KldBase {
public:
    // nullptr and error set on failure.
    static std::unique_ptr<KldBase> open(const std::string& path, std::string& error);
    ~KldBase();

    int n_ctx() const { return n_ctx_; }
    int n_vocab() const { return n_vocab_; }
    int n_chunk() const { return n_chunk_; }
    int first() const { return n_ctx_ / 2; }                 // first scored position
    int n_scored() const { return n_ctx_ - 1 - n_ctx_ / 2; }  // scored positions per chunk
    std::size_t nv() const { return static_cast<std::size_t>(2 * ((n_vocab_ + 1) / 2) + 4); }
    // tokens of chunk i (n_ctx entries)
    const std::int32_t* chunk_tokens(int i) const { return tokens_.data() + static_cast<std::size_t>(i) * n_ctx_; }
    // Reads the log-prob rows of chunk i: n_scored() * nv() uint16 values.
    bool read_chunk(int i, std::vector<std::uint16_t>& out, std::string& error);

private:
    KldBase() = default;
    std::ifstream f_;
    int n_ctx_ = 0, n_vocab_ = 0, n_chunk_ = 0;
    std::vector<std::int32_t> tokens_;
    std::uint64_t data_offset_ = 0;
};

// Per scored position metrics (same arithmetic as llama.cpp's log_softmax()).
struct PosMetrics {
    double kld = 0.0;       // KL(base || ours)
    float nll = 0.0f;       // our -log p(target)
    float nll_base = 0.0f;  // base -log p(target)
    bool same_top = false;  // argmax equal
    float p_diff = 0.0f;    // p(target) ours - base
};
// logits: n_vocab floats of our model; base_row: the nv() uint16 of the base file.
PosMetrics kld_position(int n_vocab, const float* logits, const std::uint16_t* base_row, int target);

// Writer used by tests and for self-checks: llama.cpp's quantised log-prob row (perplexity.cpp:84-122).
// Returns the base's nll of `target`. `row` must hold nv() uint16.
double kld_quantise_row(int n_vocab, const float* logits, std::uint16_t* row, int target);

// Accumulates over positions, same sums as llama.cpp's kl_divergence_result, plus the
// per-position KL values for percentiles.
struct KldStats {
    double sum_nll = 0, sum_nll2 = 0, sum_nll_base = 0, sum_nll_base2 = 0, sum_nll_nll_base = 0;
    double sum_kld = 0, sum_kld2 = 0, sum_p_diff = 0, sum_p_diff2 = 0, sum_p_diff4 = 0;
    float max_p_diff = 0;
    std::size_t n_same_top = 0, count = 0;
    std::vector<float> kld_values;

    void add(const PosMetrics& m);
    double mean_kld() const { return count ? sum_kld / count : 0.0; }
    double top1_agreement() const { return count ? static_cast<double>(n_same_top) / count : 0.0; }
    double mean_nll() const { return count ? sum_nll / count : 0.0; }
    double mean_nll_base() const { return count ? sum_nll_base / count : 0.0; }
    float max_kld() const;
    // percentile with llama.cpp's linear interpolation on the sorted values (fraction in [0,1])
    float percentile(float fraction) const;
};

} // namespace maavo::cpu::ref
