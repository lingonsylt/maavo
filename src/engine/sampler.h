#pragma once
// Host side of the GPU sampler (M5.3): launches kernels/hip/sampler.hip. Semantics: src/core/sampling.h. Owned by the engine (engine.cpp); one
// instance per engine, used from one thread, on the engine's stream.
#include <cstdint>
#include <memory>
#include <vector>

#include "core/sampling.h"
#include "gpu/device.h"
#include "gpu/module.h"

namespace maavo::engine {

class GpuSampler {
public:
    struct Config {
        int n_vocab = 0;
        int draft_rows = 0;                  // rows of the draft head (0: no draft sampling)
        const std::int32_t* idmap = nullptr; // host [draft_rows] token id of every draft row (ascending), null = identity
        const std::int32_t* idmap_dev = nullptr; // the same on the device (written into d_tok)
        int max_ctx = 4096;
        int wgs = 60;
        bool coop = false;
        hipStream_t stream = nullptr;
        std::int32_t* d_tok = nullptr;       // device [>= 4]: draft token ids (output of draft_step, input of verify)
        std::int32_t* d_row = nullptr;       // device [>= 4]: draft head rows
    };
    explicit GpuSampler(const Config& c);
    ~GpuSampler();
    GpuSampler(const GpuSampler&) = delete;
    GpuSampler& operator=(const GpuSampler&) = delete;

    // Draws the token after the logits row `z` (n_vocab floats in device memory, penalised in place). hist[0..n_hist) = tokens the penalties look at. Synchronises.
    std::int32_t sample_row(float* z, const sampling::Params& p, const std::int32_t* hist, int n_hist, std::uint64_t seed, std::uint64_t index);
    // Draft step `di` (asynchronous): draws from the draft logits row `z` (draft_rows floats; copied to the step's persistent row), stores the state for verify,
    // writes d_tok[di] / d_row[di]. hist[0..n_hist) includes the previously drafted tokens.
    void draft_step(int di, float* z, const sampling::Params& p, const std::int32_t* hist, int n_hist, std::uint64_t seed, std::uint64_t index);
    struct Verify { int accepted = 0; std::int32_t token = 0; bool residual_empty = false; };
    // Verify round: target logits rows z + j * n_vocab (j = 0..k), draft tokens d_tok[0..k) (host copy `drafts`), draft states of the last k draft_step calls.
    // hist[0..n_hist) = committed tokens including the pending one; row j also sees drafts[0..j). Synchronises.
    Verify verify(int k, float* z, const sampling::Params& p, const std::int32_t* hist, int n_hist, const std::int32_t* drafts, std::uint64_t seed, std::uint64_t index0);
    unsigned long long residual_empty_total() const { return resid_empty_; }

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    unsigned long long resid_empty_ = 0;
};

} // namespace maavo::engine
