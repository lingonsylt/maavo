#pragma once
// Host side of the GPU sampler (M5.3): launches kernels/hip/sampler.hip. Semantics: src/core/sampling.h. Owned by the engine (engine.cpp); one
// instance per engine, used from one thread, on the engine's stream.
#include <cstdint>
#include <memory>
#include <vector>

#include "core/sampling.h"
#include "gpu/device.h"
#include "gpu/module.h"

namespace maavo_smp { struct State; struct Prm; }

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
    // M10.4: draws from n (1..4) rows in ONE launch, each with its own parameters, penalty history, seed and RNG index (rows of different sessions of an eval_ms pass).
    // out[i] equals sample_row(z[i], p[i], hist[i], n_hist[i], seed[i], index[i]). Synchronises.
    struct Row { float* z = nullptr; const sampling::Params* p = nullptr; const std::int32_t* hist = nullptr; int n_hist = 0; std::uint64_t seed = 0, index = 0; };
    void sample_rows(const Row* rows, int n, std::int32_t* out);
    // V7: tokens gone[] lose their draft row, token id[i] gets row[i] (host side of the maps). Returns the device map token -> row, which the caller updates the same way.
    // Not between a draft_step and the verify that uses it.
    std::int32_t* remap_rows(const int* gone, int n_gone, const int* id, const int* row, int n);
    long audit_rows(const std::int32_t* want);   // debug: entries of the map token -> row, host and device, that differ from want[n_vocab]
    // Draft step `di` (asynchronous): draws from the draft logits row `z` (draft_rows floats; copied to the step's persistent row), stores the state for verify,
    // writes d_tok[di] / d_row[di]. hist[0..n_hist) includes the previously drafted tokens.
    void draft_step(int di, float* z, const sampling::Params& p, const std::int32_t* hist, int n_hist, std::uint64_t seed, std::uint64_t index);
    // Queues a copy of the kept weight sum W of draft step di into the pinned mirror (no synchronisation); draft_max_prob(di) is valid after the next stream synchronisation.
    void read_draft_weight(int di);
    double draft_max_prob(int di) const;   // largest probability of draft distribution di (the maximum token is always kept and has weight 2^44); 1 for a greedy step
    struct Verify { int accepted = 0; std::int32_t token = 0; bool residual_empty = false; };
    // Verify round: target logits rows z + j * n_vocab (j = 0..k), draft tokens d_tok[0..k) (host copy `drafts`), draft states of steps 0..k-1 of the last chain (a gated chain may have computed more).
    // hist[0..n_hist) = committed tokens including the pending one; row j also sees drafts[0..j). Synchronises.
    Verify verify(int k, float* z, const sampling::Params& p, const std::int32_t* hist, int n_hist, const std::int32_t* drafts, std::uint64_t seed, std::uint64_t index0);
    // Device buffers of the draft distributions, for the kernels that draw and verify inside the round (engine.cpp, task V2). They hold what draft_step would have left there.
    struct DraftBuffers { maavo_smp::State* qst = nullptr; float* qbuf = nullptr; const int* inv = nullptr; };
    DraftBuffers draft_buffers() const;
    static void fill_params(const sampling::Params& p, maavo_smp::Prm& out);
    void set_coop(bool on);   // launch call of the following launches (task V2)
    unsigned long long residual_empty_total() const { return resid_empty_; }
    void count_residual_empty() { ++resid_empty_; }   // of a fused round (Engine::sampled_round)

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    unsigned long long resid_empty_ = 0;
};

} // namespace maavo::engine
