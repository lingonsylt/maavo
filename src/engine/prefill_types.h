#pragma once
// What engine.h and prefill.h share. No HIP here.
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace maavo::engine {

// Where the chunks of a prefill run end: `step` positions apart, counted from the start of the run rounded down to a multiple of 64, and at the end of the run. The GDN kernels work on groups of 64
// positions, so a run gives the same bits however it is cut, as long as only its two ends lie elsewhere than at multiples of 64.
struct PrefillCuts {
    int base = 0, step = 64;
    PrefillCuts() = default;
    PrefillCuts(int run_start, int chunk) : base(run_start & ~63), step(chunk & ~63) {}
    int next(int pos) const { return base + ((pos - base) / step + 1) * step; }   // the first cut behind pos
    bool at(int pos) const { return (pos - base) % step == 0; }
};

// Asks for the logits of the positions [lo, hi) of the sequence: fn gets them in order, n_vocab floats that are valid during the call.
struct PrefillLogits {
    int lo = 0, hi = 0;
    std::function<void(int pos, const float* logits)> fn;
};

struct PrefillStats {
    int chunks = 0;
    int tokens_done = 0;                     // fewer than asked for when the run was cancelled
    bool cancelled = false;
    double ms = 0;                           // host wall time
    std::size_t scratch_bytes = 0;
    std::uint64_t launches = 0;
    // With an expert cache, summed over layers and chunks: experts that tokens needed and the cache did not hold; experts copied to the staging memory, needed or not; needed experts that found no room
    // there, so that the kernels read them from host memory
    std::uint64_t experts_missing = 0, experts_copied = 0, experts_direct = 0;
    // Where the host spent its time
    double lend_ms = 0, unlend_ms = 0;       // borrowing memory from the expert cache
    double prep_ms = 0;                      // gathering embeddings and engram rows while the GPU waited for them
    double enqueue_ms = 0;                   // launching the layers
    double head_ms = 0;                      // reading logits
    double sync_ms = 0;                      // waiting for the end of the chunks
    double hook_ms = 0;                      // checkpoints between the chunks
    unsigned long long major_faults = 0;     // of the process during the gathers: rows that came from the disk
    std::vector<std::pair<std::string, double>> phase_ms;   // GPU time of every phase (EngineOptions::prefill_prof)
};

} // namespace maavo::engine
