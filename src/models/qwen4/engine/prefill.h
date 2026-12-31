#pragma once
// The batched prefill (docs/spec/prefill_design.md): evaluates a prompt in chunks of up to some thousand tokens, with matrix products on the WMMA units (src/models/qwen4/kernels/prefill_*.hip).
//
// The engine hands over its device pointers (PrefillBinding). With an expert cache, the scratch memory of a run is borrowed from the cache for the time of the run (ExpertCache::lend), only as much as the
// run needs. Without one the prefill has memory of its own.
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "core/image_span.h"
#include "models/qwen4/config.h"
#include "core/quant/dequant.h"
#include "models/qwen4/engine/expert_cache.h"
#include "models/qwen4/engine/prefill_types.h"
#include "models/qwen4/engine/recurrent.h"
#include "platform/platform.h"
// (the HIP headers last: their macros break standard headers that follow them)
#include "models/qwen4/engine/weights.h"
#include "gpu/module.h"

namespace maavo_pk { struct PCacheRng; }

namespace maavo::engine {

struct PrefillBinding {
    const model::ModelConfig* cfg = nullptr;
    const std::vector<LayerW>* layers = nullptr;   // the trunk, and behind it the MTP block if there is one
    HcW head_hc;
    Lin output;
    hipStream_t stream = nullptr;
    float theta_scale = 0;
    int max_ctx = 0;
    bool kv_i8 = false;                            // the KV cache is int8 with a scale per row
    Recurrent* state = nullptr;                    // of the sequence; S stands in front of the first position of a run
    float* image = nullptr;                        // pinned, for a chunk hook: the state behind a position inside a chunk (StateImage, then the hidden state of the MTP block)
    // Inputs on the host
    const std::uint8_t* tok_embd = nullptr;
    std::size_t embd_row_bytes = 0;
    quant::DequantFn embd_deq = nullptr;
    const std::uint8_t* engram = nullptr;
    std::uint64_t engram_rows = 0;
    std::size_t engram_row_bytes = 0;
    std::uint32_t engram_type = 0;                 // ggml type id: IQ4_NL or Q4_1
    const platform::MappedFile* engram_map = nullptr;   // the mapping that holds the engram table
    // The MTP block: a run fills its KV cache, too. mtp_hprev null: there is none
    Lin mtp_eh;
    const float *mtp_enorm = nullptr, *mtp_hnorm = nullptr;
    float* mtp_hprev = nullptr;                    // device [8192]: the hidden state behind the last position, before and after a run
    // With an expert cache, per trunk layer: the pinned store with all experts, and what the pointers in LayerW::experts are checked against
    struct Store { const std::uint8_t* dev = nullptr; ExpertGeom geom; };
    std::vector<Store> stores;
    const maavo_pk::PCacheRng* ranges = nullptr;   // device
};

// The images of a sequence. Image tokens have ids below -1 (core/image_ids.h); their input rows are found by position, never by id.
struct PrefillImages {
    std::vector<ImageSpan> spans;                                  // every image up to the end of the run, by ascending `first`
    std::vector<std::shared_ptr<const std::vector<float>>> rows;   // per span its rows [count][n_embd]; null for an image that ends before the run
    // Fills the rows that are missing; null: none is. Called at the start of the run: `mem` (Prefiller::memory() bytes) is free for the encoder, which must write it with shaders only. False: cancelled.
    std::function<bool(PrefillImages& self, void* mem, std::size_t bytes)> encode;
};

struct PrefillCall {
    const std::int32_t* tokens = nullptr;          // of the positions pos0 .. pos0 + n - 1
    int n = 0, pos0 = 0;
    int run_start = 0, run_end = 0;                // the run that the call is a piece of; a call on its own: pos0 and pos0 + n
    std::vector<std::int32_t>* history = nullptr;  // the tokens in front of pos0; afterwards also those that were evaluated
    std::int32_t* argmax_last = nullptr;           // the greedy token behind the last position
    const PrefillLogits* want = nullptr;
    PrefillImages* images = nullptr;
};

class Prefiller {
public:
    Prefiller(PrefillBinding b, int chunk, bool profile);   // chunk: the most tokens of a chunk, at least 64
    ~Prefiller();
    std::size_t memory() const;                    // the most scratch memory a run takes. The lendable rows of the expert cache must hold as much
    void bind_cache(ExpertCache* c);

    // Evaluates the tokens. Afterwards the sequence is where eval() of one token after the other would have left it, up to rounding. Throws on error.
    void run(const PrefillCall& call, PrefillStats& st);

    // Asked between two chunks: true ends the run there.
    void set_cancel(std::function<bool()> f);
    bool cancelled() const;
    // Called after every chunk with the position behind it. For display.
    void set_progress(std::function<void(int pos_end)> f);
    // Called with the positions at which the state can be saved: behind a chunk that is not the last, and, inside the last chunk of a run, behind the last multiple of 64 (in_image: the sequence is
    // already further, PrefillBinding::image has the state)
    void set_chunk_hook(std::function<void(int pos_end, bool in_image)> f);

    void kv_guard_set_limit(int positions);        // of the KV overrun guard, if the kernels were built with it: the number of addressable positions
    gpu::KvGuardHit kv_guard_take();
    // Debug: called after every layer of every chunk with the residual H [T][8192] (slow)
    void set_tap(std::function<void(int il, int T, int pos0, const float* H)> f);
    void debug_limit_staging(int experts);         // test: room for only so many experts per layer in the staging memory; -1: as many as usual
    void debug_fail_feed();                        // test: the next run fails behind the launch of a feed

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

} // namespace maavo::engine
