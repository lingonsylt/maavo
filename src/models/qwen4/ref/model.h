#pragma once
// RefModel: the CPU reference forward pass of Qwen4-35B-A3B (qwen4exp), F32 math.
// eval() keeps the KV cache, the indexer pools and the GDN / conv / PLE states across
// calls. Weights are read straight from the mmapped GGUF and dequantized per row on the
// fly; the model is never materialised. Spec: docs/spec/qwen4exp_model.md.
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "core/gguf/gguf.h"
#include "models/qwen4/config.h"
#include "models/qwen4/ref/layers.h"

namespace maavo::cpu::ref {

struct RefOptions {
    int n_threads = 0;       // 0: hardware_concurrency()
    bool kv_f16 = false;     // see Ctx::kv_f16
    const gguf::GgufFile* mtp_file = nullptr;   // M5.4: source of the MTP block's tensors ("blk.<n_layer>.*"), must outlive the model; nullptr: the main file
};

// M11.3b: what differs from plain text for the tokens of one eval() call. A null array: like text.
struct RefInputs {
    const float* const* rows = nullptr;   // [n] input row (n_embd floats) that replaces the token embedding; null entries: the token's own. Tokens with a row may have an id below -1 (image_ids.h)
    const RopePos* rope = nullptr;        // [n] rotary positions; `positions` stay the ranks
};

class RefModel {
public:
    // The GgufFile must outlive the model. Fails (nullptr, error set) on any missing,
    // mis-shaped or unsupported tensor, naming it.
    static std::unique_ptr<RefModel> open(const gguf::GgufFile& f, const RefOptions& opt, std::string& error);
    ~RefModel();

    const model::ModelConfig& config() const;
    void set_hooks(Hooks hooks);

    // Forget the sequence (KV, indexer pools, GDN and conv states, PLE history).
    void reset();
    int n_past() const;  // tokens evaluated since reset()

    // Evaluates n tokens at positions[i] (must be n_past(), n_past()+1, ...: one sequence
    // from position 0). Logits are computed for tokens with want_logits[i] != 0 (want may
    // be nullptr: none) and appended to *logits_out in token order, n_vocab floats each.
    // *h_nextn_out (optional) receives [n][hc*n_embd]: the residual before the final
    // mixer (the MTP input). Throws std::runtime_error on invalid input.
    void eval(const std::int32_t* tokens, const std::int32_t* positions, int n,
              const std::uint8_t* want_logits, std::vector<float>* logits_out,
              std::vector<float>* h_nextn_out = nullptr, const RefInputs& in = {});

    // The MTP (nextn) block, an independent callable with its own KV / indexer state.
    // Token x_p at position p is paired with h_prev[p] = the trunk's h_nextn of position
    // p-1 (zeros for position 0): spec 3.9. The logits predict the token at position p+1,
    // exactly the target of the trunk's logits at position p. positions must continue
    // the MTP's own cache.
    void reset_mtp();
    int n_past_mtp() const;
    void eval_mtp(const std::int32_t* tokens, const std::int32_t* positions, int n,
                  const float* h_prev, const std::uint8_t* want_logits,
                  std::vector<float>* logits_out, std::vector<float>* h_nextn_out = nullptr, const RefInputs& in = {});
    // Drop the MTP cache cells (KV, indexer keys, pooled blocks) at positions >= n, as llama.cpp's
    // llama_memory_seq_rm does for rejected draft positions. n must be in [0, n_past_mtp()].
    void truncate_mtp(int n);
    // The K, V and indexer rows of layer `il` (n_layer: the MTP block), as rotated and stored (M11.3b).
    const QsaState& qsa_state(int il) const;

    // The output head (shared by the trunk and the MTP block): tensor type name and bytes of one row.
    std::string output_type_name() const;
    std::size_t output_row_bytes() const;

    // Shared pieces for drafters that borrow the target's embeddings and output head (task M8.1).
    ThreadPool& pool();
    const Mat& token_embd_mat() const;  // [n_embd -> n_vocab], one row per token
    const Mat& output_mat() const;      // [n_embd -> n_vocab]

private:
    RefModel();
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace maavo::cpu::ref
