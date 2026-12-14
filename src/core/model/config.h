#pragma once
// ModelConfig: every hyperparameter of qwen4exp (Qwen4-35B-A3B), filled from GGUF
// KV pairs (docs/spec/qwen4exp_model.md section 1, docs/spec/engine_architecture.md
// section 5). The layer-type pattern comes from the KVs, never hard-coded.
// validate() fails loudly on anything that is not the supported architecture.
// Platform-independent, no HIP.
#include <cstdint>
#include <string>
#include <vector>

#include "core/gguf/gguf.h"

namespace maavo::model {

struct ModelConfig {
    std::string arch;

    // layers
    std::uint32_t n_layer_all = 0;      // block_count (41): trunk + MTP
    std::uint32_t n_nextn = 0;          // nextn_predict_layers (1)
    std::uint32_t n_layer = 0;          // trunk layers = n_layer_all - n_nextn (40)
    std::uint64_t context_length = 0;

    // sizes
    std::uint32_t n_embd = 0;           // 2048
    std::uint32_t n_vocab = 0;          // 248320 (rows of token_embd / output)
    float rms_eps = 0.0f;

    // QSA attention
    std::uint32_t n_head = 0;           // 16
    std::uint32_t n_head_kv = 0;        // 2
    std::uint32_t head_dim = 0;         // 256 (key_length == value_length)
    std::uint32_t n_rot = 0;            // 64
    float rope_freq_base = 0.0f;
    std::int32_t rope_sections[4] = {0, 0, 0, 0};

    // indexer
    std::uint32_t idx_n_head = 0;       // 4
    std::uint32_t idx_head_dim = 0;     // 128
    std::uint32_t idx_top_k = 0;        // 2048 tokens
    std::vector<std::int32_t> compress_ratios;  // per block; 0 = not a QSA block, else k-pool size

    // MoE
    std::uint32_t n_expert = 0;         // 256
    std::uint32_t n_expert_used = 0;    // 8
    std::uint32_t n_ff_exp = 0;         // 512
    std::uint32_t n_ff_shexp = 0;       // 512

    // Gated DeltaNet
    std::uint32_t ssm_conv_kernel = 0;  // 4
    std::uint32_t ssm_d_state = 0;      // 128 (head dim of K and V)
    std::uint32_t ssm_n_group = 0;      // 16 (Q/K heads)
    std::uint32_t ssm_dt_rank = 0;      // 32 (V heads)
    std::uint32_t ssm_d_inner = 0;      // 4096
    std::vector<std::uint8_t> recurrent;  // per block: 1 = GDN, 0 = QSA

    // hyper-connections
    std::uint32_t hc = 0;               // 4 streams
    std::uint32_t hc_lr = 0;            // 256

    // PLE / engram
    std::vector<std::int32_t> ple_layers;      // block indices (0-based)
    std::uint32_t ple_ngram = 0;               // 3
    std::uint32_t ple_heads_per_ngram = 0;     // 8
    std::uint32_t ple_conv_kernel = 0;         // 4
    std::uint32_t ple_eos_token = 0;           // 248044
    std::uint32_t ple_image_token = 0;         // 248056
    std::uint32_t ple_head_dim = 0;            // 128 (embedding_length_per_layer_input)
    std::vector<std::uint64_t> ple_multipliers;      // ngram entries
    std::vector<std::uint64_t> ple_head_offsets;     // ple_n_heads entries
    std::vector<std::uint64_t> ple_head_vocab;       // ple_n_heads entries

    // Derived
    std::uint32_t ple_n_heads() const { return (ple_ngram - 1) * ple_heads_per_ngram; }
    std::uint32_t gdn_key_dim() const { return ssm_n_group * ssm_d_state; }          // 2048
    std::uint32_t gdn_conv_dim() const { return 2 * gdn_key_dim() + ssm_d_inner; }   // 8192
    std::uint32_t hc_dim() const { return hc * n_embd; }                             // 8192
    std::uint32_t q_total() const { return n_head * head_dim; }                      // 4096
    std::uint32_t kv_total() const { return n_head_kv * head_dim; }                  // 512
    bool is_recurrent(std::uint32_t il) const { return il < recurrent.size() && recurrent[il] != 0; }
    bool is_qsa(std::uint32_t il) const { return il < compress_ratios.size() && !is_recurrent(il); }
    std::int32_t kpool(std::uint32_t il) const { return il < compress_ratios.size() ? compress_ratios[il] : 0; }
    bool is_ple(std::uint32_t il) const;
    // Index of the MTP (nextn) block, or -1 when the file has none.
    int mtp_layer() const { return n_nextn > 0 ? static_cast<int>(n_layer) : -1; }

    // Fills `out` from the GGUF KVs and the token_embd tensor shape. Returns false
    // with `error` set when a required key is missing or has the wrong type.
    static bool from_gguf(const gguf::GgufFile& f, ModelConfig& out, std::string& error);

    // Checks the values against the supported Qwen4-35B-A3B architecture (and
    // same-shape variants). Returns false with a message naming the first mismatch.
    bool validate(std::string& error) const;

    // One-line-per-field summary for logs.
    std::string describe() const;
};

} // namespace maavo::model
