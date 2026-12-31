#include "models/gemma4/config.h"

#include <stdexcept>

namespace maavo::gemma4 {

namespace {

[[noreturn]] void bad(const std::string& why) { throw std::runtime_error(why); }

const gguf::Kv& need(const gguf::GgufFile& f, const char* key) {
    const gguf::Kv* kv = f.kv(std::string("gemma4.") + key);
    if (!kv) bad(std::string("KV gemma4.") + key + " is missing");
    return *kv;
}
int integer(const gguf::GgufFile& f, const char* key) {
    const auto v = need(f, key).as_i64();
    if (!v || *v < 0 || *v > 0x7FFFFFFF) bad(std::string("KV gemma4.") + key + " is not a usable integer");
    return static_cast<int>(*v);
}
float real(const gguf::GgufFile& f, const char* key) {
    const auto v = need(f, key).as_f64();
    if (!v) bad(std::string("KV gemma4.") + key + " is not a number");
    return static_cast<float>(*v);
}
const gguf::Kv& per_layer(const gguf::GgufFile& f, const char* key, int n) {
    const gguf::Kv& kv = need(f, key);
    if (!kv.is_array() || !kv.arr.is_numeric() || kv.arr.count != static_cast<std::uint64_t>(n)) bad(std::string("KV gemma4.") + key + " is not an array with one number per layer");
    return kv;
}

Config read(const gguf::GgufFile& f) {
    const auto arch = f.kv_string("general.architecture");
    if (!arch || *arch != "gemma4") bad("the model file is '" + std::string(arch ? *arch : "?") + "', this engine runs gemma4");
    Config c;
    c.n_layer = integer(f, "block_count");
    c.n_embd = integer(f, "embedding_length");
    c.n_ff = integer(f, "feed_forward_length");
    c.n_head = integer(f, "attention.head_count");
    c.n_expert = integer(f, "expert_count");
    c.n_expert_used = integer(f, "expert_used_count");
    c.n_ff_exp = integer(f, "expert_feed_forward_length");
    c.window = integer(f, "attention.sliding_window");
    c.context_train = integer(f, "context_length");
    c.rms_eps = real(f, "attention.layer_norm_rms_epsilon");
    c.logit_softcap = real(f, "final_logit_softcapping");
    c.rope_base = real(f, "rope.freq_base");
    c.rope_base_sliding = real(f, "rope.freq_base_swa");
    if (integer(f, "embedding_length_per_layer_input") != 0) bad("per-layer embeddings (E2B, E4B) are not supported");
    if (integer(f, "attention.shared_kv_layers") != 0) bad("shared KV layers (E2B, E4B) are not supported");
    if (c.n_expert < 1 || c.n_expert_used != 8 || c.n_layer < 1 || c.window < 1) bad("only the mixture-of-experts variant with 8 experts per token is supported");
    const int dim = integer(f, "attention.key_length"), dim_sliding = integer(f, "attention.key_length_swa");
    if (dim != integer(f, "attention.value_length") || dim_sliding != integer(f, "attention.value_length_swa")) bad("key and value heads differ in size");
    if (dim != integer(f, "rope.dimension_count") || dim_sliding != integer(f, "rope.dimension_count_swa")) bad("the rotary embedding does not cover the whole head");
    const gguf::Kv& kv = per_layer(f, "attention.head_count_kv", c.n_layer);
    const gguf::Kv& pattern = need(f, "attention.sliding_window_pattern");
    if (!pattern.is_array() || pattern.arr.elem_type != gguf::KvType::Bool || pattern.arr.count != static_cast<std::uint64_t>(c.n_layer)) bad("KV gemma4.attention.sliding_window_pattern is not one flag per layer");
    for (int i = 0; i < c.n_layer; ++i) {
        LayerShape l;
        l.sliding = pattern.arr.data[i] != 0;
        l.head_dim = l.sliding ? dim_sliding : dim;
        l.n_head_kv = static_cast<int>(kv.arr.i64_at(static_cast<std::uint64_t>(i)));
        if (l.n_head_kv < 1 || c.n_head % l.n_head_kv) bad("layer " + std::to_string(i) + ": the KV heads do not divide the query heads");
        c.layers.push_back(l);
    }
    const gguf::TensorInfo* emb = f.find_tensor("token_embd.weight");
    if (!emb || emb->n_dims != 2 || emb->ne[0] != static_cast<std::uint64_t>(c.n_embd)) bad("token_embd.weight is missing or has another width");
    c.n_vocab = static_cast<int>(emb->ne[1]);
    return c;
}

} // namespace

bool Config::from_gguf(const gguf::GgufFile& f, Config& out, std::string& error) {
    try {
        out = read(f);
        return true;
    } catch (const std::exception& e) {
        error = e.what();
        return false;
    }
}

} // namespace maavo::gemma4
