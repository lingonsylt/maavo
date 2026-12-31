#include "models/qwen4/config.h"

#include <cmath>
#include <sstream>

namespace maavo::model {
namespace {

template <typename T>
bool get_uint(const gguf::GgufFile& f, const char* key, T& out, std::string& err) {
    const gguf::Kv* kv = f.kv(key);
    if (!kv) { err = std::string("missing GGUF key ") + key; return false; }
    auto v = kv->as_u64();
    if (!v) { err = std::string("GGUF key ") + key + " is not an unsigned integer"; return false; }
    out = static_cast<T>(*v);
    return true;
}

bool get_f32(const gguf::GgufFile& f, const char* key, float& out, std::string& err) {
    const gguf::Kv* kv = f.kv(key);
    if (!kv) { err = std::string("missing GGUF key ") + key; return false; }
    auto v = kv->as_f64();
    if (!v) { err = std::string("GGUF key ") + key + " is not a number"; return false; }
    out = static_cast<float>(*v);
    return true;
}

const gguf::ArrayView* get_arr(const gguf::GgufFile& f, const char* key, std::string& err) {
    const gguf::Kv* kv = f.kv(key);
    if (!kv) { err = std::string("missing GGUF key ") + key; return nullptr; }
    if (!kv->is_array()) { err = std::string("GGUF key ") + key + " is not an array"; return nullptr; }
    return &kv->arr;
}

} // namespace

bool ModelConfig::is_ple(std::uint32_t il) const {
    for (std::int32_t l : ple_layers)
        if (l >= 0 && static_cast<std::uint32_t>(l) == il) return true;
    return false;
}

bool ModelConfig::from_gguf(const gguf::GgufFile& f, ModelConfig& c, std::string& err) {
    c = ModelConfig();
    auto arch = f.kv_string("general.architecture");
    if (!arch) { err = "missing general.architecture"; return false; }
    c.arch = std::string(*arch);
    const std::string p = c.arch + ".";
    auto key = [&](const char* suffix) { return p + suffix; };

#define U32(field, suffix) if (!get_uint(f, key(suffix).c_str(), c.field, err)) return false
    U32(n_layer_all, "block_count");
    U32(context_length, "context_length");
    U32(n_embd, "embedding_length");
    U32(n_head, "attention.head_count");
    U32(n_head_kv, "attention.head_count_kv");
    U32(head_dim, "attention.key_length");
    {
        std::uint32_t vlen = 0;
        if (!get_uint(f, key("attention.value_length").c_str(), vlen, err)) return false;
        if (vlen != c.head_dim) { err = "attention.key_length != attention.value_length (unsupported)"; return false; }
    }
    U32(n_rot, "rope.dimension_count");
    U32(n_expert, "expert_count");
    U32(n_expert_used, "expert_used_count");
    U32(n_ff_exp, "expert_feed_forward_length");
    U32(n_ff_shexp, "expert_shared_feed_forward_length");
    U32(n_nextn, "nextn_predict_layers");
    U32(ssm_conv_kernel, "ssm.conv_kernel");
    U32(ssm_d_state, "ssm.state_size");
    U32(ssm_n_group, "ssm.group_count");
    U32(ssm_dt_rank, "ssm.time_step_rank");
    U32(ssm_d_inner, "ssm.inner_size");
    U32(hc, "hyper_connection.count");
    U32(hc_lr, "hyper_connection.low_rank");
    U32(idx_n_head, "attention.indexer.head_count");
    U32(idx_head_dim, "attention.indexer.key_length");
    U32(idx_top_k, "attention.indexer.top_k");
    U32(ple_ngram, "ple.ngram_size");
    U32(ple_heads_per_ngram, "ple.heads_per_ngram");
    U32(ple_conv_kernel, "ple.conv_kernel");
    U32(ple_eos_token, "ple.eos_token_id");
    U32(ple_image_token, "ple.image_token_id");
    U32(ple_head_dim, "embedding_length_per_layer_input");
#undef U32
    if (!get_f32(f, key("rope.freq_base").c_str(), c.rope_freq_base, err)) return false;
    if (!get_f32(f, key("attention.layer_norm_rms_epsilon").c_str(), c.rms_eps, err)) return false;
    if (c.n_nextn > c.n_layer_all) { err = "nextn_predict_layers exceeds block_count"; return false; }
    c.n_layer = c.n_layer_all - c.n_nextn;

    const gguf::ArrayView* a = get_arr(f, key("rope.dimension_sections").c_str(), err);
    if (!a) return false;
    if (a->count != 4) { err = "rope.dimension_sections must have 4 entries"; return false; }
    for (int i = 0; i < 4; ++i) c.rope_sections[i] = static_cast<std::int32_t>(a->i64_at(i));

    a = get_arr(f, key("attention.recurrent_layers").c_str(), err);
    if (!a) return false;
    if (a->count != c.n_layer_all) { err = "attention.recurrent_layers length != block_count"; return false; }
    c.recurrent.resize(a->count);
    for (std::uint64_t i = 0; i < a->count; ++i) c.recurrent[i] = a->u64_at(i) != 0 ? 1 : 0;

    a = get_arr(f, key("attention.compress_ratios").c_str(), err);
    if (!a) return false;
    if (a->count != c.n_layer_all) { err = "attention.compress_ratios length != block_count"; return false; }
    c.compress_ratios.resize(a->count);
    for (std::uint64_t i = 0; i < a->count; ++i) c.compress_ratios[i] = static_cast<std::int32_t>(a->i64_at(i));

    a = get_arr(f, key("ple.layers").c_str(), err);
    if (!a) return false;
    for (std::uint64_t i = 0; i < a->count; ++i) c.ple_layers.push_back(static_cast<std::int32_t>(a->i64_at(i)));

    auto u64_arr = [&](const char* suffix, std::vector<std::uint64_t>& dst) {
        const gguf::ArrayView* arr = get_arr(f, key(suffix).c_str(), err);
        if (!arr) return false;
        for (std::uint64_t i = 0; i < arr->count; ++i) dst.push_back(arr->u64_at(i));
        return true;
    };
    if (!u64_arr("ple.layer_multipliers", c.ple_multipliers)) return false;
    if (!u64_arr("ple.head_offsets", c.ple_head_offsets)) return false;
    if (!u64_arr("ple.head_vocab_sizes", c.ple_head_vocab)) return false;

    const gguf::TensorInfo* te = f.find_tensor("token_embd.weight");
    if (!te) { err = "tensor token_embd.weight not found"; return false; }
    if (te->n_dims != 2 || te->ne[0] != c.n_embd) { err = "token_embd.weight shape does not match embedding_length"; return false; }
    c.n_vocab = static_cast<std::uint32_t>(te->ne[1]);
    return true;
}

bool ModelConfig::validate(std::string& err) const {
    auto fail = [&](const std::string& m) { err = "ModelConfig::validate: " + m; return false; };
    auto expect = [&](const char* name, std::uint64_t got, std::uint64_t want) {
        if (got != want) {
            err = std::string("ModelConfig::validate: ") + name + " = " + std::to_string(got) +
                  ", this engine supports " + std::to_string(want);
            return false;
        }
        return true;
    };
    if (arch != "qwen4exp") return fail("architecture is '" + arch + "', only 'qwen4exp' is supported");
    if (!expect("block_count", n_layer_all, 41)) return false;
    if (!expect("nextn_predict_layers", n_nextn, 1)) return false;
    if (!expect("trunk layers", n_layer, 40)) return false;
    if (!expect("embedding_length", n_embd, 2048)) return false;
    if (!expect("n_vocab", n_vocab, 248320)) return false;
    if (!expect("head_count", n_head, 16)) return false;
    if (!expect("head_count_kv", n_head_kv, 2)) return false;
    if (!expect("head_dim", head_dim, 256)) return false;
    if (!expect("rope.dimension_count", n_rot, 64)) return false;
    if (!expect("expert_count", n_expert, 256)) return false;
    if (!expect("expert_used_count", n_expert_used, 8)) return false;
    if (!expect("expert_feed_forward_length", n_ff_exp, 512)) return false;
    if (!expect("expert_shared_feed_forward_length", n_ff_shexp, 512)) return false;
    if (!expect("ssm.conv_kernel", ssm_conv_kernel, 4)) return false;
    if (!expect("ssm.state_size", ssm_d_state, 128)) return false;
    if (!expect("ssm.group_count", ssm_n_group, 16)) return false;
    if (!expect("ssm.time_step_rank", ssm_dt_rank, 32)) return false;
    if (!expect("ssm.inner_size", ssm_d_inner, 4096)) return false;
    if (ssm_dt_rank % ssm_n_group != 0) return fail("ssm.time_step_rank is not a multiple of ssm.group_count");
    if (!expect("hyper_connection.count", hc, 4)) return false;
    if (!expect("hyper_connection.low_rank", hc_lr, 256)) return false;
    if (!expect("indexer.head_count", idx_n_head, 4)) return false;
    if (!expect("indexer.key_length", idx_head_dim, 128)) return false;
    if (!expect("indexer.top_k", idx_top_k, 2048)) return false;
    if (!expect("ple.ngram_size", ple_ngram, 3)) return false;
    if (!expect("ple.heads_per_ngram", ple_heads_per_ngram, 8)) return false;
    if (!expect("ple.conv_kernel", ple_conv_kernel, 4)) return false;
    if (!expect("embedding_length_per_layer_input", ple_head_dim, 128)) return false;
    if (ple_head_dim * ple_n_heads() != n_embd) return fail("ple_head_dim * ple_n_heads != n_embd");
    if (ple_layers.size() != 1) return fail("exactly one PLE layer is supported");
    if (ple_layers[0] < 0 || static_cast<std::uint32_t>(ple_layers[0]) >= n_layer) return fail("ple.layers entry is out of range");
    if (ple_multipliers.size() != ple_ngram) return fail("ple.layer_multipliers length != ngram_size");
    if (ple_head_offsets.size() != ple_n_heads()) return fail("ple.head_offsets length != ple_n_heads");
    if (ple_head_vocab.size() != ple_n_heads()) return fail("ple.head_vocab_sizes length != ple_n_heads");
    for (std::uint64_t v : ple_head_vocab) if (v == 0) return fail("ple.head_vocab_sizes contains 0");
    if (ple_eos_token >= n_vocab) return fail("ple.eos_token_id out of vocabulary range");
    if (rope_sections[0] + rope_sections[1] + rope_sections[2] + rope_sections[3] != static_cast<int>(n_rot / 2) ||
        rope_sections[0] != 11 || rope_sections[1] != 11 || rope_sections[2] != 10 || rope_sections[3] != 0)
        return fail("rope.dimension_sections must be [11, 11, 10, 0]");
    if (rope_freq_base != 10000000.0f) return fail("rope.freq_base must be 1e7");
    if (std::fabs(rms_eps - 1e-6f) > 1e-12f) return fail("rms epsilon must be 1e-6");
    if (context_length == 0) return fail("context_length is 0");
    if (recurrent.size() != n_layer_all || compress_ratios.size() != n_layer_all) return fail("layer pattern arrays have the wrong length");
    // layer pattern: GDN blocks have ratio 0; QSA blocks (including the MTP block) ratio 4
    std::uint32_t n_gdn = 0, n_qsa = 0;
    for (std::uint32_t il = 0; il < n_layer_all; ++il) {
        if (recurrent[il]) {
            ++n_gdn;
            if (compress_ratios[il] != 0) return fail("a recurrent block has a non-zero compress ratio");
        } else {
            if (compress_ratios[il] != 4) return fail("QSA block " + std::to_string(il) + " has compress ratio " + std::to_string(compress_ratios[il]) + ", only 4 is supported");
            if (il < n_layer) ++n_qsa;
        }
    }
    if (n_gdn != 30 || n_qsa != 10) return fail("expected 30 GDN and 10 QSA trunk blocks, got " + std::to_string(n_gdn) + " and " + std::to_string(n_qsa));
    if (recurrent[mtp_layer()]) return fail("the MTP block must be a QSA block");
    if (idx_top_k % static_cast<std::uint32_t>(compress_ratios[3]) != 0) return fail("indexer.top_k is not a multiple of the k-pool size");
    return true;
}

std::string ModelConfig::describe() const {
    std::ostringstream s;
    s << "arch=" << arch << " blocks=" << n_layer_all << " (trunk " << n_layer << ", nextn " << n_nextn << ")"
      << " n_embd=" << n_embd << " n_vocab=" << n_vocab << " hc=" << hc
      << " heads=" << n_head << "/" << n_head_kv << "x" << head_dim << " n_rot=" << n_rot
      << " experts=" << n_expert << "/" << n_expert_used << " ff=" << n_ff_exp
      << " gdn(Vheads=" << ssm_dt_rank << " QKheads=" << ssm_n_group << " dim=" << ssm_d_state << ")"
      << " indexer(h=" << idx_n_head << " d=" << idx_head_dim << " top_k=" << idx_top_k << ")"
      << " ple_n_heads=" << ple_n_heads();
    return s.str();
}

} // namespace maavo::model
