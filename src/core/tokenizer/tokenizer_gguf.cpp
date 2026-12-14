// Tokenizer::from_gguf: reads the tokenizer KVs of a GGUF (src/core/gguf).
#include "core/gguf/gguf.h"
#include "core/tokenizer/tokenizer.h"

namespace maavo::tok {

namespace {

bool read_ids(const gguf::GgufFile& f, const char* key, std::int32_t& out, std::string& error) {
    const gguf::Kv* kv = f.kv(key);
    if (!kv) return true;  // absent: stays -1
    const auto v = kv->as_i64();
    if (!v || *v < -1 || *v > 0x7FFFFFFF) {
        error = std::string("KV ") + key + " is not a usable token id";
        return false;
    }
    out = static_cast<std::int32_t>(*v);
    return true;
}

bool read_bool(const gguf::GgufFile& f, const char* key, bool& out, std::string& error) {
    const gguf::Kv* kv = f.kv(key);
    if (!kv) return true;
    const auto v = kv->as_bool();
    if (!v) {
        error = std::string("KV ") + key + " is not a bool";
        return false;
    }
    out = *v;
    return true;
}

} // namespace

std::unique_ptr<Tokenizer> Tokenizer::from_gguf(const gguf::GgufFile& f, std::string& error) {
    VocabSource src;
    const auto model = f.kv_string("tokenizer.ggml.model");
    if (!model) {
        error = "KV tokenizer.ggml.model is missing or not a string";
        return nullptr;
    }
    src.model = std::string(*model);
    if (const auto pre = f.kv_string("tokenizer.ggml.pre")) src.pre = std::string(*pre);
    // llama.cpp treats a missing "pre" as "default", which is not our pre-tokenizer: create() refuses it.

    const gguf::Kv* tokens = f.kv("tokenizer.ggml.tokens");
    if (!tokens || !tokens->is_array() || !tokens->arr.is_string()) {
        error = "KV tokenizer.ggml.tokens is missing or not a string array";
        return nullptr;
    }
    src.tokens.reserve(tokens->arr.count);
    for (std::uint64_t i = 0; i < tokens->arr.count; ++i) src.tokens.push_back(tokens->arr.string_at(i));

    if (const gguf::Kv* types = f.kv("tokenizer.ggml.token_type")) {
        if (!types->is_array() || !types->arr.is_numeric()) {
            error = "KV tokenizer.ggml.token_type is not a numeric array";
            return nullptr;
        }
        src.types.reserve(types->arr.count);
        for (std::uint64_t i = 0; i < types->arr.count; ++i) {
            src.types.push_back(static_cast<std::int32_t>(types->arr.i64_at(i)));
        }
    }
    if (const gguf::Kv* merges = f.kv("tokenizer.ggml.merges")) {
        if (!merges->is_array() || !merges->arr.is_string()) {
            error = "KV tokenizer.ggml.merges is not a string array";
            return nullptr;
        }
        src.merges.reserve(merges->arr.count);
        for (std::uint64_t i = 0; i < merges->arr.count; ++i) src.merges.push_back(merges->arr.string_at(i));
    }
    if (!read_ids(f, "tokenizer.ggml.bos_token_id", src.bos_id, error) ||
        !read_ids(f, "tokenizer.ggml.eos_token_id", src.eos_id, error) ||
        !read_ids(f, "tokenizer.ggml.padding_token_id", src.pad_id, error) ||
        !read_bool(f, "tokenizer.ggml.add_bos_token", src.add_bos, error) ||
        !read_bool(f, "tokenizer.ggml.add_eos_token", src.add_eos, error) ||
        !read_bool(f, "tokenizer.ggml.clean_spaces", src.clean_spaces, error)) {
        return nullptr;
    }
    return create(src, error);
}

} // namespace maavo::tok
