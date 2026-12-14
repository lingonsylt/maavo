#pragma once
// Byte-level BPE tokenizer for Qwen4-35B-A3B, identical to llama.cpp's
// llm_tokenizer_bpe for tokenizer.ggml.model = "gpt2" and
// tokenizer.ggml.pre in {"qwen4", "qwen35"} (LLAMA_VOCAB_PRE_TYPE_QWEN35).
//
// Ported from llama.cpp src/llama-vocab.cpp (llm_tokenizer_bpe_session,
// tokenizer_st_partition, token_to_piece, llama_decode_text) and src/unicode.cpp,
// Unsloth fork build 13042, commit 68f578885. MIT License, Copyright (c) 2023-2026
// The ggml authors (full text in ref/llama.cpp/LICENSE; the notice is repeated in
// unicode.h). The data structures are new (open-addressing hash tables, no
// std::regex, no per-word allocation); the observable behaviour is the reference.
//
// Anything the reference supports but this model does not use (other pre-tokenizer
// types, SPM/UGM/WPM, NFC normalizer, metaspace, lstrip/rstrip token attributes,
// BYTE-typed tokens) is rejected when the tokenizer is created, never approximated.
//
// Thread safety: a const Tokenizer may be used from many threads; each call
// uses its own scratch memory.
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace maavo::gguf { class GgufFile; }

namespace maavo::tok {

// llama_token_attr values that matter here (same meaning as llama.cpp).
enum TokenAttr : std::uint32_t {
    kAttrUndefined = 0,
    kAttrUnknown = 1u << 0,
    kAttrUnused = 1u << 1,
    kAttrNormal = 1u << 2,
    kAttrControl = 1u << 3,
    kAttrUserDefined = 1u << 4,
    kAttrByte = 1u << 5,
};

// Everything the tokenizer reads from a model file. String views only need to
// stay valid during Tokenizer::create (it copies them).
struct VocabSource {
    std::string model;                       // tokenizer.ggml.model
    std::string pre;                         // tokenizer.ggml.pre
    std::vector<std::string_view> tokens;    // tokenizer.ggml.tokens
    std::vector<std::int32_t> types;         // tokenizer.ggml.token_type (may be empty: all NORMAL)
    std::vector<std::string_view> merges;    // tokenizer.ggml.merges
    std::int32_t bos_id = -1;                // tokenizer.ggml.bos_token_id
    std::int32_t eos_id = -1;                // tokenizer.ggml.eos_token_id
    std::int32_t pad_id = -1;                // tokenizer.ggml.padding_token_id
    bool add_bos = false;                    // tokenizer.ggml.add_bos_token (llama.cpp default for BPE: false)
    bool add_eos = false;                    // tokenizer.ggml.add_eos_token
    bool clean_spaces = false;               // tokenizer.ggml.clean_spaces (must be false)
};

class Tokenizer {
public:
    // nullptr and `error` set on failure (unsupported model, inconsistent vocab, ...).
    static std::unique_ptr<Tokenizer> create(const VocabSource& src, std::string& error);
    // Reads the tokenizer KVs of a GGUF file (shard 1 carries them).
    static std::unique_ptr<Tokenizer> from_gguf(const gguf::GgufFile& file, std::string& error);
    ~Tokenizer();
    Tokenizer(const Tokenizer&) = delete;
    Tokenizer& operator=(const Tokenizer&) = delete;

    // ---- encode ----
    // llama.cpp: llama_tokenize(vocab, text, add_special, parse_special).
    // parse_special=false: CONTROL and UNKNOWN token texts inside `text` are
    // tokenized as plain text. Appends to `out`. Never throws on content
    // (invalid UTF-8 included: each bad byte becomes U+FFFD, like llama.cpp).
    void encode(std::string_view text, bool parse_special, bool add_special,
                std::vector<std::int32_t>& out) const;
    std::vector<std::int32_t> encode(std::string_view text, bool parse_special,
                                     bool add_special = false) const;

    // ---- decode ----
    // llama.cpp: llama_token_to_piece(vocab, id, lstrip=0, special). Appends the
    // raw bytes of the piece. CONTROL/UNKNOWN pieces are empty unless `special`;
    // UNUSED and out-of-range ids always give an empty piece.
    void append_piece(std::int32_t id, bool special, std::string& out) const;
    std::string decode(const std::int32_t* ids, std::size_t n, bool special) const;
    std::string decode(const std::vector<std::int32_t>& ids, bool special) const {
        return decode(ids.data(), ids.size(), special);
    }

    // ---- vocabulary queries ----
    std::int32_t n_vocab() const { return n_vocab_; }
    std::string_view token_text(std::int32_t id) const;  // raw vocab string (byte-encoded form)
    std::uint32_t attr(std::int32_t id) const;
    std::int32_t find_token(std::string_view text) const;  // -1 if absent
    std::int32_t bos_id() const { return bos_id_; }
    std::int32_t eos_id() const { return eos_id_; }
    std::int32_t pad_id() const { return pad_id_; }
    // llama.cpp llama_vocab_is_eog.
    bool is_eog(std::int32_t id) const;
    const std::vector<std::int32_t>& eog_ids() const { return eog_ids_; }  // ascending
    bool add_bos() const { return add_bos_; }
    bool add_eos() const { return add_eos_; }
    std::size_t n_merges() const { return n_merges_; }
    // Special tokens in the order llama.cpp partitions with (longest text first, ties by id).
    const std::vector<std::int32_t>& special_ids() const { return specials_; }

private:
    Tokenizer();
    struct Impl;
    std::unique_ptr<Impl> impl_;
    std::int32_t n_vocab_ = 0;
    std::int32_t bos_id_ = -1, eos_id_ = -1, pad_id_ = -1;
    bool add_bos_ = false, add_eos_ = false;
    std::size_t n_merges_ = 0;
    std::vector<std::int32_t> eog_ids_;
    std::vector<std::int32_t> specials_;
};

// Turns a stream of token ids into text that is always valid to print: bytes of
// an incomplete trailing UTF-8 sequence are held back until the sequence is
// complete (a code point split across tokens is never emitted in pieces).
// Invalid sequences that can never become valid are passed through at once, so the
// stream never stalls. The concatenation of every push() result and finish() equals
// Tokenizer::decode of the same ids, byte for byte.
class StreamDecoder {
public:
    explicit StreamDecoder(const Tokenizer& t, bool special = true) : tok_(&t), special_(special) {}
    std::string push(std::int32_t id);
    // Bytes still held (an incomplete sequence at the end of the stream), raw.
    std::string finish();
    void reset() { held_.clear(); }
    std::size_t held_bytes() const { return held_.size(); }

private:
    const Tokenizer* tok_;
    bool special_;
    std::string held_;
};

} // namespace maavo::tok
