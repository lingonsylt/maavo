#pragma once
// Gemma 4 tokenizer: BPE over UTF-8 text with "▁" for spaces and <0xXX> byte tokens, identical to llama.cpp's tokenizer.ggml.model = "gemma4".
// The behaviour (not the code) follows llama.cpp src/llama-vocab.cpp, MIT, Copyright (c) 2023-2026 The ggml authors.
// A const Tokenizer may be used from many threads.
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "core/gguf/gguf.h"

namespace maavo::gemma4 {

class Tokenizer {
public:
    static std::unique_ptr<Tokenizer> from_gguf(const gguf::GgufFile& f, std::string& error);   // nullptr with `error`

    // parse_special: control tokens written in the text (<|turn>, <|think|>, ...) become those tokens. The user-defined ones (<|channel>, <|"|>, ...) always do.
    // No BOS is added.
    std::vector<std::int32_t> encode(std::string_view text, bool parse_special) const;
    // Raw bytes of a token; control tokens as their text.
    std::string piece(std::int32_t id) const;

    int n_vocab() const { return static_cast<int>(texts_.size()); }
    std::int32_t bos_id() const { return bos_; }
    bool is_eog(std::int32_t id) const;
    std::int32_t find(std::string_view text) const;   // -1 if absent

private:
    struct Special { std::string text; std::int32_t id = 0; bool control = false; };
    struct PairHash { std::size_t operator()(std::uint64_t v) const { v ^= v >> 31; v *= 0x9E3779B97F4A7C15ull; return static_cast<std::size_t>(v ^ (v >> 29)); } };
    struct Merge { std::int32_t rank = 0, merged = 0; };

    void encode_text(std::string_view text, std::vector<std::int32_t>& out) const;
    void encode_word(std::string_view word, std::vector<std::int32_t>& out) const;
    // Symbols are ids of `symbols_`: every token text and every text a merge names.
    std::int32_t symbol(std::string_view s) const { const auto it = symbol_ids_.find(s); return it == symbol_ids_.end() ? -1 : it->second; }

    std::vector<std::string> texts_;
    std::vector<std::uint8_t> types_;
    std::unordered_map<std::string_view, std::int32_t> ids_;          // keys point into texts_
    std::vector<std::unique_ptr<std::string>> extra_;                 // texts of symbols that are not tokens
    std::unordered_map<std::string_view, std::int32_t> symbol_ids_;   // a token's symbol is its id; others follow
    std::unordered_map<std::uint64_t, Merge, PairHash> merges_;
    std::vector<Special> specials_;                                   // longest first
    std::int32_t bytes_[256] = {};
    std::int32_t bos_ = -1, eos_ = -1;
    std::vector<std::int32_t> eog_;
};

} // namespace maavo::gemma4
