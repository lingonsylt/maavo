#pragma once
// Unicode helpers and the Qwen3.5/Qwen4 pre-tokenizer, ported from llama.cpp.
//
// Port of llama.cpp src/unicode.cpp (unicode_regex_split_custom_qwen35,
// unicode_cpts_from_utf8, the GPT-2 byte<->unicode maps), Unsloth fork build
// 13042, commit 68f578885.
//
// MIT License. Copyright (c) 2023-2026 The ggml authors.
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions: The above copyright
// notice and this permission notice shall be included in all copies or
// substantial portions of the Software. THE SOFTWARE IS PROVIDED "AS IS",
// WITHOUT WARRANTY OF ANY KIND. (Full text: ref/llama.cpp/LICENSE.)
//
// Platform independent. No regex library: the splitter is the same hand-written
// state machine llama.cpp uses for this exact expression, so its behaviour on
// every input (including invalid UTF-8) is the reference behaviour by construction.
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace maavo::tok {

// Bits of the per-codepoint flag word (same values as llama.cpp's unicode_cpt_flags).
enum CptFlag : std::uint16_t {
    kUndefined = 0x0001,
    kNumber = 0x0002,      // \p{N}
    kLetter = 0x0004,      // \p{L}
    kSeparator = 0x0008,   // \p{Z}
    kAccent = 0x0010,      // \p{M}
    kPunct = 0x0020,       // \p{P}
    kSymbol = 0x0040,      // \p{S}
    kControl = 0x0080,     // \p{C}
    kWhitespace = 0x0100,  // \s
    kLower = 0x0200,
    kUpper = 0x0400,
    kNfd = 0x0800,
};

struct FlagRange {
    std::uint32_t first;
    std::uint16_t flags;
};
extern const FlagRange kFlagRanges[];  // generated: unicode_tables.cpp
extern const std::size_t kFlagRangesCount;

constexpr std::uint32_t kMaxCodepoints = 0x110000;

// Two-level lookup table built once from kFlagRanges.
class FlagTable {
public:
    static const FlagTable& instance();
    std::uint16_t get(std::uint32_t cpt) const {
        if (cpt >= kMaxCodepoints) return kUndefined;
        return pages_[static_cast<std::size_t>(index_[cpt >> 8]) * 256 + (cpt & 255)];
    }

private:
    FlagTable();
    std::vector<std::uint16_t> index_;
    std::vector<std::uint16_t> pages_;
};

// llama.cpp unicode_cpts_from_utf8: an invalid sequence yields U+FFFD and
// advances ONE byte (so a 3-byte lead with bad continuation gives up to 3 FFFD).
// Never throws.
void utf8_to_cpts(std::string_view s, std::vector<std::uint32_t>& out);
// Appends the UTF-8 encoding of cpt (llama.cpp unicode_cpt_to_utf8; cpt must be
// < 0x110000, as every value produced by utf8_to_cpts is).
void append_utf8(std::uint32_t cpt, std::string& out);

// GPT-2 byte <-> unicode mapping (bytes_to_unicode).
// byte_to_utf8(b) is the 1 or 2 byte UTF-8 string of the mapped character.
struct ByteChar {
    char bytes[2];
    std::uint8_t len;
};
const ByteChar& byte_to_utf8(std::uint8_t b);
// Codepoint -> original byte, or -1 if the codepoint is not one of the 256.
int cpt_to_byte(std::uint32_t cpt);

// Pre-tokenizer for tokenizer.ggml.pre = "qwen35" / "qwen4" (LLAMA_VOCAB_PRE_TYPE_QWEN35).
// Regex (llama-vocab.cpp:410-415):
//   (?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}
//   | ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
// Appends the length (in codepoints) of each consecutive word to `lengths`.
void qwen35_split(const std::uint32_t* cpts, std::size_t n, std::vector<std::uint32_t>& lengths);

} // namespace maavo::tok
