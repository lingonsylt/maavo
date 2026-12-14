// See unicode.h for the provenance and the MIT notice (llama.cpp port).
#include "core/tokenizer/unicode.h"

#include <array>
#include <cassert>

namespace maavo::tok {

FlagTable::FlagTable() {
    index_.assign(kMaxCodepoints >> 8, 0);
    std::vector<std::uint16_t> flat(kMaxCodepoints, kUndefined);
    for (std::size_t i = 0; i < kFlagRangesCount; ++i) {
        const std::uint32_t begin = kFlagRanges[i].first;
        const std::uint32_t end = i + 1 < kFlagRangesCount ? kFlagRanges[i + 1].first : kMaxCodepoints;
        for (std::uint32_t c = begin; c < end; ++c) flat[c] = kFlagRanges[i].flags;
    }
    // Deduplicate 256-entry pages.
    std::vector<std::vector<std::uint16_t>> unique_pages;
    for (std::size_t p = 0; p < (kMaxCodepoints >> 8); ++p) {
        const std::uint16_t* page = &flat[p * 256];
        std::size_t found = unique_pages.size();
        for (std::size_t u = 0; u < unique_pages.size(); ++u) {
            if (std::equal(page, page + 256, unique_pages[u].begin())) { found = u; break; }
        }
        if (found == unique_pages.size()) unique_pages.emplace_back(page, page + 256);
        index_[p] = static_cast<std::uint16_t>(found);
    }
    pages_.reserve(unique_pages.size() * 256);
    for (const auto& u : unique_pages) pages_.insert(pages_.end(), u.begin(), u.end());
}

const FlagTable& FlagTable::instance() {
    static const FlagTable t;
    return t;
}

// ---- UTF-8 ------------------------------------------------------------------

namespace {

// Port of unicode_cpt_from_utf8 plus the catch in unicode_cpts_from_utf8.
// Returns the codepoint and advances `i`; invalid input gives 0xFFFD, i += 1.
inline std::uint32_t decode_one(const unsigned char* s, std::size_t n, std::size_t& i) {
    const unsigned char b0 = s[i];
    if (!(b0 & 0x80)) { i += 1; return b0; }
    if (!(b0 & 0x40)) { i += 1; return 0xFFFD; }
    auto cont = [&](std::size_t k) { return (s[i + k] & 0xC0) == 0x80; };
    if (!(b0 & 0x20)) {
        if (i + 1 >= n || !cont(1)) { i += 1; return 0xFFFD; }
        const std::uint32_t r = ((b0 & 0x1Fu) << 6) | (s[i + 1] & 0x3Fu);
        if (r < 0x80) { i += 1; return 0xFFFD; }
        i += 2;
        return r;
    }
    if (!(b0 & 0x10)) {
        if (i + 2 >= n || !cont(1) || !cont(2)) { i += 1; return 0xFFFD; }
        const std::uint32_t r = ((b0 & 0x0Fu) << 12) | ((s[i + 1] & 0x3Fu) << 6) | (s[i + 2] & 0x3Fu);
        if (r < 0x800) { i += 1; return 0xFFFD; }
        i += 3;
        return r;
    }
    if (!(b0 & 0x08)) {
        if (i + 3 >= n || !cont(1) || !cont(2) || !cont(3)) { i += 1; return 0xFFFD; }
        const std::uint32_t r = ((b0 & 0x07u) << 18) | ((s[i + 1] & 0x3Fu) << 12) |
                                ((s[i + 2] & 0x3Fu) << 6) | (s[i + 3] & 0x3Fu);
        if (r < 0x10000 || r > 0x10FFFF) { i += 1; return 0xFFFD; }
        i += 4;
        return r;
    }
    i += 1;  // 0xF8..0xFF: "failed to convert utf8 to codepoint"
    return 0xFFFD;
}

} // namespace

void utf8_to_cpts(std::string_view str, std::vector<std::uint32_t>& out) {
    const auto* s = reinterpret_cast<const unsigned char*>(str.data());
    const std::size_t n = str.size();
    out.clear();
    out.reserve(n);
    std::size_t i = 0;
    while (i < n) {
        if (s[i] < 0x80) { out.push_back(s[i]); ++i; continue; }
        out.push_back(decode_one(s, n, i));
    }
}

void append_utf8(std::uint32_t cpt, std::string& out) {
    if (cpt <= 0x7F) {
        out.push_back(static_cast<char>(cpt));
    } else if (cpt <= 0x7FF) {
        out.push_back(static_cast<char>(0xC0 | (cpt >> 6)));
        out.push_back(static_cast<char>(0x80 | (cpt & 0x3F)));
    } else if (cpt <= 0xFFFF) {
        out.push_back(static_cast<char>(0xE0 | (cpt >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cpt >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cpt & 0x3F)));
    } else {
        // llama.cpp throws for > 0x10FFFF; utf8_to_cpts never produces such a value.
        assert(cpt <= 0x10FFFF);
        out.push_back(static_cast<char>(0xF0 | (cpt >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cpt >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cpt >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cpt & 0x3F)));
    }
}

// ---- GPT-2 byte <-> unicode ---------------------------------------------------

namespace {

struct ByteMaps {
    std::array<ByteChar, 256> to_utf8{};
    std::array<std::uint32_t, 256> to_cpt{};
    std::vector<int> from_cpt;  // indexed by codepoint, -1 = none
    ByteMaps() {
        auto direct = [](int ch) {
            return (ch >= 0x21 && ch <= 0x7E) || (ch >= 0xA1 && ch <= 0xAC) || (ch >= 0xAE && ch <= 0xFF);
        };
        int n = 0;
        for (int ch = 0; ch < 256; ++ch) {
            to_cpt[ch] = direct(ch) ? static_cast<std::uint32_t>(ch) : static_cast<std::uint32_t>(256 + n++);
        }
        std::uint32_t max_cpt = 0;
        for (int ch = 0; ch < 256; ++ch) {
            std::string u;
            append_utf8(to_cpt[ch], u);
            assert(u.size() <= 2);
            to_utf8[ch].len = static_cast<std::uint8_t>(u.size());
            to_utf8[ch].bytes[0] = u[0];
            to_utf8[ch].bytes[1] = u.size() > 1 ? u[1] : 0;
            if (to_cpt[ch] > max_cpt) max_cpt = to_cpt[ch];
        }
        from_cpt.assign(max_cpt + 1, -1);
        for (int ch = 0; ch < 256; ++ch) from_cpt[to_cpt[ch]] = ch;
    }
};

const ByteMaps& byte_maps() {
    static const ByteMaps m;
    return m;
}

} // namespace

const ByteChar& byte_to_utf8(std::uint8_t b) { return byte_maps().to_utf8[b]; }

int cpt_to_byte(std::uint32_t cpt) {
    const auto& m = byte_maps().from_cpt;
    return cpt < m.size() ? m[cpt] : -1;
}

// ---- Qwen3.5 pre-tokenizer ----------------------------------------------------

void qwen35_split(const std::uint32_t* cpts, std::size_t n, std::vector<std::uint32_t>& lengths) {
    const FlagTable& table = FlagTable::instance();
    constexpr std::uint32_t kOut = 0xFFFFFFFFu;
    constexpr std::uint16_t kLM = kLetter | kAccent;
    constexpr std::uint16_t kWLMN = kWhitespace | kLetter | kAccent | kNumber;

    // Flags and codepoint of position `pos`; outside [0, n) they are 0 and kOut,
    // exactly like llama.cpp's _get_flags / _get_cpt for the single-segment case.
    auto get_cpt = [&](std::size_t pos) -> std::uint32_t { return pos < n ? cpts[pos] : kOut; };
    auto get_flags = [&](std::size_t pos) -> std::uint16_t { return pos < n ? table.get(cpts[pos]) : 0; };
    auto lower = [](std::uint32_t c) -> std::uint32_t { return (c >= 'A' && c <= 'Z') ? c + 32 : c; };

    std::size_t prev_end = 0;
    auto add_token = [&](std::size_t end) -> std::size_t {
        const std::size_t len = end - prev_end;
        if (len > 0) lengths.push_back(static_cast<std::uint32_t>(len));
        prev_end = end;
        return len;
    };

    std::size_t pos = 0;
    while (pos < n) {
        const std::uint32_t cpt = cpts[pos];
        const std::uint16_t flags = get_flags(pos);

        // (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if (cpt == '\'' && pos + 1 < n) {
            const std::uint32_t c1 = lower(get_cpt(pos + 1));
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                pos += add_token(pos + 2);
                continue;
            }
            if (pos + 2 < n) {
                const std::uint32_t c2 = lower(get_cpt(pos + 2));
                if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                    pos += add_token(pos + 3);
                    continue;
                }
            }
        }

        // [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if (!(cpt == '\r' || cpt == '\n' || (flags & kNumber))) {
            if ((flags & kLM) || (get_flags(pos + 1) & kLM)) {
                ++pos;
                while (get_flags(pos) & kLM) ++pos;
                add_token(pos);
                continue;
            }
        }

        // \p{N}
        if (flags & kNumber) {
            ++pos;
            add_token(pos);
            continue;
        }

        // <space>?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        std::uint16_t flags2 = (cpt == ' ') ? get_flags(pos + 1) : flags;
        if (!(flags2 & kWLMN) && flags) {
            pos += (cpt == ' ');
            while (!(flags2 & kWLMN) && flags2) flags2 = get_flags(++pos);
            std::uint32_t cpt2 = get_cpt(pos);
            while (cpt2 == '\r' || cpt2 == '\n') cpt2 = get_cpt(++pos);
            add_token(pos);
            continue;
        }

        std::size_t num_ws = 0;
        std::size_t last_end_r_or_n = 0;
        while (get_flags(pos + num_ws) & kWhitespace) {
            const std::uint32_t c = get_cpt(pos + num_ws);
            if (c == '\r' || c == '\n') last_end_r_or_n = pos + num_ws + 1;
            ++num_ws;
        }

        // \s*[\r\n]+
        if (last_end_r_or_n > 0) {
            pos = last_end_r_or_n;
            add_token(pos);
            continue;
        }

        // \s+(?!\S)
        if (num_ws > 1 && get_cpt(pos + num_ws) != kOut) {
            pos += num_ws - 1;
            add_token(pos);
            continue;
        }

        // \s+
        if (num_ws > 0) {
            pos += num_ws;
            add_token(pos);
            continue;
        }

        // no match
        add_token(++pos);
    }
}

} // namespace maavo::tok
