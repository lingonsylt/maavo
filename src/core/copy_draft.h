#pragma once
// Drafts copied from the text ("prompt lookup"): when the last `min_match` tokens of the sequence occurred before, the tokens that followed their latest earlier occurrence are proposed as the
// next ones. Header-only, no GPU: the decode loop (engine/spec.cpp) verifies the proposal in a window pass like any other draft.
// The result is a function of the token sequence alone (not of the calls before), so a request that pauses and resumes proposes the same drafts as an uninterrupted one.
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <new>
#include <stdexcept>
#include <vector>

namespace maavo {

class CopyFinder {
public:
    // n_vocab: proposals stop before a token outside [0, n_vocab) (placeholders of images)
    CopyFinder(int min_match, std::int32_t n_vocab) : m_(min_match), n_vocab_(n_vocab), table_(static_cast<std::int32_t*>(std::calloc(kSlots, sizeof(std::int32_t)))) {
        if (m_ < 1) throw std::invalid_argument("CopyFinder: min_match must be positive");
        if (!table_) throw std::bad_alloc();
        for (int i = 0; i < m_; ++i) top_ *= kMul;
    }
    // seq: the sequence so far; between calls it may only grow. Writes up to `want` tokens to out and returns how many (0: no earlier occurrence).
    // When the occurrence reaches the end of the sequence (a repeating pattern), the proposal continues with its own tokens.
    int find(const std::vector<std::int32_t>& seq, int want, std::int32_t* out) {
        const std::size_t n = seq.size(), m = static_cast<std::size_t>(m_);
        if (n < fed_) throw std::logic_error("CopyFinder: the sequence became shorter");
        for (; fed_ < n; ++fed_) {
            if (fed_ >= m) table_.get()[slot()] = static_cast<std::int32_t>(fed_);   // the window that ends before token fed_
            hash_ = hash_ * kMul + digit(seq[fed_]) - (fed_ >= m ? top_ * digit(seq[fed_ - m]) : 0);
        }
        if (n <= m) return 0;
        const std::size_t src = static_cast<std::size_t>(table_.get()[slot()]);   // 0: empty slot
        if (src == 0) return 0;
        for (std::size_t i = 1; i <= m; ++i)
            if (seq[src - i] != seq[n - i]) return 0;   // another window with the same slot
        int k = 0;
        for (; k < want; ++k) {
            const std::size_t at = src + static_cast<std::size_t>(k);
            const std::int32_t t = at < n ? seq[at] : out[at - n];
            if (t < 0 || t >= n_vocab_) break;
            out[k] = t;
        }
        return k;
    }

private:
    static constexpr int kBits = 20;   // 4 MiB, of which only the pages in use are touched; a 128K context fills one slot in eight
    static constexpr std::size_t kSlots = std::size_t(1) << kBits;
    static constexpr std::uint64_t kMul = 0x9E3779B97F4A7C15ull;
    static std::uint64_t digit(std::int32_t t) { return static_cast<std::uint64_t>(static_cast<std::uint32_t>(t)) + 1; }
    std::size_t slot() const {   // the low bits of a polynomial hash modulo 2^64 are weak: mix first
        std::uint64_t h = hash_;
        h ^= h >> 32;
        h *= 0xD6E8FEB86659FD93ull;
        return static_cast<std::size_t>(h >> (64 - kBits));
    }
    struct Free { void operator()(std::int32_t* p) const { std::free(p); } };
    int m_;
    std::int32_t n_vocab_;
    std::unique_ptr<std::int32_t, Free> table_;   // slot -> end position of the latest window with this hash
    std::uint64_t hash_ = 0, top_ = 1;            // hash of the last m tokens fed; kMul^m
    std::size_t fed_ = 0;
};

} // namespace maavo
