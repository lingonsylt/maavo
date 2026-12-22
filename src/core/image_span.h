#pragma once
// Images inside a token sequence (M11.3b): where they stand and which rotary positions the tokens get (docs/spec/qwen4exp_vision.md section 7.3). Shared by the engine, the
// CPU reference tool and the tests; no HIP.
//
// Rank and position are two things. The rank is the index of a token in the sequence: it selects the KV row and the pooled block, orders causality and drives every recurrent state.
// The position (t, h, w) is used only by the rotary embedding. A text token has t = h = w; the tokens of an image that starts at position p have t = p, h = p + row, w = p + column, and the
// token after the image has position p + max(nx, ny). Without an image the position is the rank.
#include <algorithm>
#include <cstdint>
#include <vector>

#include "core/image_ids.h"

namespace maavo {

struct ImageSpan {
    int first = 0;             // rank of its first token
    int nx = 0, ny = 0;        // tokens per row and column; the tokens stand row by row
    std::uint64_t hash = 0;    // image_content_hash (core/image_ids.h)
    int count() const { return nx * ny; }
    int end() const { return first + nx * ny; }
    bool operator==(const ImageSpan& o) const { return first == o.first && nx == o.nx && ny == o.ny && hash == o.hash; }
};

struct RopePos {
    int t = 0, h = 0, w = 0;
    bool operator==(const RopePos& o) const { return t == o.t && h == o.h && w == o.w; }
};

// Rotary position of the token of rank `rank`. `images`: by ascending `first`, not overlapping.
inline RopePos rope_position(const std::vector<ImageSpan>& images, int rank) {
    int shift = 0;   // rank - position of the text before `rank`
    for (const ImageSpan& s : images) {
        if (rank < s.first) break;
        if (rank < s.end()) {
            const int p = s.first - shift, i = rank - s.first;
            return {p, p + i / s.nx, p + i % s.nx};
        }
        shift += s.count() - std::max(s.nx, s.ny);
    }
    return {rank - shift, rank - shift, rank - shift};
}

// Drops the images that start at rank n or later (the sequence was cut to n tokens). An image that the cut goes through stays: the tokens that follow must be its own.
inline void trim_images(std::vector<ImageSpan>& images, int n) {
    while (!images.empty() && images.back().first >= n) images.pop_back();
}

// True when token `id` may stand at rank `rank`: inside an image only that image's own token, elsewhere no image token.
inline bool image_token_fits(const std::vector<ImageSpan>& images, int rank, std::int32_t id) {
    for (const ImageSpan& s : images)
        if (rank >= s.first && rank < s.end()) return id == image_token_id(s.hash, rank - s.first);
    return id >= 0;
}

} // namespace maavo
