#pragma once
// An image on its way from the API layer to an engine: resized and normalised, with the number of tokens it takes. No decoding, no HIP.
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace maavo {

struct ImageSize {
    int w = 0, h = 0;
    bool operator==(const ImageSize& o) const { return w == o.w && h == o.h; }
};

// Throws for an image that no resize can turn into something useful, before any memory is spent on it.
inline void check_aspect_ratio(ImageSize in) {
    if (in.w <= 0 || in.h <= 0) throw std::runtime_error("image size " + std::to_string(in.w) + "x" + std::to_string(in.h) + " is not positive");
    if (std::max(in.w, in.h) > std::int64_t(200) * std::min(in.w, in.h))
        throw std::runtime_error("unsupported image: the aspect ratio of " + std::to_string(in.w) + "x" + std::to_string(in.h) + " is above 200:1");
}

struct PreprocessedImage {
    ImageSize size;               // pixels, multiples of the model's patch grid
    std::vector<float> pixels;    // interleaved RGB, normalised as the model expects
    int grid_w = 0, grid_h = 0;   // image tokens per row / column
    int n_tokens() const { return grid_w * grid_h; }
};

} // namespace maavo
