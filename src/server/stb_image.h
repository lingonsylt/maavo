#pragma once
// The only access to third_party/stb/stb_image.h (task M11.3a). PNG and JPEG from memory; every limit on the image itself is in image_input.cpp.
#include <cstddef>
#include <memory>
#include <string>

namespace maavo::server::stb {

constexpr int kMaxSide = 100000;   // STBI_MAX_DIMENSIONS: 50,000,000 pixels at 200:1 are 100,000 x 500

struct Free { void operator()(unsigned char* p) const; };
struct Pixels {
    int w = 0, h = 0, channels = 0;   // 1 grey, 2 grey + alpha, 3 RGB, 4 RGBA; 8 bits each
    std::unique_ptr<unsigned char, Free> data;
};

// Size from the header. False with the decoder's reason.
bool read_header(const unsigned char* file, std::size_t n, int& w, int& h, std::string& error);
// Decodes the file. No single allocation may exceed `max_alloc` bytes: compressed data can unpack to far more than the header announces.
bool decode(const unsigned char* file, std::size_t n, std::size_t max_alloc, Pixels& out, std::string& error);

} // namespace maavo::server::stb
