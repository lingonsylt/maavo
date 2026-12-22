#pragma once
// Images of a chat request (task M11.3a): inline base64 -> PNG or JPEG file -> RGB8 -> the resized, normalised image of cpu/ref/vision.h. CPU only.
// Nothing here fetches anything, and no message contains file content.
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "cpu/ref/vision.h"

namespace maavo::server {

constexpr std::int64_t kMaxImagePixels = 50'000'000;
constexpr int kMaxImagesPerRequest = 16;

struct RgbImage {
    int w = 0, h = 0;
    std::vector<std::uint8_t> rgb;   // interleaved, row by row
    bool broken_exif = false;        // the file has EXIF data that cannot be read: no rotation was applied
};

struct LoadedImage {
    std::shared_ptr<const cpu::ref::PreprocessedImage> image;
    std::uint64_t hash = 0;          // image_content_hash
    std::size_t file_bytes = 0;
    int w = 0, h = 0;                // of the file, upright
    bool broken_exif = false;
    double decode_ms = 0;            // base64, checks, decoding, orientation, transparency
    double resize_ms = 0;            // resize, normalisation, hash
};

// All of these throw std::runtime_error with a message for the client.
std::string_view data_url_payload(std::string_view url);          // the base64 text of "data:image/...;base64,..."; any other URL is refused
std::vector<std::uint8_t> decode_base64(std::string_view text);   // standard alphabet; line breaks are skipped, the padding may be missing
RgbImage decode_image(const std::uint8_t* file, std::size_t n);   // transparency on white, EXIF orientation applied (JPEG)
LoadedImage load_image(std::string_view base64);

// The constants of the preprocessing (patch 16, merge 2, mean and std 0.5: docs/spec/qwen4exp_vision.md section 2.1). The server has no vision file open. A backend that has
// one compares its own values with these before it says supports_images().
const cpu::ref::VisionConfig& image_preprocessing();

} // namespace maavo::server
