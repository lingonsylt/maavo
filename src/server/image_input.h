#pragma once
// Images of a chat request (task M11.3a): inline base64 -> PNG or JPEG file -> RGB8 -> the resized, normalised image of models/qwen4/ref/vision.h. CPU only.
// Nothing here fetches anything, and no message contains file content.
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "models/qwen4/ref/vision.h"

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

// Experiment, off unless MAAVO_IMAGE_REUSE=1: clients resend every earlier screenshot of a conversation with each turn, and load_image() would decode and resize it again.
// Keeps successful results in memory together with their base64 text and finds them only by comparing that whole text. The caller serialises all calls.
constexpr std::size_t kImageReuseBytes = std::size_t{64} << 20;   // base64 text and float pixels together. An image of 2,116 tokens has 26,001,408 bytes of pixels
constexpr std::size_t kImageReuseEntries = kMaxImagesPerRequest;

class ImageReuse {
public:
    explicit ImageReuse(std::size_t max_bytes = kImageReuseBytes, std::size_t max_entries = kImageReuseEntries) : max_bytes_(max_bytes), max_entries_(max_entries) {}
    // Begin each image request under the decode lock. Interleaved requests share the same LRU. add() never drops an image used since the last call: with more images than fit, dropping the oldest would drop each one just before its reuse.
    void next_request() { ++request_; }
    std::optional<LoadedImage> find(std::string_view base64);   // decode_ms and resize_ms are 0
    void add(std::string_view base64, const LoadedImage& im);   // after find() found nothing. Drops the longest unused images, or keeps nothing new when that is not enough
    std::size_t bytes() const { return bytes_; }
    std::size_t entries() const { return entries_.size(); }

private:
    struct Entry {
        std::string base64;
        LoadedImage image;
        std::size_t bytes = 0;
        std::uint64_t request = 0;   // of the last use
    };
    std::size_t max_bytes_, max_entries_, bytes_ = 0;
    std::uint64_t request_ = 0;
    std::vector<Entry> entries_;     // last used at the back
};

bool image_reuse_from_env();   // MAAVO_IMAGE_REUSE is "1"

// The constants of the preprocessing (patch 16, merge 2, mean and std 0.5: docs/spec/qwen4exp_vision.md section 2.1). The server has no vision file open. A backend that has
// one compares its own values with these before it says supports_images().
const cpu::ref::VisionConfig& image_preprocessing();

} // namespace maavo::server
