#include "server/image_input.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include "core/image_ids.h"
#include "platform/platform.h"
#include "server/stb_image.h"

namespace maavo::server {

namespace {

using Bytes = const std::uint8_t*;

[[noreturn]] void refuse(const std::string& why) { throw std::runtime_error(why); }

std::uint32_t be16(Bytes p) { return static_cast<std::uint32_t>(p[0]) << 8 | p[1]; }
std::uint32_t be32(Bytes p) { return be16(p) << 16 | be16(p + 2); }

bool starts(Bytes d, std::size_t n, std::string_view magic, std::size_t at = 0) { return n >= at + magic.size() && std::memcmp(d + at, magic.data(), magic.size()) == 0; }

using namespace std::string_view_literals;
constexpr std::string_view kPng = "\x89PNG\r\n\x1a\n"sv, kJpeg = "\xFF\xD8\xFF"sv;

const char* other_format(Bytes d, std::size_t n) {
    if (starts(d, n, "GIF8")) return "GIF";
    if (starts(d, n, "RIFF") && starts(d, n, "WEBP", 8)) return "WebP";
    if (starts(d, n, "ftypavi", 4)) return "AVIF";
    if (starts(d, n, "ftyphe", 4) || starts(d, n, "ftypmif1", 4)) return "HEIC";
    if (starts(d, n, "II*\0"sv) || starts(d, n, "MM\0*"sv)) return "TIFF";
    if (starts(d, n, "\0\0\1\0"sv)) return "ICO";
    if (starts(d, n, "\xFF\x0A"sv) || starts(d, n, "JXL ", 4)) return "JPEG XL";
    if (starts(d, n, "%PDF")) return "PDF";
    if (starts(d, n, "<svg") || starts(d, n, "<?xml")) return "SVG";
    if (starts(d, n, "BM")) return "BMP";
    return "unknown";
}

void check_size(std::uint64_t w, std::uint64_t h) {
    if (w * h > static_cast<std::uint64_t>(kMaxImagePixels))   // both below 2^32: no overflow
        refuse("the image has " + std::to_string(w) + " x " + std::to_string(h) + " pixels, the limit is " + std::to_string(kMaxImagePixels) + " pixels in total");
    if (w > stb::kMaxSide || h > stb::kMaxSide) refuse("the image is longer than " + std::to_string(stb::kMaxSide) + " pixels");   // only with a side of 0 or far above 200:1
    cpu::ref::check_aspect_ratio({static_cast<int>(w), static_cast<int>(h)});
}

std::uint32_t crc32(Bytes p, std::size_t n) {
    static const auto table = [] {
        std::array<std::uint32_t, 256> t{};
        for (std::uint32_t i = 0; i < 256; ++i) {
            std::uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = c & 1 ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            t[i] = c;
        }
        return t;
    }();
    std::uint32_t c = 0xFFFFFFFFu;
    for (std::size_t i = 0; i < n; ++i) c = table[(c ^ p[i]) & 0xFF] ^ (c >> 8);
    return ~c;
}

// The decoder ignores checksums, so damaged pixels would pass as an image. Checks the size limits and every chunk up to IEND.
void check_png(Bytes d, std::size_t n) {
    if (starts(d, n, "CgBI", 12)) refuse("the PNG uses Apple's private CgBI variant, which is not supported");
    if (n < 33 || !starts(d, n, "IHDR", 12)) refuse("the PNG file is damaged: no header");
    check_size(be32(d + 16), be32(d + 20));
    for (std::size_t pos = 8;;) {
        if (n - pos < 12 || be32(d + pos) > n - pos - 12) refuse("the PNG file is truncated");
        const std::size_t len = be32(d + pos);
        if (crc32(d + pos + 4, len + 4) != be32(d + pos + 8 + len)) refuse("the PNG file is damaged: wrong checksum");
        if (starts(d, n, "IEND", pos + 4)) return;
        pos += len + 12;
    }
}

// Orientation tag of an EXIF block (a TIFF structure): 1..8, 0 when it has none, -1 when the block cannot be read.
int exif_orientation(Bytes t, std::size_t n) {
    if (n < 8) return -1;
    const bool le = starts(t, n, "II*\0"sv);
    if (!le && !starts(t, n, "MM\0*"sv)) return -1;
    auto u16 = [&](std::size_t at) { return le ? static_cast<std::uint32_t>(t[at + 1]) << 8 | t[at] : be16(t + at); };
    const std::size_t ifd = le ? u16(6) << 16 | u16(4) : be32(t + 4);
    if (ifd > n - 2) return -1;
    const std::size_t entries = u16(ifd);
    for (std::size_t i = 0; i < entries; ++i) {
        const std::size_t e = ifd + 2 + 12 * i;   // tag, type, count, value
        if (e + 12 > n) return -1;
        if (u16(e) != 0x0112) continue;
        const std::uint32_t v = u16(e + 8);
        return u16(e + 2) == 3 && v >= 1 && v <= 8 ? static_cast<int>(v) : -1;
    }
    return 0;
}

// Walks the segments up to the end marker. The decoder fills missing data with grey, so a file without an end is refused here. Returns exif_orientation of the first EXIF block.
int check_jpeg(Bytes d, std::size_t n) {
    int orientation = 0, scans = 0;
    bool exif = false;
    for (std::size_t pos = 2;;) {
        // next marker: 0xFF and a byte that is not a stuffed 0, a fill byte or a restart marker. This also skips the data of a scan
        while (pos + 1 < n && (d[pos] != 0xFF || d[pos + 1] == 0 || d[pos + 1] == 0xFF || (d[pos + 1] >= 0xD0 && d[pos + 1] <= 0xD7))) ++pos;
        if (pos + 1 >= n) refuse("the JPEG file is truncated");
        const int m = d[pos + 1];
        pos += 2;
        if (m == 0xD9) {
            if (scans == 0) refuse("the JPEG file has no image data");
            return orientation;
        }
        if (n - pos < 2 || be16(d + pos) > n - pos) refuse("the JPEG file is truncated");
        const std::size_t len = be16(d + pos);
        if (len < 2) refuse("the JPEG file is damaged: wrong segment length");
        if (m == 0xE1 && !exif && len >= 8 && starts(d, n, "Exif\0\0"sv, pos + 2)) {
            exif = true;
            orientation = exif_orientation(d + pos + 8, len - 8);
        }
        // each scan can make the decoder visit every pixel, whatever its size in the file. Encoders write about 10
        if (m == 0xDA && ++scans > 100) refuse("the JPEG file has more than 100 scans");
        pos += len;
    }
}

// Decoder output with C channels -> upright RGB, transparency on white. EXIF orientations 5 to 8 swap the axes; the source runs backwards in x for 2, 3, 7, 8 and in y for 3, 4, 6, 7.
template <int C>
void to_rgb(const stb::Pixels& px, int orientation, RgbImage& out) {
    const std::ptrdiff_t w = px.w, h = px.h;
    const bool swap = orientation >= 5, back_x = orientation == 2 || orientation == 3 || orientation >= 7, back_y = orientation == 3 || orientation == 4 || orientation == 6 || orientation == 7;
    const std::ptrdiff_t dx = back_x ? -C : C, dy = back_y ? -C * w : C * w;
    const std::ptrdiff_t step = swap ? dy : dx, row = swap ? dx : dy;
    const std::ptrdiff_t first = (back_x ? (w - 1) * C : 0) + (back_y ? (h - 1) * w * C : 0);
    const std::uint8_t* src = px.data.get();
    std::uint8_t* d = out.rgb.data();
    for (int y = 0; y < out.h; ++y) {
        std::ptrdiff_t at = first + y * row;
        for (int x = 0; x < out.w; ++x, at += step, d += 3) {
            const std::uint8_t *s = src + at, *g = C >= 3 ? s + 1 : s, *b = C >= 3 ? s + 2 : s;
            if constexpr (C == 2 || C == 4) {
                const int a = s[C - 1], white = 255 * (255 - a) + 127;
                d[0] = static_cast<std::uint8_t>((*s * a + white) / 255);
                d[1] = static_cast<std::uint8_t>((*g * a + white) / 255);
                d[2] = static_cast<std::uint8_t>((*b * a + white) / 255);
            } else {
                d[0] = *s; d[1] = *g; d[2] = *b;
            }
        }
    }
}

} // namespace

std::string_view data_url_payload(std::string_view url) {
    const std::size_t comma = url.find(',');
    const std::string_view head = url.substr(0, comma == std::string_view::npos ? 0 : comma);
    if (head.substr(0, 11) != "data:image/" || head.size() < 18 || head.substr(head.size() - 7) != ";base64")
        refuse("only inline images are accepted (data:image/png;base64,... or data:image/jpeg;base64,...): this server never fetches a URL");
    return url.substr(comma + 1);
}

std::vector<std::uint8_t> decode_base64(std::string_view text) {
    static const auto table = [] {
        std::array<std::int8_t, 256> t{};
        t.fill(-1);
        const std::string_view abc = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        for (std::size_t i = 0; i < abc.size(); ++i) t[static_cast<unsigned char>(abc[i])] = static_cast<std::int8_t>(i);
        return t;
    }();
    while (!text.empty() && (text.back() == '\n' || text.back() == '\r')) text.remove_suffix(1);
    for (int i = 0; i < 2 && !text.empty() && text.back() == '='; ++i) text.remove_suffix(1);
    std::vector<std::uint8_t> out;
    out.reserve(text.size() / 4 * 3 + 3);
    std::uint32_t acc = 0;
    int digits = 0;
    for (const char c : text) {
        const int v = table[static_cast<unsigned char>(c)];
        if (v < 0) {
            if (c == '\n' || c == '\r') continue;
            refuse("the image data is not valid base64");
        }
        acc = acc << 6 | static_cast<std::uint32_t>(v);
        if (++digits == 4) {
            out.insert(out.end(), {static_cast<std::uint8_t>(acc >> 16), static_cast<std::uint8_t>(acc >> 8), static_cast<std::uint8_t>(acc)});
            digits = 0;
        }
    }
    if (digits == 1) refuse("the image data is not valid base64");
    if (digits >= 2) out.push_back(static_cast<std::uint8_t>(digits == 2 ? acc >> 4 : acc >> 10));
    if (digits == 3) out.push_back(static_cast<std::uint8_t>(acc >> 2));
    if (out.empty()) refuse("the image data is empty");
    return out;
}

RgbImage decode_image(const std::uint8_t* file, std::size_t n) {
    const bool png = starts(file, n, kPng);
    if (!png && !starts(file, n, kJpeg)) refuse(std::string("the image format is not supported (") + other_format(file, n) + "): send PNG or JPEG");
    const std::string kind = png ? "PNG" : "JPEG";
    int w = 0, h = 0, orientation = 0;
    std::string why;
    if (png) check_png(file, n);
    if (!stb::read_header(file, n, w, h, why)) refuse("the " + kind + " file is damaged or uses an unsupported feature (" + why + ")");
    check_size(static_cast<std::uint64_t>(w), static_cast<std::uint64_t>(h));
    if (!png) orientation = check_jpeg(file, n);
    // Largest legitimate block: 8 bytes per pixel (16-bit RGBA; JPEG coefficients need less) with room for padding, twice because buffers grow by doubling; or the joined file data.
    const std::size_t max_alloc = std::max((static_cast<std::size_t>(w) + 32) * (static_cast<std::size_t>(h) + 32) * 16, 2 * n) + 65536;
    stb::Pixels px;
    if (!stb::decode(file, n, max_alloc, px, why)) refuse("the " + kind + " file is damaged or uses an unsupported feature (" + why + ")");
    if (px.w != w || px.h != h) refuse("the " + kind + " file is damaged: two different sizes");
    RgbImage out;
    out.broken_exif = orientation < 0;
    out.w = orientation >= 5 ? h : w;
    out.h = orientation >= 5 ? w : h;
    out.rgb.resize(static_cast<std::size_t>(w) * static_cast<std::size_t>(h) * 3);
    switch (px.channels) {
        case 1: to_rgb<1>(px, orientation, out); break;
        case 2: to_rgb<2>(px, orientation, out); break;
        case 3: to_rgb<3>(px, orientation, out); break;
        case 4: to_rgb<4>(px, orientation, out); break;
        default: refuse("the " + kind + " file has " + std::to_string(px.channels) + " channels");
    }
    return out;
}

const cpu::ref::VisionConfig& image_preprocessing() {
    static const cpu::ref::VisionConfig cfg = [] {
        cpu::ref::VisionConfig c;
        c.patch = 16;
        c.merge = 2;
        c.mean = c.std = {0.5f, 0.5f, 0.5f};
        return c;
    }();
    return cfg;
}

LoadedImage load_image(std::string_view base64) {
    LoadedImage r;
    const std::uint64_t t0 = platform::now_ns();
    RgbImage px;
    {
        const std::vector<std::uint8_t> file = decode_base64(base64);
        r.file_bytes = file.size();
        px = decode_image(file.data(), file.size());
    }
    const std::uint64_t t1 = platform::now_ns();
    const cpu::ref::VisionConfig& cfg = image_preprocessing();
    auto img = std::make_shared<cpu::ref::PreprocessedImage>(cpu::ref::preprocess_image(cfg, px.rgb.data(), {px.w, px.h}, cpu::ref::PixelLimits::product(cfg)));
    r.hash = image_content_hash(img->size.w, img->size.h, img->pixels.data(), img->pixels.size());
    r.image = std::move(img);
    r.w = px.w;
    r.h = px.h;
    r.broken_exif = px.broken_exif;
    r.decode_ms = static_cast<double>(t1 - t0) * 1e-6;
    r.resize_ms = static_cast<double>(platform::now_ns() - t1) * 1e-6;
    return r;
}

std::optional<LoadedImage> ImageReuse::find(std::string_view base64) {
    const auto it = std::find_if(entries_.begin(), entries_.end(), [&](const Entry& e) { return e.base64 == base64; });
    if (it == entries_.end()) return std::nullopt;
    it->request = request_;
    std::rotate(it, it + 1, entries_.end());
    return entries_.back().image;
}

void ImageReuse::add(std::string_view base64, const LoadedImage& im) {
    const std::size_t size = base64.size() + im.image->pixels.capacity() * sizeof(float);
    std::size_t drop = 0, freed = 0;
    while (bytes_ - freed + size > max_bytes_ || entries_.size() - drop >= max_entries_) {
        if (drop == entries_.size() || entries_[drop].request == request_) return;
        freed += entries_[drop++].bytes;
    }
    entries_.erase(entries_.begin(), entries_.begin() + static_cast<std::ptrdiff_t>(drop));
    bytes_ -= freed;
    entries_.push_back({std::string(base64), im, size, request_});
    entries_.back().image.decode_ms = entries_.back().image.resize_ms = 0;
    bytes_ += size;
}

bool image_reuse_from_env() {
    const char* v = std::getenv("MAAVO_IMAGE_REUSE");
    return v && std::string_view(v) == "1";
}

} // namespace maavo::server
