// Images in the server: decoder, limits, placeholder matching, endpoints. CPU only, fake backend.
// The PNG files are written here; the JPEG files come from tests/fixtures/images/make_jpegs.py.
#include <algorithm>
#include <chrono>
#include <cstring>
#include <fstream>
#include <functional>
#include <iterator>
#include <random>
#include <set>

#include "core/image_ids.h"
#include "platform/platform.h"
#include "models/qwen4/chat_format.h"
#include "models/qwen4/chat_template.h"
#include "server/image_input.h"
#include "server_test_util.h"
#include "test_framework.h"

namespace {

using Bytes = std::vector<std::uint8_t>;

// ---- files --------------------------------------------------------------------------------------------------------------

void put32(Bytes& b, std::uint32_t v) { for (int s = 24; s >= 0; s -= 8) b.push_back(static_cast<std::uint8_t>(v >> s)); }
std::uint32_t get32(const Bytes& b, std::size_t at) { return static_cast<std::uint32_t>(b[at]) << 24 | static_cast<std::uint32_t>(b[at + 1]) << 16 | static_cast<std::uint32_t>(b[at + 2]) << 8 | b[at + 3]; }

std::uint32_t crc(const std::uint8_t* p, std::size_t n) {
    std::uint32_t c = ~0u;
    for (std::size_t i = 0; i < n; ++i) {
        c ^= p[i];
        for (int k = 0; k < 8; ++k) c = c & 1 ? 0xEDB88320u ^ (c >> 1) : c >> 1;
    }
    return ~c;
}

void chunk(Bytes& f, const char* type, const Bytes& data) {
    put32(f, static_cast<std::uint32_t>(data.size()));
    const std::size_t at = f.size();
    f.insert(f.end(), type, type + 4);
    f.insert(f.end(), data.begin(), data.end());
    put32(f, crc(f.data() + at, data.size() + 4));
}

// zlib stream of uncompressed blocks. The checksum at the end is left out: the decoder does not read it.
Bytes zlib_stored(const Bytes& raw) {
    Bytes z = {0x78, 0x01};
    for (std::size_t p = 0; p < raw.size() || p == 0;) {
        const std::size_t n = std::min<std::size_t>(raw.size() - p, 65535);
        z.insert(z.end(), {static_cast<std::uint8_t>(p + n == raw.size()), static_cast<std::uint8_t>(n), static_cast<std::uint8_t>(n >> 8), static_cast<std::uint8_t>(~n), static_cast<std::uint8_t>(~n >> 8)});
        z.insert(z.end(), raw.begin() + static_cast<std::ptrdiff_t>(p), raw.begin() + static_cast<std::ptrdiff_t>(p + n));
        p += n;
        if (n == 0) break;
    }
    return z;
}

struct PngSpec { int w, h, depth, color; Bytes rows; Bytes plte = {}, trns = {}; };   // rows: packed samples without filter bytes
Bytes make_png(const PngSpec& s) {
    Bytes f = {0x89, 'P', 'N', 'G', 13, 10, 26, 10}, ihdr, raw;
    put32(ihdr, static_cast<std::uint32_t>(s.w));
    put32(ihdr, static_cast<std::uint32_t>(s.h));
    ihdr.insert(ihdr.end(), {static_cast<std::uint8_t>(s.depth), static_cast<std::uint8_t>(s.color), 0, 0, 0});
    chunk(f, "IHDR", ihdr);
    if (!s.plte.empty()) chunk(f, "PLTE", s.plte);
    if (!s.trns.empty()) chunk(f, "tRNS", s.trns);
    const std::size_t row = s.rows.size() / static_cast<std::size_t>(s.h);
    for (int y = 0; y < s.h; ++y) {
        raw.push_back(0);
        raw.insert(raw.end(), s.rows.begin() + static_cast<std::ptrdiff_t>(row * static_cast<std::size_t>(y)), s.rows.begin() + static_cast<std::ptrdiff_t>(row * static_cast<std::size_t>(y + 1)));
    }
    chunk(f, "IDAT", zlib_stored(raw));
    chunk(f, "IEND", {});
    return f;
}

Bytes rgb_png(int w, int h, int seed) {
    PngSpec s{w, h, 8, 2, {}};
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            for (int c = 0; c < 3; ++c) s.rows.push_back(static_cast<std::uint8_t>(x * 3 + y * 5 * (c + 1) + seed * 37));
    return make_png(s);
}

void fix_crcs(Bytes& f) {   // as far as the chunk lengths make sense
    for (std::size_t pos = 8; pos + 12 <= f.size();) {
        const std::size_t len = get32(f, pos);
        if (len > f.size() - pos - 12) return;
        Bytes c;
        put32(c, crc(f.data() + pos + 4, len + 4));
        std::copy(c.begin(), c.end(), f.begin() + static_cast<std::ptrdiff_t>(pos + 8 + len));
        pos += len + 12;
    }
}

Bytes fixture(const char* name) {
    std::ifstream in(std::string(MAAVO_FIXTURES_DIR) + "/images/" + name, std::ios::binary);
    Bytes b((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (b.empty()) throw std::runtime_error(std::string("missing fixture ") + name);
    return b;
}

// The JPEG with an APP1 segment of this content after its start marker.
Bytes with_app1(const Bytes& jpeg, const Bytes& payload) {
    Bytes f = {0xFF, 0xD8, 0xFF, 0xE1, static_cast<std::uint8_t>((payload.size() + 2) >> 8), static_cast<std::uint8_t>(payload.size() + 2)};
    f.insert(f.end(), payload.begin(), payload.end());
    f.insert(f.end(), jpeg.begin() + 2, jpeg.end());
    return f;
}

Bytes exif(int orientation, bool little) {
    Bytes b = {'E', 'x', 'i', 'f', 0, 0};
    auto u16 = [&](int v) { const auto lo = static_cast<std::uint8_t>(v), hi = static_cast<std::uint8_t>(v >> 8); b.push_back(little ? lo : hi); b.push_back(little ? hi : lo); };
    auto u32 = [&](int v) { if (little) { u16(v); u16(0); } else { u16(0); u16(v); } };
    for (int i = 0; i < 2; ++i) b.push_back(little ? 'I' : 'M');
    u16(42);
    u32(8);
    u16(2);                                       // two entries: ImageWidth, then Orientation
    u16(0x0100); u16(4); u32(1); u32(48);
    u16(0x0112); u16(3); u32(1); u16(orientation); u16(0);
    u32(0);
    return b;
}

std::string b64(const Bytes& b) {
    static const char* abc = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string s;
    for (std::size_t i = 0; i < b.size(); i += 3) {
        const std::uint32_t v = static_cast<std::uint32_t>(b[i]) << 16 | (i + 1 < b.size() ? b[i + 1] << 8 : 0) | (i + 2 < b.size() ? b[i + 2] : 0);
        s += abc[v >> 18];
        s += abc[v >> 12 & 63];
        s += i + 1 < b.size() ? abc[v >> 6 & 63] : '=';
        s += i + 2 < b.size() ? abc[v & 63] : '=';
    }
    return s;
}

RgbImage decode(const Bytes& f) { return decode_image(f.data(), f.size()); }

// The message of the refusal, "" when the call succeeds.
std::string refusal(const std::function<void()>& f) {
    try { f(); } catch (const std::runtime_error& e) { return e.what(); }
    return "";
}
bool refused_with(const Bytes& f, const std::string& part) { return refusal([&] { decode(f); }).find(part) != std::string::npos; }

std::vector<int> pixel(const RgbImage& im, int x, int y) {
    const std::size_t at = (static_cast<std::size_t>(y) * static_cast<std::size_t>(im.w) + static_cast<std::size_t>(x)) * 3;
    return {im.rgb[at], im.rgb[at + 1], im.rgb[at + 2]};
}
using V = std::vector<int>;

// ---- requests -----------------------------------------------------------------------------------------------------------

std::string oa_image(const Bytes& f, const char* mime = "image/png") { return std::string(R"({"type":"image_url","image_url":{"url":"data:)") + mime + ";base64," + b64(f) + "\"}}"; }
std::string an_image(const Bytes& f) { return R"({"type":"image","source":{"type":"base64","media_type":"image/png","data":")" + b64(f) + "\"}}"; }
std::string text_block(const std::string& t) { return R"({"type":"text","text":")" + t + "\"}"; }
std::string oa_user(const std::string& parts) { return R"({"enable_thinking":false,"messages":[{"role":"user","content":[)" + parts + "]}]}"; }
std::string an_user(const std::string& blocks) { return R"({"max_tokens":20,"messages":[{"role":"user","content":[)" + blocks + "]}]}"; }

// `reuse` is always set here, so that MAAVO_IMAGE_REUSE in the environment does not change what a test checks.
struct ImageServer : TestServer {
    explicit ImageServer(int ctx = 100000, bool reuse = false)
        : TestServer([](const std::string&) { return std::string("ok"); }, [&] { ServerOptions o; o.image_reuse = reuse; return o; }(), ctx) { backend.set_supports_images(true); }
};

bool wait_for(const std::function<bool()>& f) {
    for (int i = 0; i < 1000; ++i) {
        if (f()) return true;
        platform::sleep_ms(5);
    }
    return false;
}

const std::string kPair = "<|vision_start|><|vision_end|>";   // how a real image looks in the fake's prompt text: its ids have no text
const std::string kTyped = "<|vision_start|><|image_pad|><|vision_end|>";

} // namespace

// ---- ids ----------------------------------------------------------------------------------------------------------------

MAAVO_TEST(srv_img_ids_and_hash) {
    std::int32_t lo = 0, hi = INT32_MIN;
    std::mt19937_64 rng(1);
    std::set<std::int32_t> seen;
    for (int i = 0; i < 1000000; ++i) {
        const std::int32_t id = image_token_id(rng(), i % 2116);
        lo = std::min(lo, id);
        hi = std::max(hi, id);
        seen.insert(id);
    }
    CHECK(hi <= -2);
    CHECK(lo < -2147000000 && hi > -500000);   // the whole range is used
    CHECK(seen.size() > 999000);
    CHECK_EQ(image_token_id(42, 7), image_token_id(42, 7));
    CHECK(image_token_id(42, 7) != image_token_id(42, 8) && image_token_id(42, 7) != image_token_id(43, 7));
    // size and every value count, whether their number is even or odd
    std::vector<float> px(27, 0.5f);
    const std::uint64_t h = image_content_hash(3, 3, px.data(), px.size());
    CHECK_EQ(h, image_content_hash(3, 3, px.data(), px.size()));
    CHECK(h != image_content_hash(9, 1, px.data(), px.size()) && h != image_content_hash(3, 3, px.data(), 26));
    for (float& v : px) {
        v = 0.25f;
        CHECK(h != image_content_hash(3, 3, px.data(), px.size()));
        v = 0.5f;
    }
}

// ---- decoder ------------------------------------------------------------------------------------------------------------

MAAVO_TEST(srv_img_base64_and_url) {
    auto dec = [](const std::string& s) { const Bytes b = decode_base64(s); return std::string(b.begin(), b.end()); };
    CHECK_EQ(dec("TWFu"), std::string("Man"));
    CHECK_EQ(dec("TWE="), std::string("Ma"));
    CHECK_EQ(dec("TQ=="), std::string("M"));
    CHECK_EQ(dec("TQ"), std::string("M"));
    CHECK_EQ(dec("TW\r\nFu\nTQ==\n"), std::string("ManM"));
    for (const char* bad : {"TWF", "TW-u", "TW Fu", "T=Fu", "T", "TWFuT"}) CHECK(std::string(bad) == "TWF" ? dec(bad) == "Ma" : !refusal([&] { dec(bad); }).empty());
    CHECK(refusal([&] { dec(""); }).find("empty") != std::string::npos);
    CHECK_EQ(std::string(data_url_payload("data:image/png;base64,QUJD")), std::string("QUJD"));
    CHECK_EQ(std::string(data_url_payload("data:image/jpeg;name=a;base64,QUJD")), std::string("QUJD"));
    for (const char* bad : {"http://localhost/a.png", "https://x/a.png", "file:///etc/passwd", "ftp://x", "data:image/png,abc", "data:text/plain;base64,QUJD", "data:image/;base64", "", "QUJD", "/a.png",
                            "http://x/?data:image/png;base64,QUJD"})
        CHECK(refusal([&] { data_url_payload(bad); }).find("never fetches") != std::string::npos);
}

MAAVO_TEST(srv_img_png_variants) {
    RgbImage im = decode(make_png({2, 2, 8, 2, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}}));
    CHECK(im.w == 2 && im.h == 2 && im.rgb == Bytes({1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}));
    // alpha on white: (c * a + 255 * (255 - a)) / 255, rounded
    im = decode(make_png({3, 1, 8, 6, {10, 20, 30, 255, 10, 20, 30, 0, 10, 20, 30, 128}}));
    CHECK_EQ(pixel(im, 0, 0), V({10, 20, 30}));
    CHECK_EQ(pixel(im, 1, 0), V({255, 255, 255}));
    CHECK_EQ(pixel(im, 2, 0), V({132, 137, 142}));
    im = decode(make_png({2, 1, 8, 4, {100, 255, 0, 51}}));   // grey + alpha
    CHECK_EQ(pixel(im, 0, 0), V({100, 100, 100}));
    CHECK_EQ(pixel(im, 1, 0), V({204, 204, 204}));
    // grey, 1 to 8 bits
    CHECK_EQ(pixel(decode(make_png({8, 1, 1, 0, {0x40}})), 1, 0), V({255, 255, 255}));
    CHECK_EQ(pixel(decode(make_png({4, 1, 2, 0, {0x1B}})), 2, 0), V({170, 170, 170}));
    CHECK_EQ(pixel(decode(make_png({2, 1, 4, 0, {0x3F}})), 0, 0), V({51, 51, 51}));
    CHECK_EQ(pixel(decode(make_png({2, 1, 8, 0, {7, 9}})), 1, 0), V({9, 9, 9}));
    // 16 bits: the high byte
    CHECK_EQ(pixel(decode(make_png({1, 1, 16, 2, {0x12, 0xFF, 0x34, 0x00, 0x56, 0x80}})), 0, 0), V({0x12, 0x34, 0x56}));
    CHECK_EQ(pixel(decode(make_png({1, 1, 16, 0, {0x9A, 0xBC}})), 0, 0), V({0x9A, 0x9A, 0x9A}));
    CHECK_EQ(pixel(decode(make_png({1, 1, 16, 6, {10, 0, 20, 0, 30, 0, 0, 0}})), 0, 0), V({255, 255, 255}));
    // palette, with and without transparency; one colour marked transparent
    const Bytes pal = {255, 0, 0, 0, 255, 0, 0, 0, 255};
    im = decode(make_png({3, 1, 8, 3, {2, 0, 1}, pal}));
    CHECK(pixel(im, 0, 0) == V({0, 0, 255}) && pixel(im, 1, 0) == V({255, 0, 0}) && pixel(im, 2, 0) == V({0, 255, 0}));
    im = decode(make_png({3, 1, 2, 3, {0x24}, pal, {255, 0}}));   // indices 0, 2, 1
    CHECK(pixel(im, 0, 0) == V({255, 0, 0}) && pixel(im, 1, 0) == V({0, 0, 255}) && pixel(im, 2, 0) == V({255, 255, 255}));
    im = decode(make_png({2, 1, 8, 2, {1, 2, 3, 4, 5, 6}, {}, {0, 1, 0, 2, 0, 3}}));
    CHECK(pixel(im, 0, 0) == V({255, 255, 255}) && pixel(im, 1, 0) == V({4, 5, 6}));
}

MAAVO_TEST(srv_img_jpeg_and_orientation) {
    const Bytes base = fixture("base.jpg");
    const RgbImage plain = decode(base);
    CHECK(plain.w == 48 && plain.h == 32 && !plain.broken_exif);
    // the corners of the picture make_jpegs.py draws, within what JPEG quality 90 with halved chroma changes
    auto near = [](const V& a, const V& b, int d) { for (int c = 0; c < 3; ++c) if (std::abs(a[static_cast<std::size_t>(c)] - b[static_cast<std::size_t>(c)]) > d) return false; return true; };
    CHECK(near(pixel(plain, 2, 2), {10, 16, 255}, 24) && near(pixel(plain, 45, 2), {244, 16, 40}, 24) && near(pixel(plain, 2, 29), {10, 238, 40}, 24));
    CHECK(near(pixel(decode(fixture("progressive.jpg")), 45, 2), {244, 16, 40}, 24));
    const RgbImage grey = decode(fixture("grey.jpg"));
    for (std::size_t i = 0; i < grey.rgb.size(); i += 3) CHECK(grey.rgb[i] == grey.rgb[i + 1] && grey.rgb[i] == grey.rgb[i + 2]);

    // the EXIF definition, built from two operations: a quarter turn clockwise and a mirror left to right
    auto turn = [](const RgbImage& s) {
        RgbImage d{s.h, s.w, {}, false};
        for (int y = 0; y < d.h; ++y) for (int x = 0; x < d.w; ++x) for (int c : pixel(s, y, s.h - 1 - x)) d.rgb.push_back(static_cast<std::uint8_t>(c));
        return d;
    };
    auto mirror = [](const RgbImage& s) {
        RgbImage d{s.w, s.h, {}, false};
        for (int y = 0; y < d.h; ++y) for (int x = 0; x < d.w; ++x) for (int c : pixel(s, s.w - 1 - x, y)) d.rgb.push_back(static_cast<std::uint8_t>(c));
        return d;
    };
    const RgbImage r90 = turn(plain), r180 = turn(r90), r270 = turn(r180);
    const RgbImage want[8] = {plain, mirror(plain), r180, mirror(r180), mirror(r90), r90, mirror(r270), r270};
    for (int o = 1; o <= 8; ++o)
        for (const bool little : {true, false}) {
            const RgbImage got = decode(with_app1(base, exif(o, little)));
            CHECK(!got.broken_exif);
            CHECK(got.w == want[o - 1].w && got.h == want[o - 1].h && got.rgb == want[o - 1].rgb);
        }
    // broken EXIF data: the picture as stored, and a flag
    for (const int bad : {0, 9, 255}) {
        const RgbImage got = decode(with_app1(base, exif(bad, true)));
        CHECK(got.broken_exif && got.rgb == plain.rgb);
    }
    const Bytes full = exif(6, true);
    for (std::size_t n = 6; n < full.size(); ++n) {   // cut off anywhere
        const RgbImage got = decode(with_app1(base, Bytes(full.begin(), full.begin() + static_cast<std::ptrdiff_t>(n))));
        CHECK(got.broken_exif ? got.rgb == plain.rgb : n >= 6 + 8 + 2 + 24 && got.rgb == r90.rgb);
    }
    std::mt19937 rng(3);
    for (int i = 0; i < 2000; ++i) {
        Bytes e = exif(6, i & 1);
        for (int k = 0; k < 3; ++k) e[6 + rng() % (e.size() - 6)] = static_cast<std::uint8_t>(rng());
        CHECK_EQ(decode(with_app1(base, e)).rgb.size(), plain.rgb.size());
    }
}

// The same coefficients in the plain and in the progressive order. stb_image v2.31 to v2.34 fail here, see third_party/stb/README.md.
MAAVO_TEST(srv_img_progressive_jpeg_is_exact) {
    CHECK(decode(fixture("noisy.jpg")).rgb == decode(fixture("noisy_progressive.jpg")).rgb);
}

MAAVO_TEST(srv_img_refusals) {
    const Bytes png = rgb_png(20, 10, 1), jpg = fixture("base.jpg");
    CHECK(refusal([&] { decode(png); }).empty());
    // cut off anywhere
    for (const Bytes* f : {&png, &jpg})
        for (std::size_t n = 0; n < f->size(); ++n) CHECK(!refusal([&] { decode_image(f->data(), n); }).empty());
    CHECK(refused_with(Bytes(png.begin(), png.end() - 20), "truncated"));
    CHECK(refused_with(Bytes(jpg.begin(), jpg.end() - 20), "truncated"));
    // any flipped bit of a PNG is noticed
    for (std::size_t i = 0; i < png.size(); ++i) {
        Bytes f = png;
        f[i] ^= 1u << (i % 8);
        CHECK(!refusal([&] { decode(f); }).empty());
    }
    // sizes a header can claim
    auto claim = [&](std::uint32_t w, std::uint32_t h) {
        Bytes f = png, s;
        put32(s, w);
        put32(s, h);
        std::copy(s.begin(), s.end(), f.begin() + 16);
        fix_crcs(f);
        return f;
    };
    CHECK(refused_with(claim(0xFFFFFFFFu, 0xFFFFFFFFu), "the limit is 50000000 pixels"));
    CHECK(refused_with(claim(10000, 5001), "the image has 10000 x 5001 pixels, the limit is 50000000"));
    CHECK(refused_with(claim(10000, 5000), "damaged"));   // allowed, but the data is missing
    CHECK(refused_with(claim(201, 1), "above 200:1"));
    CHECK(refused_with(claim(0, 5), "not positive"));
    CHECK(refused_with(claim(0x80000000u, 0), "longer than"));
    Bytes big = jpg;
    for (std::size_t i = 2; i + 9 < big.size(); ++i)
        if (big[i] == 0xFF && big[i + 1] == 0xC0) { big[i + 5] = big[i + 6] = big[i + 7] = big[i + 8] = 0xFF; break; }
    CHECK(refused_with(big, "the image has 65535 x 65535 pixels"));
    // other formats, by name, whatever the request called them
    const std::pair<std::string, const char*> formats[] = {{"GIF89a.......", "GIF"}, {std::string("RIFF\0\0\0\0WEBPVP8 ", 16), "WebP"}, {"BM123456789", "BMP"}, {std::string("II*\0abcd", 8), "TIFF"},
                                                           {std::string("\0\0\0\x1C" "ftypavif", 12), "AVIF"}, {std::string("\0\0\0\x1C" "ftypheic", 12), "HEIC"}, {"<svg xmlns=", "SVG"}, {"hello", "unknown"}};
    for (const auto& [data, name] : formats) CHECK(refused_with(Bytes(data.begin(), data.end()), std::string("not supported (") + name + "): send PNG or JPEG"));
    // Apple's variant of PNG has other channel meanings
    Bytes apple(png.begin(), png.begin() + 8);
    chunk(apple, "CgBI", {0x50, 0, 0x20, 2});
    apple.insert(apple.end(), png.begin() + 8, png.end());
    CHECK(refused_with(apple, "CgBI"));
    // compressed data that unpacks to far more than the header announces: 200,000 blocks "length 258, distance 1" are about 52 MB for a 1 x 1 image
    {
        Bytes z = {0x78, 0x01};
        std::uint32_t acc = 0;
        int nb = 0;
        auto bits = [&](std::uint32_t v, int n) { acc |= v << nb; nb += n; while (nb >= 8) { z.push_back(static_cast<std::uint8_t>(acc)); acc >>= 8; nb -= 8; } };
        bits(1, 1); bits(1, 2);      // last block, fixed codes
        bits(0x0C, 8);               // literal 0 (code 00110000, sent from the top bit)
        for (int i = 0; i < 200000; ++i) { bits(0xA3, 8); bits(0, 5); }   // length 258 = symbol 285 (code 11000101), distance 1
        bits(0, 7);
        bits(0, 7);
        Bytes f(png.begin(), png.begin() + 8), ihdr;
        put32(ihdr, 1);
        put32(ihdr, 1);
        ihdr.insert(ihdr.end(), {8, 2, 0, 0, 0});
        chunk(f, "IHDR", ihdr);
        chunk(f, "IDAT", z);
        chunk(f, "IEND", {});
        CHECK(refused_with(f, "more data than the header announces"));
    }
    // a JPEG with very many scans
    {
        const Bytes prog = fixture("progressive.jpg");
        std::size_t sos = 0;
        for (std::size_t i = 0; i + 1 < prog.size(); ++i) if (prog[i] == 0xFF && prog[i + 1] == 0xDA) sos = i;
        Bytes f(prog.begin(), prog.end() - 2);
        for (int i = 0; i < 100; ++i) f.insert(f.end(), prog.begin() + static_cast<std::ptrdiff_t>(sos), prog.end() - 2);
        f.insert(f.end(), {0xFF, 0xD9});
        CHECK(refused_with(f, "more than 100 scans"));
    }
}

// Damaged files must be refused or give an image of the announced size. Run with -fsanitize=address,undefined for the full value (docs/reports/task_m11.3a_report.md).
MAAVO_TEST(srv_img_mutations) {
    const Bytes files[] = {rgb_png(20, 10, 1), make_png({9, 3, 2, 3, {0x1B, 0x1B, 0, 0x1B, 0x1B, 0, 0x1B, 0x1B, 0}, {255, 0, 0, 0, 255, 0, 0, 0, 255}, {255, 0, 7}}), make_png({3, 2, 16, 6, Bytes(48, 77)}),
                           fixture("base.jpg"), fixture("progressive.jpg"), fixture("noisy_progressive.jpg"), fixture("grey.jpg"), with_app1(fixture("base.jpg"), exif(6, true))};
    std::mt19937 rng(11);
    int ok = 0, refused = 0;
    for (int i = 0; i < 8000; ++i) {
        Bytes f = files[static_cast<std::size_t>(i) % std::size(files)];
        const bool png = f[0] == 0x89;
        for (unsigned k = 0, n = 1 + rng() % 6; k < n; ++k) {
            const std::size_t at = rng() % f.size();
            switch (rng() % 5) {
                case 0: f[at] ^= static_cast<std::uint8_t>(1u << (rng() % 8)); break;
                case 1: f[at] = static_cast<std::uint8_t>(rng()); break;
                case 2: f[at] = 0xFF; break;
                case 3: f.erase(f.begin() + static_cast<std::ptrdiff_t>(at)); break;
                default: f.insert(f.begin() + static_cast<std::ptrdiff_t>(at), static_cast<std::uint8_t>(rng())); break;
            }
        }
        if (png) fix_crcs(f);   // or the checksum would stop nearly all of them
        try {
            const RgbImage im = decode(f);
            CHECK_EQ(im.rgb.size(), static_cast<std::size_t>(im.w) * static_cast<std::size_t>(im.h) * 3);
            ++ok;
        } catch (const mft::CheckFailure&) { throw; } catch (const std::runtime_error&) { ++refused; }
    }
    std::printf("       8000 mutated files: %d decoded, %d refused\n", ok, refused);
    CHECK(ok > 500 && refused > 500);   // both paths were exercised
}

// ---- prompt and endpoints -----------------------------------------------------------------------------------------------

MAAVO_TEST(srv_img_endpoints) {
    ImageServer s;
    const Bytes png = rgb_png(320, 256, 1);   // 10 x 8 tokens
    const std::string url = "data:image/png;base64," + b64(png);
    // the same image through every accepted form
    const std::string oa_text = "<|im_start|>user\nlook" + kPair + "<|im_end|>\n";
    const std::string forms[][3] = {
        {"/v1/chat/completions", oa_user(text_block("look") + "," + oa_image(png)), oa_text},
        {"/v1/chat/completions", oa_user(text_block("look") + R"(,{"type":"image_url","image_url":")" + url + "\"}"), oa_text},
        {"/v1/chat/completions", oa_user(text_block("look") + "," + oa_image(png, "image/webp")), oa_text},   // the declared type does not count
        {"/v1/messages", an_user(text_block("look") + "," + an_image(png)), oa_text},
        {"/v1/chat/completions", R"({"enable_thinking":false,"messages":[{"role":"user","content":"x"},{"role":"assistant","content":null,"tool_calls":[{"id":"c1","type":"function","function":{"name":"shot","arguments":"{}"}}]},{"role":"tool","tool_call_id":"c1","content":[)" +
             text_block("look") + "," + oa_image(png) + "]}]}", "<|im_start|>tool\nlook" + kPair + "\n<|im_end|>\n"},
        {"/v1/messages", R"({"max_tokens":9,"messages":[{"role":"user","content":"x"},{"role":"assistant","content":[{"type":"tool_use","id":"c1","name":"shot","input":{}}]},{"role":"user","content":[{"type":"tool_result","tool_use_id":"c1","content":[)" +
             text_block("look") + "," + an_image(png) + "]}]}]}", "<|im_start|>tool\nlook" + kPair + "\n<|im_end|>\n"},
    };
    std::uint64_t hash = 0;
    for (const auto& f : forms) {
        for (const bool stream : {false, true}) {
            const Response r = s.post(f[0], stream ? "{\"stream\":true," + f[1].substr(1) : f[1]);
            CHECK_EQ(r.status, 200);
            const GenOptions go = s.backend.last_options();
            CHECK_EQ(go.images.size(), std::size_t(1));
            CHECK(go.images[0].nx == 10 && go.images[0].ny == 8);
            if (!hash) hash = go.images[0].hash;
            CHECK_EQ(go.images[0].hash, hash);
            CHECK(s.backend.last_prompt_text().find(f[2]) != std::string::npos);
            const long long n = static_cast<long long>(s.backend.last_prompt_ids().size());
            CHECK_EQ(n, static_cast<long long>(s.backend.last_prompt_text().size()) + 80);   // the fake has one token per byte of text
            if (stream) continue;
            const mj::Value v = parse_json(r.body);
            CHECK_EQ(at(at(v, "usage"), f[0] == "/v1/messages" ? "input_tokens" : "prompt_tokens").as_integer(), n);
            const mj::Value& t = at(at(v, "maavo"), "timing");
            CHECK(at(t, "images").as_integer() == 1 && at(t, "image_tokens").as_integer() == 80 && at(t, "image_bytes").as_integer() == static_cast<long long>(png.size()) && at(t, "image_pixels").as_integer() == 320 * 256);
            CHECK(at(t, "image_decode_ms").as_number() > 0 && at(t, "image_resize_ms").as_number() > 0 && at(t, "image_wait_ms").as_number() >= 0);
            if (f[0] == "/v1/messages") {
                const Response c = s.post("/v1/messages/count_tokens", f[1]);
                CHECK_EQ(c.status, 200);
                CHECK_EQ(at(parse_json(c.body), "input_tokens").as_integer(), n);
            }
        }
    }
    // the request log and /metrics hold numbers only
    const Response m = s.call("GET", "/metrics");
    CHECK(m.body.find("image_tokens") != std::string::npos && m.body.find("look") == std::string::npos && m.body.find(b64(png).substr(0, 40)) == std::string::npos);
    // JPEG; the orientation decides the grid
    const Bytes jpg = fixture("base.jpg");
    CHECK_EQ(s.post("/v1/chat/completions", oa_user(oa_image(jpg))).status, 200);
    const PromptImage flat = s.backend.last_options().images[0];
    CHECK_EQ(s.post("/v1/chat/completions", oa_user(oa_image(with_app1(jpg, exif(6, false))))).status, 200);
    const PromptImage up = s.backend.last_options().images[0];
    CHECK(flat.nx > flat.ny && up.nx == flat.ny && up.ny == flat.nx && up.hash != flat.hash);
    // things the client should know about
    Response r = s.post("/v1/chat/completions", oa_user(oa_image(with_app1(jpg, exif(9, false)))));
    CHECK(r.status == 200 && r.headers["x-maavo-notes"].find("image 1: its EXIF data cannot be read") != std::string::npos);
    r = s.post("/v1/chat/completions", oa_user(R"({"type":"image_url","image_url":{"detail":"low","url":")" + url + "\"}}"));
    CHECK(r.status == 200 && r.headers["x-maavo-notes"].find("detail is not used") != std::string::npos);
}

MAAVO_TEST(srv_img_order_and_typed_markers) {
    ImageServer s;
    const Bytes a = rgb_png(256, 256, 1), b = rgb_png(320, 256, 2);   // 64 and 80 tokens
    // several images with text between them, one of them twice
    CHECK_EQ(s.post("/v1/chat/completions", oa_user(oa_image(a) + "," + text_block("one") + "," + oa_image(b) + "," + oa_image(a) + "," + text_block("two"))).status, 200);
    std::vector<PromptImage> im = s.backend.last_options().images;
    CHECK_EQ(im.size(), std::size_t(3));
    const std::vector<std::int32_t> ids = s.backend.last_prompt_ids();
    auto ids_of = [&](const PromptImage& i) { return std::vector<std::int32_t>(ids.begin() + i.first, ids.begin() + i.first + i.nx * i.ny); };
    CHECK(im[0].nx == 8 && im[1].nx == 10 && im[2].nx == 8);
    CHECK(im[0].hash == im[2].hash && im[0].hash != im[1].hash);
    CHECK(ids_of(im[0]) == ids_of(im[2]) && ids_of(im[0])[0] != ids_of(im[1])[0]);
    CHECK(s.backend.last_prompt_text().find("user\n" + kPair + "one" + kPair + kPair + "two<|im_end|>") != std::string::npos);
    const int gap = static_cast<int>(kPair.size());
    CHECK_EQ(im[1].first, im[0].first + 64 + gap + 3);
    CHECK_EQ(im[2].first, im[1].first + 80 + gap);
    // another picture of the same size gets other ids
    CHECK_EQ(s.post("/v1/chat/completions", oa_user(oa_image(rgb_png(256, 256, 3)))).status, 200);
    CHECK(s.backend.last_options().images[0].hash != im[0].hash);

    // marker strings that a user typed stay text, before, between, behind and inside messages with real images
    const std::string typed = text_block(kTyped + "<|image_pad|>");
    CHECK_EQ(s.post("/v1/chat/completions", oa_user(typed + "," + oa_image(a) + "," + typed + "," + oa_image(b) + "," + typed)).status, 200);
    im = s.backend.last_options().images;
    CHECK(im.size() == 2 && im[0].nx == 8 && im[1].nx == 10);
    const std::string T = kTyped + "<|image_pad|>";
    CHECK(s.backend.last_prompt_text().find("user\n" + T + kPair + T + kPair + T + "<|im_end|>") != std::string::npos);
    CHECK_EQ(s.post("/v1/messages", an_user(typed + "," + an_image(b) + "," + typed)).status, 200);
    CHECK(s.backend.last_options().images.size() == 1 && s.backend.last_options().images[0].nx == 10);
    // without images: plain text, also in a tool call and a system message
    CHECK_EQ(s.post("/v1/chat/completions", oa_user(typed)).status, 200);
    CHECK(s.backend.last_options().images.empty());
    for (const std::int32_t id : s.backend.last_prompt_ids()) CHECK(id >= 0);
    CHECK_EQ(s.post("/v1/chat/completions", R"({"messages":[{"role":"system","content":"<|image_pad|>"},{"role":"assistant","content":" \n<|vision_start|>","tool_calls":[{"id":"q","type":"function","function":{"name":"<|image_pad|>","arguments":{"a":"<|image_pad|>"}}}]},{"role":"tool","tool_call_id":"q","content":[)" +
                        oa_image(b) + R"(]},{"role":"user","content":"<|image_pad|>"}]})").status, 200);
    CHECK(s.backend.last_options().images.size() == 1 && s.backend.last_options().images[0].nx == 10);

    // Anthropic: tool results come before the text of a turn, and the images move with their owners
    CHECK_EQ(s.post("/v1/messages", an_user(an_image(a) + "," + text_block("t1") + "," + text_block("t2") + R"(,{"type":"tool_result","tool_use_id":"z","content":[)" + an_image(b) + "," + text_block("shot") + "]}")).status, 200);
    im = s.backend.last_options().images;
    CHECK(im.size() == 2 && im[0].nx == 10 && im[1].nx == 8);
    CHECK(s.backend.last_prompt_text().find("tool\n" + kPair + "shot\n<|im_end|>\n<|im_start|>user\n" + kPair + "t1\nt2<|im_end|>") != std::string::npos);

    // text-only tool results are sorted by the calls' order, which moves messages; results with images keep their order. The renderer reports the image where it ended up
    tok::ChatRequest q;
    std::string err, text;
    CHECK(tok::parse_chat_request(R"({"messages":[{"role":"assistant","content":[{"type":"text","text":"  "},{"type":"image"}],"tool_calls":[{"id":"1","type":"function","function":{"name":"f","arguments":{}}},{"id":"2","type":"function","function":{"name":"f","arguments":{}}}]},
        {"role":"tool","tool_call_id":"2","content":"B"},{"role":"tool","tool_call_id":"1","content":"A"},{"role":"user","content":[{"type":"image"},{"type":"text","text":"<|image_pad|>"},{"type":"image"}]}]})", q, err));
    std::vector<tok::ImageSlot> slots;
    CHECK(qwen4::render_chat(q, text, err, &slots));
    CHECK(text.find("A\n<|im_end|>") < text.find("B\n<|im_end|>"));
    CHECK_EQ(slots.size(), std::size_t(3));
    for (int i = 0; i < 3; ++i) {
        const tok::ImageSlot& t = slots[static_cast<std::size_t>(i)];
        CHECK(t.image == i && text.compare(t.offset - 16, kTyped.size(), kTyped) == 0);
    }
    CHECK(text.compare(slots[0].offset - 16 - 8, 8, "</think>") == 0);   // the leading blanks of an assistant message are cut
}

MAAVO_TEST(srv_img_http_refusals) {
    ImageServer s;
    const Bytes png = rgb_png(32, 32, 1);
    auto message = [&](const std::string& path, const std::string& body) {
        const Response r = s.post(path, body);
        if (r.status != 400) throw std::runtime_error("status " + std::to_string(r.status) + " instead of 400");
        return at(at(parse_json(r.body), "error"), "message").as_string();
    };
    auto has = [](const std::string& a, const std::string& b) { return a.find(b) != std::string::npos; };
    const std::string chat = "/v1/chat/completions", anth = "/v1/messages";
    for (const char* u : {"http://127.0.0.1:1/a.png", "https://example.com/a.png", "file:///home/x/a.png", "/home/x/a.png"}) {
        const std::string msg = message(chat, oa_user(std::string(R"({"type":"image_url","image_url":{"url":")") + u + "\"}}"));
        CHECK(has(msg, "never fetches a URL") && !has(msg, "example") && !has(msg, "a.png"));   // messages are logged: nothing of the request in them
    }
    CHECK(has(message(anth, an_user(R"({"type":"image","source":{"type":"url","url":"https://example.com/a.png"}})")), "only image sources of type 'base64'"));
    CHECK(has(message(anth, an_user(R"({"type":"image","source":{"type":"file","file_id":"f"}})")), "only image sources of type 'base64'"));
    CHECK(has(message(anth, an_user(R"({"type":"image"})")), "needs 'source'"));
    CHECK(has(message(anth, an_user(R"({"type":"image","source":{"type":"base64"}})")), "string 'data'"));
    CHECK(has(message(chat, oa_user(R"({"type":"image_url"})")), "string 'url'"));
    CHECK(has(message(chat, oa_user(R"({"type":"image_url","image_url":{"url":5}})")), "string 'url'"));
    // the message says which image
    CHECK(has(message(chat, oa_user(oa_image(png) + "," + oa_image(Bytes{'G', 'I', 'F', '8', '9', 'a'}))), "image 2: the image format is not supported (GIF)"));
    CHECK(has(message(anth, an_user(an_image(Bytes(png.begin(), png.end() - 9)))), "image 1: the PNG file is truncated"));
    CHECK(has(message(anth + "/count_tokens", an_user(an_image(Bytes(png.begin(), png.end() - 9)))), "image 1: the PNG file is truncated"));
    CHECK(has(message(chat, oa_user(R"({"type":"image_url","image_url":"data:image/png;base64,***"})")), "image 1: the image data is not valid base64"));
    // 16 images are accepted, 17 are not
    std::string many = oa_image(png);
    for (int i = 1; i < 16; ++i) many += "," + oa_image(png);
    CHECK_EQ(s.post(chat, oa_user(many)).status, 200);
    CHECK(has(message(chat, oa_user(many + "," + oa_image(png))), "17 images, the limit is 16"));
    // other media, and the other API's form
    CHECK(has(message(chat, oa_user(R"({"type":"input_audio","input_audio":{}})")), "text and images only"));
    CHECK(has(message(chat, oa_user(an_image(png))), "'image' is not supported"));
    CHECK(has(message(anth, an_user(oa_image(png))), "'image_url' is not supported"));
    CHECK(has(message(anth, R"({"max_tokens":9,"system":[)" + an_image(png) + R"(],"messages":[{"role":"user","content":"x"}]})"), "'image' is not supported"));
    // image tokens count against the context
    ImageServer small(300);
    CHECK(has(small.post(chat, oa_user(oa_image(rgb_png(512, 512, 1)))).body, "context_length_exceeded"));
    // a backend without images: the answer it always gave, for every form, and nothing is decoded
    s.backend.set_supports_images(false);
    const int calls = s.backend.generate_calls();
    const std::string old = "' is not supported: this server has no vision/audio input (text only)";
    CHECK_EQ(message(chat, oa_user(oa_image(png))), "content part type 'image_url" + old);
    CHECK_EQ(message(anth, an_user(an_image(png))), "content part type 'image" + old);
    CHECK_EQ(message(anth, an_user(R"({"type":"tool_result","tool_use_id":"z","content":[)" + an_image(png) + "]}")), "content part type 'image" + old);
    CHECK_EQ(message(anth + "/count_tokens", an_user(an_image(png))), "content part type 'image" + old);
    CHECK_EQ(s.backend.generate_calls(), calls);
}

MAAVO_TEST(srv_img_memory_is_released) {
    ImageServer s;
    auto released = [&] {
        for (const auto& w : s.backend.last_image_refs()) if (!w.expired()) return false;
        return true;
    };
    const std::string body = "{\"stream\":true," + oa_user(oa_image(rgb_png(320, 256, 1))).substr(1);
    s.backend.set_script([](const std::string&) { return std::string(2000, 'z'); });
    s.backend.set_token_delay_ms(2);
    {   // the client leaves in the middle of the reply
        Client c(s.port);
        c.send(make_request("POST", "/v1/chat/completions", body));
        CHECK(c.fill());
        CHECK(s.backend.last_image_refs().size() == 1 && !released());
    }
    CHECK(wait_for(released));
    CHECK(s.backend.last_stop() != StopReason::Eog);
    {   // and one that leaves while its request waits in the queue
        Client running(s.port);
        running.send(make_request("POST", "/v1/chat/completions", R"({"stream":true,"enable_thinking":false,"messages":[{"role":"user","content":"x"}]})"));
        CHECK(running.fill());
        const int calls = s.backend.generate_calls();
        {
            Client waiting(s.port);
            waiting.send(make_request("POST", "/v1/chat/completions", body));
            CHECK(wait_for([&] { return s.api.queued() == 1; }));   // the image is decoded by now, beside the running generation
        }
        CHECK_EQ(s.backend.generate_calls(), calls);
    }
    CHECK(wait_for([&] { return s.api.queued() == 0 && s.backend.last_image_refs().size() == 1 && released(); }));
}

MAAVO_TEST(srv_img_text_only_is_unchanged) {
    // the prompt text of an Anthropic request that uses every text path, written out; the backend's image support makes no difference
    const std::string body = R"({"max_tokens":9,"system":[{"type":"text","text":"S1"},{"type":"text","text":"S2"}],"messages":[{"role":"user","content":[{"type":"text","text":""},{"type":"text","text":"a"},{"type":"text","text":"b"}]},
        {"role":"assistant","content":[{"type":"thinking","thinking":"hm"},{"type":"text","text":" t "},{"type":"tool_use","id":"1","name":"f","input":{"k":"v"}}]},
        {"role":"user","content":[{"type":"text","text":"later"},{"type":"tool_result","tool_use_id":"1","content":[{"type":"text","text":""},{"type":"text","text":"r1"},{"type":"text","text":"r2"}]}]}]})";
    const std::string want = "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>system\nS1\nS2<|im_end|>\n<|im_start|>user\n\na\nb<|im_end|>\n"
                             "<|im_start|>assistant\n<think>hm</think>t<tool_call>\n<function=f>\n<parameter=k>\nv\n</parameter>\n</function>\n</tool_call><|im_end|>\n"
                             "<|im_start|>tool\nr1\nr2\n<|im_end|>\n<|im_start|>user\nlater<|im_end|>\n<|im_start|>assistant\n<think></think>";
    ImageServer s;
    for (const bool images : {true, false}) {
        s.backend.set_supports_images(images);
        const Response r = s.post("/v1/messages", body);
        CHECK_EQ(r.status, 200);
        CHECK_EQ(s.backend.last_prompt_text(), want);
        CHECK(s.backend.last_options().images.empty());
        CHECK(parse_json(r.body).find("maavo")->find("timing") == nullptr);
    }
}

// ---- reuse (MAAVO_IMAGE_REUSE=1) ----------------------------------------------------------------------------------------

MAAVO_TEST(srv_img_reuse_entries) {
    std::vector<std::string> text;
    std::vector<LoadedImage> im;
    std::vector<std::size_t> size;
    auto load = [&](const Bytes& f) {
        text.push_back(b64(f));
        im.push_back(load_image(qwen4::chat_format(), text.back()));
        size.push_back(text.back().size() + im.back().image->pixels.capacity() * sizeof(float));
    };
    for (int seed = 1; seed <= 3; ++seed) load(rgb_png(256, 256, seed));
    load(with_app1(fixture("base.jpg"), exif(9, false)));   // with a flag to remember
    load(rgb_png(512, 512, 1));
    CHECK(size[4] > size[0]);
    CHECK(size[0] == size[1] && size[1] == size[2]);

    {   // the same bytes give the same result, and nothing else does
        ImageReuse r;
        r.next_request();
        CHECK(!r.find(text[0]));
        {
            const std::string request = text[0];   // the entry must not point into it
            r.add(request, im[0]);
        }
        r.add(text[3], im[3]);
        CHECK(r.entries() == 2 && r.bytes() == size[0] + size[3]);
        for (const std::size_t i : {std::size_t(0), std::size_t(3)}) {
            const std::optional<LoadedImage> hit = r.find(text[i]);
            CHECK(hit.has_value());
            const LoadedImage fresh = load_image(qwen4::chat_format(), text[i]);
            CHECK(hit->image->pixels == fresh.image->pixels && hit->image->size.w == fresh.image->size.w && hit->image->size.h == fresh.image->size.h);
            CHECK(hit->image->grid_w == fresh.image->grid_w && hit->image->grid_h == fresh.image->grid_h && hit->hash == fresh.hash);
            CHECK(hit->w == fresh.w && hit->h == fresh.h && hit->file_bytes == fresh.file_bytes && hit->broken_exif == fresh.broken_exif);
            CHECK(hit->broken_exif == (i == 3));
            CHECK(hit->decode_ms == 0 && hit->resize_ms == 0);
        }
        CHECK(!r.find(text[1]));   // same size, other picture
        CHECK(!r.find("") && !r.find(std::string_view(text[0]).substr(0, text[0].size() - 1)) && !r.find(text[0] + "\n"));
        for (const std::size_t at : {std::size_t(0), text[0].size() / 2, text[0].size() - 1}) {   // one character
            std::string t = text[0];
            t[at] = t[at] == 'A' ? 'B' : 'A';
            CHECK(!r.find(t));
        }
        CHECK(r.entries() == 2 && r.bytes() == size[0] + size[3]);
    }
    {   // the byte limit is exact, and the longest unused image goes
        ImageReuse r(2 * size[0]);
        r.next_request();
        r.add(text[0], im[0]);
        r.add(text[1], im[1]);
        CHECK(r.entries() == 2 && r.bytes() == 2 * size[0]);
        r.next_request();
        CHECK(r.find(text[0]).has_value());
        r.add(text[2], im[2]);
        CHECK(r.entries() == 2 && r.bytes() == 2 * size[0]);
        CHECK(r.find(text[0]).has_value() && r.find(text[2]).has_value() && !r.find(text[1]));
        // an image that does not fit at all drops nothing
        ImageReuse one(size[0]);
        one.next_request();
        one.add(text[0], im[0]);
        one.next_request();
        one.add(text[4], im[4]);
        CHECK(one.entries() == 1 && one.bytes() == size[0] && one.find(text[0]).has_value());
        ImageReuse none(size[0] - 1);
        none.add(text[0], im[0]);
        CHECK(none.entries() == 0 && none.bytes() == 0);
        ImageReuse no_entries(kImageReuseBytes, 0);
        no_entries.add(text[0], im[0]);
        CHECK(no_entries.entries() == 0 && no_entries.bytes() == 0);
    }
    {   // a conversation with more images than fit: the first ones are found again in every request, instead of none
        ImageReuse r(2 * size[0]);
        for (int request = 0; request < 3; ++request) {
            r.next_request();
            for (std::size_t i = 0; i < 3; ++i) {
                const bool hit = r.find(text[i]).has_value();
                CHECK_EQ(hit, request > 0 && i < 2);
                if (!hit) r.add(text[i], im[i]);
                CHECK(r.bytes() <= 2 * size[0]);
            }
        }
    }
    {   // the number of images is limited too
        ImageReuse r(kImageReuseBytes, 2);
        for (std::size_t i = 0; i < 3; ++i) {
            r.next_request();
            r.add(text[i], im[i]);
        }
        CHECK(r.entries() == 2 && r.bytes() == size[1] + size[2]);
        CHECK(!r.find(text[0]) && r.find(text[1]).has_value() && r.find(text[2]).has_value());
    }
}

MAAVO_TEST(srv_img_reuse_requests) {
    ImageServer on(100000, true), off;
    const std::string chat = "/v1/chat/completions", anth = "/v1/messages";
    const Bytes a = rgb_png(320, 256, 1), b = rgb_png(320, 256, 2), c = rgb_png(256, 256, 3);
    // Both servers must hand the same prompt to the backend. Returns the timing of the one with reuse.
    auto both = [&](const std::string& path, const std::string& body) {
        const Response r = on.post(path, body), q = off.post(path, body);
        CHECK(r.status == 200 && q.status == 200);
        CHECK(on.backend.last_prompt_ids() == off.backend.last_prompt_ids());
        CHECK_EQ(r.headers.count("x-maavo-notes") ? r.headers.at("x-maavo-notes") : "", q.headers.count("x-maavo-notes") ? q.headers.at("x-maavo-notes") : "");
        const std::vector<PromptImage> x = on.backend.last_options().images, y = off.backend.last_options().images;
        CHECK_EQ(x.size(), y.size());
        for (std::size_t i = 0; i < x.size(); ++i) CHECK(x[i].hash == y[i].hash && x[i].first == y[i].first && x[i].nx == y[i].nx && x[i].ny == y[i].ny);
        const mj::Value rv = parse_json(r.body), qv = parse_json(q.body);
        const mj::Value &t = at(at(rv, "maavo"), "timing"), &u = at(at(qv, "maavo"), "timing");
        for (const char* key : {"images", "image_bytes", "image_pixels", "image_tokens"}) CHECK_EQ(at(t, key).as_integer(), at(u, key).as_integer());   // what the request holds, reused or not
        // switched off: every image is decoded each time, and no new number appears
        CHECK(at(u, "image_decode_ms").as_number() > 0 && at(u, "image_resize_ms").as_number() > 0);
        CHECK(!u.find("image_reuse_hits") && !u.find("image_reuse_ms") && !u.find("image_reuse_held_bytes"));
        CHECK(at(t, "image_reuse_ms").as_number() >= 0 && at(t, "image_reuse_held_bytes").as_integer() <= static_cast<long long>(kImageReuseBytes));
        return mj::Value(t);
    };
    auto hits = [](const mj::Value& t) { return at(t, "image_reuse_hits").as_integer(); };
    auto held = [](const mj::Value& t) { return at(t, "image_reuse_held_bytes").as_integer(); };
    auto worked = [](const mj::Value& t) { return at(t, "image_decode_ms").as_number() > 0 && at(t, "image_resize_ms").as_number() > 0; };
    auto idle = [](const mj::Value& t) { return at(t, "image_decode_ms").as_number() == 0 && at(t, "image_resize_ms").as_number() == 0; };

    mj::Value t = both(chat, oa_user(oa_image(a)));
    CHECK(hits(t) == 0 && worked(t) && held(t) > 0);
    const long long one = held(t);
    t = both(chat, oa_user(oa_image(a)));
    CHECK(hits(t) == 1 && idle(t) && held(t) == one);
    t = both(anth, an_user(text_block("the other API") + "," + an_image(a)));
    CHECK(hits(t) == 1 && idle(t) && held(t) == one);
    // another picture of the same size
    t = both(chat, oa_user(oa_image(b)));
    CHECK(hits(t) == 0 && worked(t) && held(t) == 2 * one);
    // old and new ones in one request, one of them twice
    t = both(chat, oa_user(oa_image(b) + "," + text_block("x") + "," + oa_image(a) + "," + oa_image(c) + "," + oa_image(c)));
    CHECK(hits(t) == 3 && worked(t));
    // the note belongs to the request's image number
    const Bytes tilted = with_app1(fixture("base.jpg"), exif(9, false));
    both(chat, oa_user(oa_image(tilted)));
    t = both(chat, oa_user(oa_image(a) + "," + oa_image(tilted)));
    CHECK(hits(t) == 2 && idle(t));
    CHECK(on.post(chat, oa_user(oa_image(a) + "," + oa_image(tilted))).headers["x-maavo-notes"].find("image 2: its EXIF data cannot be read") != std::string::npos);

    // refused images are refused every time and leave nothing behind; the limits hold for known images too
    const long long before = held(both(chat, oa_user(oa_image(a))));
    const std::string bad = oa_user(oa_image(a) + "," + oa_image(Bytes(a.begin(), a.end() - 9)));
    const int calls = on.backend.generate_calls();
    for (int i = 0; i < 2; ++i) {
        const Response r = on.post(chat, bad);
        CHECK(r.status == 400 && r.body.find("image 2: the PNG file is truncated") != std::string::npos);
    }
    std::string many = oa_image(a);
    for (int i = 1; i < 17; ++i) many += "," + oa_image(a);
    CHECK(on.post(chat, oa_user(many)).body.find("17 images, the limit is 16") != std::string::npos);
    CHECK_EQ(on.backend.generate_calls(), calls);
    t = both(chat, oa_user(oa_image(a)));
    CHECK(hits(t) == 1 && held(t) == before);

    // text-only requests carry nothing of this
    const Response r = on.post(chat, oa_user(text_block("only text")));
    CHECK(r.status == 200 && r.body.find("image_") == std::string::npos && on.backend.last_options().images.empty());
}

MAAVO_TEST(srv_img_reuse_memory) {
    std::weak_ptr<const PreprocessedImage> ref;
    {
        ImageServer s(100000, true);
        s.backend.set_script([](const std::string&) { return std::string(2000, 'z'); });
        s.backend.set_token_delay_ms(2);
        const std::string body = "{\"stream\":true," + oa_user(oa_image(rgb_png(320, 256, 1))).substr(1);
        for (int i = 0; i < 2; ++i) {   // the client leaves in the middle of the reply: with a new image, then with a known one
            {
                Client c(s.port);
                c.send(make_request("POST", "/v1/chat/completions", body));
                CHECK(c.fill());
            }
            CHECK(wait_for([&] { return s.backend.last_image_refs().size() == 1 && s.backend.last_image_refs()[0].use_count() == 1; }));   // only the server's copy is left
            const auto now = s.backend.last_image_refs()[0];
            if (i) CHECK(now.lock() == ref.lock());
            ref = now;
        }
        CHECK(!ref.expired());
        // what one server keeps is unknown to another
        ImageServer other(100000, true);
        const mj::Value v = parse_json(other.post("/v1/chat/completions", oa_user(oa_image(rgb_png(320, 256, 1)))).body);
        CHECK_EQ(at(at(at(v, "maavo"), "timing"), "image_reuse_hits").as_integer(), 0);
    }
    CHECK(ref.expired());
}
