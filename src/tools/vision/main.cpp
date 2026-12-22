// maavo-vision: the CPU reference of the vision path as a command (task M11.1).
//
//   maavo-vision gen DIR                                  write the synthetic test images (PPM) into DIR
//   maavo-vision info -m MMPROJ [-i IMAGE.ppm | --size WxH]   configuration, resized size and token count (no encoder run)
//   maavo-vision encode -m MMPROJ -i IMAGE.ppm [options]  run the encoder
//   maavo-vision compare A.bin B.bin                      errors of A against B
//
// encode options:
//   -o FILE            write the image tokens (format below)
//   --pre FILE         write the preprocessed pixels (rows = height * width, columns = 3)
//   --ref FILE         compare the image tokens with FILE; --ref-pre FILE compares the pixels
//   --taps DIR         write every intermediate output (patch_embed, pos_embed, layer_out-N, post_ln) into DIR
//   --numerics f32|ggml        activation numerics (default f32; ggml: llama.cpp's CPU roundings); --no-kv-f16: ggml without F16 K / V
//   --merger-gelu tanh|erf     activation of the merger (default tanh, as llama.cpp)
//   --min-tokens N --max-tokens N   size limits (default 8 and 2116, as llama.cpp); also for info
//   -t N               threads (default 4)
// Array files: int32 rows, int32 columns, then rows * columns F32 values, little-endian (the format of llama.cpp's MTMD_DEBUG_EMBEDDINGS).
// Exit status: 0 ok, 1 error, 2 usage.
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include "cpu/ref/vision.h"

using namespace maavo;
using namespace maavo::cpu::ref;

namespace {

struct Rgb {
    ImageSize size;
    std::vector<std::uint8_t> px;
};

// Binary PPM (P6), 8 bits per channel.
Rgb read_ppm(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    auto token = [&]() {
        std::string t;
        for (int c = f.get(); c != EOF; c = f.get()) {
            if (c == '#') { while (c != EOF && c != '\n') c = f.get(); continue; }
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') { if (t.empty()) continue; break; }
            t.push_back(static_cast<char>(c));
        }
        return t;
    };
    auto number = [&](const char* what) {
        const std::string t = token();
        if (t.empty() || t.size() > 6 || t.find_first_not_of("0123456789") != std::string::npos) throw std::runtime_error(path + ": bad PPM " + what);
        return std::atoi(t.c_str());
    };
    if (token() != "P6") throw std::runtime_error(path + ": not a binary PPM (P6)");
    Rgb r;
    r.size.w = number("width");
    r.size.h = number("height");
    if (number("maximum value") != 255 || r.size.w <= 0 || r.size.h <= 0) throw std::runtime_error(path + ": unsupported PPM (needs 8 bits per channel and a positive size)");
    r.px.resize(static_cast<std::size_t>(r.size.w) * static_cast<std::size_t>(r.size.h) * 3);
    f.read(reinterpret_cast<char*>(r.px.data()), static_cast<std::streamsize>(r.px.size()));
    if (f.gcount() != static_cast<std::streamsize>(r.px.size())) throw std::runtime_error(path + ": truncated");
    return r;
}

void write_file(const std::string& path, const std::function<void(std::ofstream&)>& body) {
    std::ofstream f(path, std::ios::binary);
    body(f);
    f.close();
    if (!f) throw std::runtime_error("cannot write " + path);
}

void write_array(const std::string& path, const float* d, int rows, int cols) {
    write_file(path, [&](std::ofstream& f) {
        const std::int32_t hdr[2] = {rows, cols};
        f.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
        f.write(reinterpret_cast<const char*>(d), static_cast<std::streamsize>(sizeof(float)) * rows * cols);
    });
}

struct Array {
    int rows = 0, cols = 0;
    std::vector<float> d;
};
Array read_array(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::int32_t hdr[2] = {0, 0};
    f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    if (!f || hdr[0] <= 0 || hdr[1] <= 0 || std::int64_t(hdr[0]) * hdr[1] > (std::int64_t(1) << 30)) throw std::runtime_error(path + ": bad array header");
    Array a{hdr[0], hdr[1], {}};
    a.d.resize(static_cast<std::size_t>(a.rows) * static_cast<std::size_t>(a.cols));
    f.read(reinterpret_cast<char*>(a.d.data()), static_cast<std::streamsize>(a.d.size() * sizeof(float)));
    if (!f || f.peek() != EOF) throw std::runtime_error(path + ": size does not match its header");
    return a;
}

void print_diff(const char* what, const float* a, int rows, int cols, const Array& b) {
    if (rows != b.rows || cols != b.cols)
        throw std::runtime_error(std::string(what) + ": shapes differ, " + std::to_string(rows) + "x" + std::to_string(cols) + " and " + std::to_string(b.rows) + "x" + std::to_string(b.cols));
    const EmbeddingDiff d = compare_embeddings(a, b.d.data(), rows, cols);
    std::printf("%s rows %d cols %d max_abs %.9g mean_abs %.9g cosine %.12f min_row_cosine %.12f ref_rms %.9g\n", what, rows, cols, d.max_abs, d.mean_abs, d.cosine, d.min_cosine, d.ref_rms);
}

// ---------------------------------------------------------------- test images

// 5 x 7 glyphs (rows top to bottom, bit 4 = left column), enough for text-like patterns.
constexpr std::uint8_t kGlyph[12][7] = {
    {0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11}, {0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E}, {0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E},
    {0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F}, {0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11}, {0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11},
    {0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11}, {0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E}, {0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E},
    {0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F}, {0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04}, {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00},
};

struct Lcg {   // fixed generator: the images are the same on every platform
    std::uint32_t s;
    std::uint32_t next() { s = s * 1664525u + 1013904223u; return s >> 16; }
};

using PixelFn = std::function<void(int x, int y, std::uint8_t* rgb)>;

void gen_images(const std::string& dir) {
    auto save = [&](const std::string& name, int w, int h, const PixelFn& fn) {
        std::vector<std::uint8_t> px(static_cast<std::size_t>(w) * static_cast<std::size_t>(h) * 3);
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) fn(x, y, px.data() + (static_cast<std::size_t>(y) * static_cast<std::size_t>(w) + static_cast<std::size_t>(x)) * 3);
        const std::string path = dir + "/" + name + ".ppm";
        write_file(path, [&](std::ofstream& f) {
            f << "P6\n" << w << " " << h << "\n255\n";
            f.write(reinterpret_cast<const char*>(px.data()), static_cast<std::streamsize>(px.size()));
        });
        std::printf("%s %dx%d\n", path.c_str(), w, h);
    };
    auto gradient = [](int w, int h) -> PixelFn {
        return [w, h](int x, int y, std::uint8_t* p) {
            p[0] = static_cast<std::uint8_t>(x * 255 / (w - 1));
            p[1] = static_cast<std::uint8_t>(y * 255 / (h - 1));
            p[2] = static_cast<std::uint8_t>(255 - (x + y) * 255 / (w + h - 2));
        };
    };
    auto text = [](int scale, std::uint32_t seed, int cols) -> PixelFn {   // dark glyphs on a light page, cells of 6 x 9 dots
        std::vector<std::uint8_t> cells(4096);
        Lcg r{seed};
        for (std::uint8_t& c : cells) c = static_cast<std::uint8_t>(r.next() % 12);
        return [scale, cells, cols](int x, int y, std::uint8_t* p) {
            const int gx = x / scale, gy = y / scale, cx = gx / 6, cy = gy / 9, dx = gx % 6, dy = gy % 9;
            const std::uint8_t* g = kGlyph[cells[static_cast<std::size_t>(cy * cols + cx) % cells.size()]];
            const bool ink = dx < 5 && dy < 7 && (g[dy] >> (4 - dx) & 1);
            p[0] = ink ? 20 : 250; p[1] = ink ? 24 : 248; p[2] = ink ? static_cast<std::uint8_t>(40 + 60 * (cy % 3)) : 240;
        };
    };
    save("gradient_512x512", 512, 512, gradient(512, 512));             // already aligned: no resize
    save("gradient_640x427", 640, 427, gradient(640, 427));             // 3:2, resized
    save("text_800x300", 800, 300, text(3, 11, 45));                    // wide
    save("text_250x900", 250, 900, text(2, 12, 21));                    // tall
    save("grid48_768x768", 768, 768, [](int x, int y, std::uint8_t* p) {   // 48 x 48 patches: the position table unscaled
        const bool a = ((x / 24) + (y / 40)) % 2 == 0;
        const int d = (x - 384) * (x - 384) + (y - 384) * (y - 384);
        p[0] = a ? 220 : 30; p[1] = d < 200 * 200 ? 200 : 60; p[2] = static_cast<std::uint8_t>((x ^ y) & 255);
    });
    save("tiny_40x30", 40, 30, gradient(40, 30));                       // below the minimum: enlarged
    save("strip_1000x50", 1000, 50, text(2, 13, 84));                   // 20:1
    {
        std::vector<std::uint8_t> noise(static_cast<std::size_t>(333) * 517 * 3);
        Lcg r{14};
        for (std::uint8_t& v : noise) v = static_cast<std::uint8_t>(r.next() & 255);
        save("noise_333x517", 333, 517, [&](int x, int y, std::uint8_t* p) { std::memcpy(p, noise.data() + static_cast<std::size_t>(y * 333 + x) * 3, 3); });
    }
    save("large_2400x1600", 2400, 1600, text(5, 15, 80));               // above the default maximum: reduced
}

[[noreturn]] void usage(const char* why) {
    std::fprintf(stderr, "maavo-vision: %s\nusage: maavo-vision gen DIR | info -m MMPROJ [-i IMAGE.ppm | --size WxH] | encode -m MMPROJ -i IMAGE.ppm [options] | compare A.bin B.bin\n(options: see the head of src/tools/vision/main.cpp)\n", why);
    std::exit(2);
}

struct Args {
    std::string model, image, out, pre, ref, ref_pre, taps;
    ImageSize size;
    int threads = 4, min_tokens = 8, max_tokens = 2116;
    VisionOptions opt;
};

Args parse(int argc, char** argv) {
    Args a;
    for (int i = 2; i < argc; ++i) {
        const std::string k = argv[i];
        auto val = [&]() -> std::string { if (i + 1 >= argc) usage(("missing value of " + k).c_str()); return argv[++i]; };
        auto num = [&]() { const int v = std::atoi(val().c_str()); if (v <= 0) usage((k + " needs a positive number").c_str()); return v; };
        if (k == "-m") a.model = val();
        else if (k == "-i") a.image = val();
        else if (k == "-o") a.out = val();
        else if (k == "--pre") a.pre = val();
        else if (k == "--ref") a.ref = val();
        else if (k == "--ref-pre") a.ref_pre = val();
        else if (k == "--taps") a.taps = val();
        else if (k == "--no-kv-f16") a.opt.kv_f16 = false;
        else if (k == "-t") a.threads = num();
        else if (k == "--min-tokens") a.min_tokens = num();
        else if (k == "--max-tokens") a.max_tokens = num();
        else if (k == "--size") { if (std::sscanf(val().c_str(), "%dx%d", &a.size.w, &a.size.h) != 2) usage("--size needs WxH"); }
        else if (k == "--numerics") {
            const std::string v = val();
            if (v == "f32") a.opt.numerics = VisionNumerics::F32; else if (v == "ggml") a.opt.numerics = VisionNumerics::GgmlCpu; else usage("--numerics needs f32 or ggml");
        } else if (k == "--merger-gelu") {
            const std::string v = val();
            if (v == "tanh") a.opt.merger_gelu = MergerGelu::Tanh; else if (v == "erf") a.opt.merger_gelu = MergerGelu::Erf; else usage("--merger-gelu needs tanh or erf");
        } else usage(("unknown option " + k).c_str());
    }
    if (a.model.empty()) usage("-m is required");
    if (a.max_tokens < a.min_tokens) usage("--max-tokens is below --min-tokens");
    return a;
}

double seconds_since(std::chrono::steady_clock::time_point t) { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count(); }

int run(int argc, char** argv) {
    if (argc < 2) usage("no command");
    const std::string cmd = argv[1];
    if (cmd == "gen") {
        if (argc != 3) usage("gen needs a directory");
        gen_images(argv[2]);
        return 0;
    }
    if (cmd == "compare") {
        if (argc != 4) usage("compare needs two files");
        const Array a = read_array(argv[2]), b = read_array(argv[3]);
        print_diff("compare", a.d.data(), a.rows, a.cols, b);
        return 0;
    }
    if (cmd != "info" && cmd != "encode") usage(("unknown command " + cmd).c_str());
    const Args a = parse(argc, argv);
    std::string err;
    const auto file = gguf::GgufFile::open(a.model, err);
    if (!file) throw std::runtime_error(a.model + ": " + err);
    const auto enc = VisionEncoder::open(*file, a.opt, err);
    if (!enc) throw std::runtime_error(a.model + ": " + err);
    const VisionConfig& c = enc->config();
    const PixelLimits lim = PixelLimits::from_tokens(c, a.min_tokens, a.max_tokens);

    if (cmd == "info") {
        std::printf("embd %d ff %d layers %d heads %d patch %d merge %d out %d positions %dx%d eps %.9g\n", c.n_embd, c.n_ff, c.n_layer, c.n_head, c.patch, c.merge, c.n_out, c.pos_side, c.pos_side, static_cast<double>(c.eps));
        const ImageSize in = a.image.empty() ? a.size : read_ppm(a.image).size;
        if (in.w > 0) {
            const ImageSize s = vision_target_size(in, c.align(), lim);
            const int gw = s.w / c.align(), gh = s.h / c.align();
            std::printf("image %dx%d -> %dx%d, %d tokens (%d x %d), %d positions\n", in.w, in.h, s.w, s.h, gw * gh, gw, gh, image_position_count(gw, gh));
        }
        return 0;
    }

    if (a.image.empty()) usage("encode needs -i");
    const Rgb img = read_ppm(a.image);
    const auto t0 = std::chrono::steady_clock::now();
    const PreprocessedImage p = preprocess_image(c, img.px.data(), img.size, lim);
    const double t_pre = seconds_since(t0);
    std::printf("image %dx%d -> %dx%d, %d tokens (%d x %d)\n", img.size.w, img.size.h, p.size.w, p.size.h, p.n_tokens(), p.grid_w, p.grid_h);
    const int n_px = p.size.w * p.size.h;
    if (!a.pre.empty()) write_array(a.pre, p.pixels.data(), n_px, 3);
    if (!a.ref_pre.empty()) print_diff("pixels", p.pixels.data(), n_px, 3, read_array(a.ref_pre));
    VisionEncoder::Tap tap;
    if (!a.taps.empty())
        tap = [&](const char* name, int layer, const float* d, int rows, int cols) {
            write_array(a.taps + "/" + name + (layer >= 0 ? "-" + std::to_string(layer) : std::string()) + ".bin", d, rows, cols);
        };
    ThreadPool pool(a.threads);
    const auto t1 = std::chrono::steady_clock::now();
    const std::vector<float> e = enc->encode(pool, p, tap);
    std::printf("preprocess %.3f s, encode %.3f s, %d threads (reference code, not a performance figure)\n", t_pre, seconds_since(t1), pool.size());
    if (!a.out.empty()) write_array(a.out, e.data(), p.n_tokens(), c.n_out);
    if (!a.ref.empty()) print_diff("tokens", e.data(), p.n_tokens(), c.n_out, read_array(a.ref));
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "maavo-vision: %s\n", e.what());
        return 1;
    }
}
