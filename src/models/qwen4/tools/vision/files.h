#pragma once
// Files of the vision tools (maavo-vision, maavo-vision-gpu): PPM images in, arrays out and in.
// Array files: int32 rows, int32 columns, then rows * columns F32 values, little-endian.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include "models/qwen4/ref/vision.h"

namespace maavo::vision_tool {

using cpu::ref::EmbeddingDiff;
using cpu::ref::ImageSize;

struct Rgb {
    ImageSize size;
    std::vector<std::uint8_t> px;
};

// Binary PPM (P6), 8 bits per channel.
inline Rgb read_ppm(const std::string& path) {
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

inline void write_file(const std::string& path, const std::function<void(std::ofstream&)>& body) {
    std::ofstream f(path, std::ios::binary);
    body(f);
    f.close();
    if (!f) throw std::runtime_error("cannot write " + path);
}

inline void write_array(const std::string& path, const float* d, int rows, int cols) {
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
inline Array read_array(const std::string& path) {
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

inline void print_diff(const char* what, const float* a, int rows, int cols, const Array& b) {
    if (rows != b.rows || cols != b.cols)
        throw std::runtime_error(std::string(what) + ": shapes differ, " + std::to_string(rows) + "x" + std::to_string(cols) + " and " + std::to_string(b.rows) + "x" + std::to_string(b.cols));
    const EmbeddingDiff d = cpu::ref::compare_embeddings(a, b.d.data(), rows, cols);
    std::printf("%s rows %d cols %d max_abs %.9g mean_abs %.9g cosine %.12f min_row_cosine %.12f ref_rms %.9g\n", what, rows, cols, d.max_abs, d.mean_abs, d.cosine, d.min_cosine, d.ref_rms);
}

} // namespace maavo::vision_tool
