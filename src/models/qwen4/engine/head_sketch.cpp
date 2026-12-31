#include "models/qwen4/engine/head_sketch.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <vector>

#include "models/qwen4/kernels/decode_params.h"

namespace maavo::engine {

using namespace maavo_pk;

constexpr int kLanes = kSketchLanes, kLaneCols = kE / kLanes;
static_assert(sizeof SketchRow::h == kE && sizeof SketchRow::step == kLanes);

namespace {
// Scalar products of a row w with itself and with its levels r, and of the levels with themselves
struct Fit {
    float ww = 0.f, wr = 0.f, rr = 0.f;
    float scale() const { return ww / wr; }
    float error() const {
        const float f = scale();
        return std::sqrt(std::max(f * f * rr - 2.f * f * wr + ww, 0.f) / static_cast<float>(kE));
    }
};
} // namespace

// Two bits and one step for 64 weights: the step is half of the largest weight, so that no weight lies outside the outer levels. The unit is not the one with the smallest error. That one would make
// every row a bit shorter than it is, and the estimates of the largest logits, whose rows point where the activations do, too low. This one gives w . r = w . w for the row w and its sketch r.
void sketch_row(const float* w, SketchRow& out) {
    float peak[kLanes], top = 0.f;
    for (int l = 0; l < kLanes; ++l) {
        float a = 0.f;
        for (int j = 0; j < kLaneCols; ++j) a = std::max(a, std::fabs(w[l * kLaneCols + j]));
        peak[l] = a;
        top = std::max(top, a);
    }
    if (!(top > 0.f)) {
        std::memset(&out, 0, sizeof out);
        return;
    }
    const float base = top / (2 * 255.f);        // step 255 is half of the largest weight of the row
    Fit two, three;                              // the levels (h - 1.5) * step * base, and (h + b / 2 - 1.75) * step * base
    for (int l = 0; l < kLanes; ++l) {
        out.step[l] = static_cast<std::uint8_t>(std::clamp(std::ceil(peak[l] / top * 255.f), 1.f, 255.f));
        const float u = static_cast<float>(out.step[l]) * base, iu = 1.f / u;
        float a = 0.f, b = 0.f, c = 0.f, d = 0.f, e = 0.f;
        for (int j = 0; j < kLaneCols; ++j) {
            const float x = w[l * kLaneCols + j], y = x * iu + 2.f;
            const int h = std::clamp(static_cast<int>(y), 0, 3), half = y - static_cast<float>(h) >= 0.5f;
            const float r = (static_cast<float>(h) - 1.5f) * u, s = (static_cast<float>(2 * h + half) - 3.5f) * (0.5f * u);
            out.h[l * kLaneCols + j] = static_cast<std::uint8_t>(h);
            out.b[l * kLaneCols + j] = static_cast<std::uint8_t>(half);
            a += x * x;
            b += x * r;
            c += r * r;
            d += x * s;
            e += s * s;
        }
        two.ww += a;
        two.wr += b;
        two.rr += c;
        three.ww += a;
        three.wr += d;
        three.rr += e;
    }
    out.unit = two.scale() * base / 2.f;
    out.err = two.error();
    out.unit_b = three.scale() * base / 4.f;
    out.err_b = three.error();
}

std::size_t sketch_bytes(std::size_t rows) { return rows / kSketchRows * kSketchBlock; }
std::size_t fine_bytes(std::size_t rows) { return rows / kSketchRows * kFineBlock; }

std::unique_ptr<std::uint8_t[]> sketch_matrix(const std::uint8_t* w, std::size_t row_bytes, std::size_t rows, quant::DequantFn dequant, std::uint8_t* fine) {
    if (rows % kSketchRows) throw std::invalid_argument("sketch_matrix: the number of rows is not a multiple of 8");
    std::unique_ptr<std::uint8_t[]> out(new std::uint8_t[sketch_bytes(rows)]);
    std::atomic<std::size_t> next{0};
    const std::size_t blocks = rows / kSketchRows;
    const auto work = [&] {
        alignas(64) float x[kE];
        SketchRow s;
        constexpr std::size_t CHUNK = 64;
        for (std::size_t c; (c = next.fetch_add(CHUNK)) < blocks;)
            for (std::size_t b = c; b < std::min(c + CHUNK, blocks); ++b) {
                std::uint8_t* const o = out.get() + b * kSketchBlock;
                for (std::size_t r = 0; r < kSketchRows; ++r) {
                    dequant(w + (b * kSketchRows + r) * row_bytes, x, kE);
                    sketch_row(x, s);
                    for (int i = 0; i < kE / 16; ++i) {   // word i: the columns 16 i .. 16 i + 15, four at a time in the bytes of a word
                        std::uint32_t q[4];
                        std::memcpy(q, s.h + 16 * i, 16);
                        const std::uint32_t v = q[0] | q[1] << 2 | q[2] << 4 | q[3] << 6;
                        std::memcpy(o + r * kSketchCodes + 4 * static_cast<std::size_t>(i), &v, 4);
                    }
                    for (std::size_t l = 0; l < kLanes; ++l) o[kSketchSteps + l * kSketchRows + r] = s.step[l];
                    const PSketchRow c1{s.unit, s.err};
                    std::memcpy(o + kSketchUnits + r * sizeof c1, &c1, sizeof c1);
                    if (!fine) continue;
                    std::uint8_t* const p = fine + b * kFineBlock;
                    for (int i = 0; i < kE / 32; ++i) {       // word i: the columns 32 i .. 32 i + 31, four at a time in the bytes of a word
                        std::uint32_t v = 0, q;
                        for (int k = 0; k < 8; ++k) {
                            std::memcpy(&q, s.b + 32 * i + 4 * k, 4);
                            v |= q << k;
                        }
                        std::memcpy(p + r * kFineBits + 4 * static_cast<std::size_t>(i), &v, 4);
                    }
                    const PSketchRow c2{s.unit_b, s.err_b};
                    std::memcpy(p + kFineUnits + r * sizeof c2, &c2, sizeof c2);
                }
            }
    };
    std::vector<std::thread> pool;
    for (int i = 1; i < std::clamp(static_cast<int>(std::thread::hardware_concurrency()) / 2, 1, 8); ++i) pool.emplace_back(work);
    work();
    for (std::thread& t : pool) t.join();
    return out;
}

} // namespace maavo::engine
