#pragma once
// Sketch of an output matrix: a copy with two bits per weight, in which the decode kernels look for the rows with the best logits before they compute them (kernels/hip/decode_head.h; the format is in
// kernels/hip/decode_params.h).
#include <cstddef>
#include <cstdint>
#include <memory>

#include "core/quant/dequant.h"

namespace maavo::engine {

// One row of weights as the sketch has it: (2h - 3) * step * unit is the weight, up to an error of err (root mean square)
struct SketchRow {
    std::uint8_t h[2048];     // 0..3
    std::uint8_t step[32];    // of 64 columns each
    float unit, err;
};
void sketch_row(const float* w, SketchRow& out);

std::size_t sketch_bytes(std::size_t rows);
// The sketch of a matrix with 2048 columns whose rows lie one after another, `row_bytes` apart, in the format that `dequant` reads. rows: a multiple of kSketchRows. Runs on `threads` threads.
std::unique_ptr<std::uint8_t[]> sketch_matrix(const std::uint8_t* w, std::size_t row_bytes, std::size_t rows, quant::DequantFn dequant, int threads);

} // namespace maavo::engine
