#pragma once
// Sketch of an output matrix: a copy with two bits per weight, in which the decode kernels look for the rows with the best logits before they compute them (kernels/hip/decode_head.h; the format is in
// kernels/hip/decode_params.h).
#include <cstddef>
#include <cstdint>
#include <memory>

#include "core/quant/dequant.h"

namespace maavo::engine {

// One row of weights as the sketch has it: (2h - 3) * step * unit is the weight, up to an error of err (root mean square). And with the bit for the second look: (4h + 2b - 7) * step * unit_b, err_b
struct SketchRow {
    std::uint8_t h[2048];     // 0..3
    std::uint8_t b[2048];     // 0, 1
    std::uint8_t step[32];    // of 64 columns each
    float unit, err, unit_b, err_b;
};
void sketch_row(const float* w, SketchRow& out);

std::size_t sketch_bytes(std::size_t rows);
std::size_t fine_bytes(std::size_t rows);   // of the bits for the second look
// The sketch of a matrix with 2048 columns whose rows lie one after another, `row_bytes` apart, in the format that `dequant` reads, and the bits for the second look if somebody wants them (fine).
// rows: a multiple of kSketchRows. Runs on a thread per core.
std::unique_ptr<std::uint8_t[]> sketch_matrix(const std::uint8_t* w, std::size_t row_bytes, std::size_t rows, quant::DequantFn dequant, std::uint8_t* fine = nullptr);

} // namespace maavo::engine
