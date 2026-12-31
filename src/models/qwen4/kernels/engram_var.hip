// M12.1: engram table rows in Q4_1 (4 blocks of 20 B = 80 B per 128-element row: half d, half m, 16 bytes of nibbles; value = q * d + m, as
// src/core/quant/dequant.cpp deq_q4_1). An object of its own: ops.co and prefill_ops.co (IQ4_NL rows) are unchanged.
#include <hip/hip_runtime.h>
#include <stdint.h>

#include "kernels/hip/prefill_common.h"
#include "prefill_params.h"

using namespace pf;

__device__ __forceinline__ float engram_q4_1(const uint8_t* rows, size_t row_bytes, int idx) {   // idx 0..2047 = head * 128 + element
    const int h = idx >> 7, j = idx & 127, blk = j >> 5, jj = j & 31;
    const uint8_t* b = rows + (size_t)h * row_bytes + blk * 20;
    const uint8_t q = b[4 + (jj & 15)];
    return (float)(jj < 16 ? (q & 15) : (q >> 4)) * ldh(b) + ldh(b + 2);
}

// ops path: 16 rows of one token -> E[2048]; grid = 8, block 256 (engram_dequant of ops.hip)
extern "C" __global__ __launch_bounds__(256) void engram_dequant_q4_1(const uint8_t* rows, float* E, int row_bytes) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    E[idx] = engram_q4_1(rows, row_bytes, idx);
}

// batched prefill: rows [T][16][row_bytes] -> Eg [T][2048] F32 and a 16-bit copy (half != 0: F16, the A operand of the quantized GEMMs; 0: BF16, the A operand
// of the BF16 GEMMs); grid = T * 8, block 256 (pf_engram_deq of prefill_ops.hip)
extern "C" __global__ __launch_bounds__(256) void pf_engram_deq_q4_1(const uint8_t* rows, int row_bytes, float* Eg, unsigned short* E16, int half) {
    const int t = blockIdx.x >> 3, idx = (blockIdx.x & 7) * 256 + threadIdx.x;
    const float v = engram_q4_1(rows + (size_t)t * 16 * row_bytes, row_bytes, idx);
    Eg[(size_t)t * maavo_pf::row32(2048) + idx] = v;
    E16[(size_t)t * maavo_pf::row16(2048) + idx] = half ? f2h_bits(v) : f2bf_bits(v);
}

// batched prefill, IQ4_NL table with quantized PLE projections: pf_engram_deq with an F16 copy
extern "C" __global__ __launch_bounds__(256) void pf_engram_deq_f16(const uint8_t* rows, int row_bytes, float* Eg, unsigned short* E16) {
    const int t = blockIdx.x >> 3, idx = (blockIdx.x & 7) * 256 + threadIdx.x;
    const int h = idx >> 7, j = idx & 127, blk = j >> 5, jj = j & 31;
    const uint8_t* b = rows + ((size_t)t * 16 + h) * row_bytes + blk * 18;
    const uint8_t q = b[2 + (jj & 15)];
    const float v = ldh(b) * (float)kIq4Values[jj < 16 ? (q & 15) : (q >> 4)];
    Eg[(size_t)t * maavo_pf::row32(2048) + idx] = v;
    E16[(size_t)t * maavo_pf::row16(2048) + idx] = f2h_bits(v);
}
