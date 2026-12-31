// Fills rows of the draft head for the tokens ids[0 .. n): the row of the output matrix, its sketch, and the row <-> token maps. Everything is written by shader stores (like cache_ops.hip), so the
// draft and sampler kernels never read a stale L2 line. A row owns its head_row bytes and nothing else: the rows stand one after the other, as in the file.
#include <hip/hip_runtime.h>
#include <stdint.h>

#include "decode_params.h"
#include "draft_rows_params.h"

using namespace maavo_dr;

// The sketch of a row: its part of a block of eight (decode_params.h)
__device__ __forceinline__ void copy_sketch(const RowFill& a, int from, int to, int t) {
    using namespace maavo_pk;
    const uint8_t* const s = a.sketch_src + (size_t)(from / kSketchRows) * kSketchBlock;
    uint8_t* const d = a.sketch_dst + (size_t)(to / kSketchRows) * kSketchBlock;
    const int i = from % kSketchRows, k = to % kSketchRows;
    if (t < kSketchCodes / 16) reinterpret_cast<uint4*>(d + k * kSketchCodes)[t] = reinterpret_cast<const uint4*>(s + i * kSketchCodes)[t];
    if (t < kSketchLanes) d[kSketchSteps + t * kSketchRows + k] = s[kSketchSteps + t * kSketchRows + i];
    if (t == 0) reinterpret_cast<PSketchRow*>(d + kSketchUnits)[k] = reinterpret_cast<const PSketchRow*>(s + kSketchUnits)[i];
}

extern "C" __global__ __launch_bounds__(256) void draft_rows(RowFill a) {
    const int t = threadIdx.x;
    for (int i = blockIdx.x; i < a.n; i += gridDim.x) {   // one workgroup per row
        const int id = a.ids[i], row = a.row[i];
        const uint4* s = reinterpret_cast<const uint4*>(a.head_src + (size_t)id * a.head_row);
        uint4* d = reinterpret_cast<uint4*>(a.head_dst + (size_t)row * a.head_row);
        for (int k = t; k < a.head_row / 16; k += 256) d[k] = s[k];
        if (a.sketch_dst) copy_sketch(a, id, row, t);
        if (t == 0) {
            a.idmap[row] = id;
            a.inv[id] = row;
        }
    }
    for (int i = blockIdx.x * 256 + t; i < a.n_gone; i += gridDim.x * 256) a.inv[a.gone[i]] = -1;   // tokens that lost their row; none of them is in ids
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
}
