// V7: fills rows [first, first + n) of the reduced draft head for the tokens ids[0 .. n): the output head's row (from the full head in VRAM), the embedding row and
// the row <-> token maps. Everything is written by shader stores (like cache_ops.hip), so the draft and sampler kernels never read a stale L2 line.
// A head or embedding row owns the bytes [row * row_bytes, (row + 1) * row_bytes) and nothing else: the tables are the GGUF rows, one after the other.
#include <hip/hip_runtime.h>
#include <stdint.h>

#include "draft_rows_params.h"

using namespace maavo_dr;

extern "C" __global__ __launch_bounds__(256) void draft_rows(RowFill a) {
    const int t = threadIdx.x;
    for (int i = blockIdx.x; i < a.n; i += gridDim.x) {   // one workgroup per row
        const int id = a.ids[i], row = a.row[i];
        const uint4* s = reinterpret_cast<const uint4*>(a.head_src + (size_t)id * a.head_row);
        uint4* d = reinterpret_cast<uint4*>(a.head_dst + (size_t)row * a.head_row);
        for (int k = t; k < a.head_row / 16; k += 256) d[k] = s[k];
        s = reinterpret_cast<const uint4*>(a.emb_src + (size_t)i * a.emb_row);
        d = reinterpret_cast<uint4*>(a.emb_dst + (size_t)row * a.emb_row);
        for (int k = t; k < a.emb_row / 16; k += 256) d[k] = s[k];
        if (t == 0) {
            a.idmap[row] = id;
            if (a.inv) a.inv[id] = row;
        }
    }
    if (a.inv)   // tokens that lost their row; none of them is in ids
        for (int i = blockIdx.x * 256 + t; i < a.n_gone; i += gridDim.x * 256) a.inv[a.gone[i]] = -1;
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
}
