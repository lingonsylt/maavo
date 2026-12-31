#pragma once
// What the host and the kernels of the batched prefill share (prefill_gemm.hip, prefill_ops.hip, src/models/qwen4/engine/prefill.cpp).
#include <stdint.h>

namespace maavo_pf {

// A row of a matrix in the scratch memory is 256 bytes longer than its contents. The L2 cache has 16 channels, which take turns every 256 bytes: if the rows were a multiple of 4 KB apart, the few columns
// that a tile of a product reads of its 64 or 128 rows at a time would all come from the same channel.
constexpr int row32(int n) { return n + 64; }    // of F32
constexpr int row16(int n) { return n + 128; }   // of F16 or BF16
// The residual [tokens][4][2048]
constexpr int kStream = row32(2048), kToken = row32(4 * kStream);

constexpr int kZ = 272;   // a row behind the down projection of a hyper-connection: 256 values for the up projection, up to 4 gates of the block's output, padding

// One launch of pf_hc: what happens between two blocks, for T tokens
struct Hyper {
    float* H;                       // the residual [T][4][2048]
    const float *y, *gates;         // the output of the block before [T][2048] and its gates [T][4]. gates = null: nothing is added, and y is any memory of that size
    const float* norm;              // [4][2048]
    const uint8_t *down, *up;       // [N][8192], N = 256 or 260; [8192][256]
    const float* scale;             // [T][4]: 1 / rms of the rows of the residual before the sum
    float *new_scale, *new_gates;   // behind it; the gates of the next block's output, if the down projection has them
    float* z;                       // [4][pitch / kZ][kZ]
    uint16_t *lo, *a16, *abf;       // [T][256]; the input of the next block as F16 and, unless it is null, as BF16
    int* work;                      // [kHcWork], zero before and after a launch
    unsigned long long pitch;
    int T, N, workers;              // workers: the grid
    int lead, unit;                 // the order of the parts, see hyper()
    float eps;
};
constexpr int kHcWork = 4 + 8192 / 128;

// The routed experts of a layer. Its (token, choice) pairs are sorted by expert and cut into tiles, up to 128 pairs of one expert each.
struct Tile { int expert, first, rows, pad; };

// Which tiles a kernel works on: [first, end) of the tile list. pf_moe_plan writes three of them per layer.
struct TileRange { int first, end; };
struct TileRanges {
    TileRange here, away, all;   // tiles whose expert is in the cache; tiles whose expert the feed brings; both
};

// The experts of a layer that are not in the cache: a bit each
struct Away { unsigned bits[8]; };

// One launch of pf_feed: brings the experts of a layer that are not in the cache.
struct Feed {
    const uint8_t* store;        // the layer's experts in the pinned store [256][stride], as the device sees it
    uint8_t* stage;              // staging memory [cap][stride]
    const uint8_t* order;        // pinned [n]: the experts that are not in the cache, those most likely needed first
    const unsigned* known;       // == epoch as soon as the routes of the layer are in pairs
    const int* pairs;            // [256] pairs of every expert
    unsigned long long* where;   // [256][3] addresses of the gate, up and down matrix: written for the n experts
    int* place;                  // [256] place in the staging memory, -1 for the rest of the n experts (they are read from the store)
    int* home;                   // the WGP of the running feed, -1: none
    unsigned long long stride;
    unsigned off[3], bytes;      // of the three matrices in an expert; bytes of all three together
    unsigned epoch;
    int n, cap;
};

// pf_gdn_scan: 128 workgroups do the work, one for each quarter of a value head. The others are there to take the place of those that start on the WGP of the feed
constexpr int kScanParts = 128, kScanBlocks = 160;

} // namespace maavo_pf
