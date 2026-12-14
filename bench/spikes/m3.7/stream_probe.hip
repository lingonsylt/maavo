// M3.7 spike: why do expert tiles stream at 200-300 GB/s? Memory-only microbenchmark, 60 workgroups x 256 threads (the persistent grid shape),
// one launch per "phase", every launch reads fresh (cold: >> 64 MB since the last read of the same bytes) data from a 3 GiB buffer.
// Patterns (all read the same number of bytes B = 4.3 MB per phase, which is the gate/up weight volume of one MoE layer at N = 1):
//   contig  : B contiguous bytes, workgroup w reads its 1/60 slice
//   chunks  : 16 chunks of 270 KB at "expert-like" scattered offsets (each chunk start 2-byte aligned like the IQ2_XXS rows), slices of the concatenation
//   rows    : the real gate/up row structure: rows of 528 B (8 blocks x 66 B), tile = 8 rows (one per wave), lanes read 8 B at offset 2 + 8*sub of a 66 B block
// Knob: D = independent 16-byte loads per thread in flight before the sum (1, 2, 4, 8, 16).
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <cstdint>
#define CHK(x) do { hipError_t e = (x); if (e != hipSuccess) { printf("hip error %s at %d\n", hipGetErrorString(e), __LINE__); exit(1); } } while (0)
typedef unsigned u32x4 __attribute__((ext_vector_type(4)));

__global__ void k_slice(const char* base, size_t slice_bytes, unsigned* out, int D) {
    // contiguous slice per workgroup, D x 16 B loads per thread per step, coalesced
    const char* p = base + (size_t)blockIdx.x * slice_bytes;
    unsigned acc = 0;
    const size_t step = (size_t)256 * 16 * D;
    for (size_t off = 0; off + step <= slice_bytes; off += step) {
        u32x4 v[16];
#pragma unroll
        for (int d = 0; d < 16; ++d) if (d < D) v[d] = *reinterpret_cast<const u32x4*>(p + off + ((size_t)d * 256 + threadIdx.x) * 16);
#pragma unroll
        for (int d = 0; d < 16; ++d) if (d < D) acc += v[d].x ^ v[d].y ^ v[d].z ^ v[d].w;
    }
    if (acc == 0x12345678u) out[0] = acc;
}
struct Chunks { const char* p[32]; int n; size_t bytes; };
__global__ void k_chunks(Chunks c, size_t total, unsigned* out, int D) {
    // workgroup w owns [w*total/60, (w+1)*total/60) of the concatenated chunk stream; thread loads 16 B at (stream offset), chunk lookup per load
    const size_t per = (total + 59) / 60;
    const size_t lo = (size_t)blockIdx.x * per, hi = min(total, lo + per);
    unsigned acc = 0;
    const size_t step = (size_t)256 * 16 * D;
    for (size_t off = lo; off < hi; off += step) {
        u32x4 v[16];
#pragma unroll
        for (int d = 0; d < 16; ++d) if (d < D) {
            size_t o = off + ((size_t)d * 256 + threadIdx.x) * 16;
            o = o < hi ? o : hi - 16;
            const size_t ci = o / c.bytes, co = o - ci * c.bytes;
            v[d] = *reinterpret_cast<const u32x4*>(c.p[ci] + (co & ~(size_t)15));
        }
#pragma unroll
        for (int d = 0; d < 16; ++d) if (d < D) acc += v[d].x ^ v[d].y ^ v[d].z ^ v[d].w;
    }
    if (acc == 0x12345678u) out[0] = acc;
}
// real gate/up structure: U experts x (gate, up) x 512 rows x 528 B; tile = 8 rows (wave = row), mats 2; lane reads aux (8 B at +2+8*sub) and d (2 B) per block;
// 32 lanes = 4 blocks x 8 subs, nit = 2 iterations (blocks 0..3 and 4..7). Depth CHU = tiles in flight per wave (1 = like gemv_pipe: one unit ahead).
template <int CHU>
__global__ void k_rows(Chunks c, int U, unsigned* out) {
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int bslot = lane >> 3, sub = lane & 7;
    const int ntile = U * 64;     // tpp = 64 tiles of 8 rows per expert
    unsigned acc = 0;
    for (int t0 = blockIdx.x; t0 < ntile; t0 += 60 * CHU) {
        unsigned a0[CHU][2][2], a1[CHU][2][2], dd[CHU][2][2];
#pragma unroll
        for (int q = 0; q < CHU; ++q) {
            const int t = t0 + q * 60;
            const int u = t < ntile ? t / 64 : 0, rt = t % 64;
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                const char* rp = c.p[u * 2 + m] + (size_t)(rt * 8 + wave) * 528;
#pragma unroll
                for (int it = 0; it < 2; ++it) {
                    const char* bp = rp + (size_t)(bslot + it * 4) * 66;
                    const unsigned* q8 = reinterpret_cast<const unsigned*>(bp + 2 + 8 * sub);   // misaligned by 2 B (dword-wise), as the real loads
                    typedef unsigned u32x2 __attribute__((ext_vector_type(2), aligned(1)));
                    typedef unsigned short u16u __attribute__((aligned(1)));
                    const u32x2 w = *reinterpret_cast<const u32x2*>(bp + 2 + 8 * sub);
                    (void)q8;
                    a0[q][m][it] = w.x; a1[q][m][it] = w.y;
                    dd[q][m][it] = *reinterpret_cast<const u16u*>(bp);
                }
            }
        }
#pragma unroll
        for (int q = 0; q < CHU; ++q)
#pragma unroll
            for (int m = 0; m < 2; ++m)
#pragma unroll
                for (int it = 0; it < 2; ++it) acc += (a0[q][m][it] ^ a1[q][m][it]) * (dd[q][m][it] | 1u);
    }
    if (acc == 0x12345678u) out[0] = acc;
}

int main(int argc, char** argv) {
    const size_t TOTAL = (size_t)3 << 30;
    char* buf; CHK(hipMalloc(&buf, TOTAL));
    CHK(hipMemset(buf, 0x5a, TOTAL));
    unsigned* out; CHK(hipMalloc(&out, 64));
    hipEvent_t e0, e1; CHK(hipEventCreate(&e0)); CHK(hipEventCreate(&e1));
    const size_t B = 16 * 270336;   // 16 chunks of 270336 B (512 rows x 528 B)
    const int REPS = 300;
    srand(1);
    auto run = [&](const char* name, auto&& launch) {
        // warm up
        for (int i = 0; i < 20; ++i) launch(i);
        CHK(hipDeviceSynchronize());
        CHK(hipEventRecord(e0));
        for (int i = 0; i < REPS; ++i) launch(i + 20);
        CHK(hipEventRecord(e1)); CHK(hipEventSynchronize(e1));
        float ms; CHK(hipEventElapsedTime(&ms, e0, e1));
        const double us = ms * 1000.0 / REPS;
        printf("%-34s %8.2f us per launch   %7.1f GB/s (of %.2f MB)\n", name, us, B / (us * 1e3), B / 1e6);
    };
    run("empty-ish (1 load/thread)", [&](int i) { k_slice<<<60, 256>>>(buf + (size_t)(i % 100) * (16 << 20), 4096, out, 1); });
    for (int D : {1, 2, 4, 8}) {
        char nm[64]; snprintf(nm, 64, "contig D=%d", D);
        const size_t slice = (B / 60 + 4095) & ~(size_t)4095;
        run(nm, [&](int i) { k_slice<<<60, 256>>>(buf + (size_t)(i % 40) * (64 << 20), slice, out, D); });
    }
    // chunk set generator: for phase i choose 16 random chunk starts among TOTAL/270336 slots, 2-byte aligned offsets
    std::vector<Chunks> sets(64);
    for (auto& s : sets) {
        s.n = 16; s.bytes = 270336;
        for (int k = 0; k < 16; ++k) { size_t slot = (size_t)rand() % (TOTAL / 4096 - 100); s.p[k] = buf + slot * 4096 + 2 * (k & 1); }
    }
    for (int D : {1, 2, 4, 8}) {
        char nm[64]; snprintf(nm, 64, "chunks (random starts) D=%d", D);
        run(nm, [&](int i) { Chunks c = sets[i % 64]; k_chunks<<<60, 256>>>(c, B, out, D); });
    }
    // rows: U = 8 experts, 16 chunks = 8 gate + 8 up
    run("rows (gate/up structure) CHU=1", [&](int i) { Chunks c = sets[i % 64]; k_rows<1><<<60, 256>>>(c, 8, out); });
    run("rows (gate/up structure) CHU=2", [&](int i) { Chunks c = sets[i % 64]; k_rows<2><<<60, 256>>>(c, 8, out); });
    run("rows (gate/up structure) CHU=3", [&](int i) { Chunks c = sets[i % 64]; k_rows<3><<<60, 256>>>(c, 8, out); });
    run("rows (gate/up structure) CHU=4", [&](int i) { Chunks c = sets[i % 64]; k_rows<4><<<60, 256>>>(c, 8, out); });
    return 0;
}
