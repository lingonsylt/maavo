// M3.9 exactness test of the WMMA tile (gemv_wmma.h) against the dot4 tile (gemv_v2.h, gemv_wg2): random weights and activations of every type,
// the outputs must be bit-identical. Build: see scripts/bench/m3_9_test.sh. Prints one line per (type, N, NMAT, cols).
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "kernels/hip/iq_lds_init.h"
#include "kernels/hip/gemv_wmma.h"

using namespace maavo_dev;

struct EpT {
    float* y; int ys, rows, ntok;
    template <int NM>
    __device__ __forceinline__ void store(int row, int n, const float (&v)[NM]) const {
        if (row < rows && n < ntok)
#pragma unroll
            for (int m = 0; m < NM; ++m) y[((size_t)m * 4 + n) * ys + row] = v[m];
    }
};

constexpr int kCols_ll(int) { return 0; }

template <class T, int N, int NMAT, int COLS>
__global__ __launch_bounds__(256) void k_old(const uint8_t* w0, const uint8_t* w1, const int8_t* xq, const XMeta* xm, float* y, int rows, int ntok) {
    __shared__ __attribute__((aligned(16))) char lds[T::LDS_BYTES > 0 ? T::LDS_BYTES : 16];
    if constexpr (T::LDS_BYTES > 0) { T::init_lds(lds); __syncthreads(); }
    constexpr int LL = wm_ll<T>(COLS);
    constexpr int RS = 32 >> LL;
    const uint8_t* wb[NMAT];
    wb[0] = w0;
    if constexpr (NMAT == 2) wb[1] = w1;
    const size_t rb = (size_t)(COLS / T::BE) * T::BB;
    EpT ep{y, rows, rows, ntok};
    const int rpt = 8 * RS;
    for (int t = blockIdx.x; t * rpt < rows; t += gridDim.x) {
        gemv_wg2<T, N, 1, NMAT>(wb, rb, xq, xm, COLS, ntok, rows, LL, t * rpt, lds, ep);
    }
}
template <class T, int N, int NMAT, int COLS>
__global__ __launch_bounds__(256) void k_new(const uint8_t* w0, const uint8_t* w1, const int8_t* xq, const XMeta* xm, float* y, int rows, int ntok) {
    __shared__ __attribute__((aligned(16))) char lds[T::LDS_BYTES > 0 ? T::LDS_BYTES : 16];
    if constexpr (T::LDS_BYTES > 0) { T::init_lds(lds); __syncthreads(); }
    const uint8_t* wb[NMAT];
    wb[0] = w0;
    if constexpr (NMAT == 2) wb[1] = w1;
    EpT ep{y, rows, rows, ntok};
    const int ngrp = (rows + 31) / 32;
    for (int g = blockIdx.x * 8 + (threadIdx.x >> 5); g < ngrp; g += gridDim.x * 8)
        wmma_rowgroup<T, N, NMAT, COLS>(wb, xq, xm, ntok, rows, g * 32, lds, ep);
}

static void fix_scales(std::vector<uint8_t>& w, size_t nblk, int bb, int kind) {
    // overwrite the f16 scale fields with small valid values (random f16 bit patterns can be inf / NaN)
    for (size_t b = 0; b < nblk; ++b) {
        uint8_t* p = w.data() + b * bb;
        auto put = [&](int off) { const uint16_t v = 0x2000 + (rand() & 0x3ff); memcpy(p + off, &v, 2); };
        switch (kind) {
            case 0: put(0); break;                    // q8_0, iq4_xs, iq3_xxs, iq3_s, iq2_xxs, iq2_xs, iq2_s: d at 0
            case 1: put(0); put(2); break;            // q4_k, q5_k
            case 2: put(208); break;                  // q6_k
        }
    }
}

template <class T, int N, int NMAT, int COLS>
static int run(const char* name, int kind) {
    const int rows = 200, ntok = N;
    constexpr size_t nblk_row = COLS / T::BE;
    const size_t rb = nblk_row * T::BB;
    std::vector<uint8_t> w[2];
    for (int m = 0; m < NMAT; ++m) {
        w[m].resize(rb * rows);
        for (auto& x : w[m]) x = (uint8_t)rand();
        fix_scales(w[m], nblk_row * rows, T::BB, kind);
    }
    std::vector<int8_t> xq((size_t)2 * N * COLS);
    for (auto& x : xq) x = (int8_t)(rand() % 255 - 127);
    std::vector<XMeta> xm((size_t)2 * N * (COLS / 32));
    for (auto& m : xm) { m.d = 0.001f + (rand() % 1000) * 1e-5f; m.s0 = (int16_t)(rand() % 600 - 300); m.s1 = (int16_t)(rand() % 600 - 300); }
    uint8_t *dw[2] = {nullptr, nullptr};
    for (int m = 0; m < NMAT; ++m) { hipMalloc(&dw[m], w[m].size()); hipMemcpy(dw[m], w[m].data(), w[m].size(), hipMemcpyHostToDevice); }
    int8_t* dx; XMeta* dm; float *y0, *y1;
    hipMalloc(&dx, xq.size()); hipMemcpy(dx, xq.data(), xq.size(), hipMemcpyHostToDevice);
    hipMalloc(&dm, xm.size() * 8); hipMemcpy(dm, xm.data(), xm.size() * 8, hipMemcpyHostToDevice);
    const size_t ysz = (size_t)2 * 4 * rows * sizeof(float);
    hipMalloc(&y0, ysz); hipMalloc(&y1, ysz);
    hipMemset(y0, 0, ysz); hipMemset(y1, 0, ysz);
    k_old<T, N, NMAT, COLS><<<7, 256>>>(dw[0], dw[1], dx, dm, y0, rows, ntok);
    k_new<T, N, NMAT, COLS><<<7, 256>>>(dw[0], dw[1], dx, dm, y1, rows, ntok);
    hipError_t e = hipDeviceSynchronize();
    if (e != hipSuccess) { printf("%s: hip error %s\n", name, hipGetErrorString(e)); return 1; }
    std::vector<float> a(ysz / 4), b(ysz / 4);
    hipMemcpy(a.data(), y0, ysz, hipMemcpyDeviceToHost); hipMemcpy(b.data(), y1, ysz, hipMemcpyDeviceToHost);
    int bad = 0, cnt = 0;
    for (int m = 0; m < NMAT; ++m) for (int n = 0; n < N; ++n) for (int r = 0; r < rows; ++r) {
        const size_t i = ((size_t)m * 4 + n) * rows + r;
        ++cnt;
        if (memcmp(&a[i], &b[i], 4) != 0) { if (bad < 3) printf("   %s mismatch m%d n%d row %d: old %.9g new %.9g\n", name, m, n, r, a[i], b[i]); ++bad; }
    }
    printf("%-9s N=%d NMAT=%d cols=%-5d: %d values, %d mismatches\n", name, N, NMAT, COLS, cnt, bad);
    for (int m = 0; m < NMAT; ++m) hipFree(dw[m]);
    hipFree(dx); hipFree(dm); hipFree(y0); hipFree(y1);
    return bad != 0;
}
template <class T, int NM, int COLS>
static int run_n(const char* name, int kind) { return run<T, 1, NM, COLS>(name, kind) + run<T, 2, NM, COLS>(name, kind) + run<T, 3, NM, COLS>(name, kind) + run<T, 4, NM, COLS>(name, kind); }

int main() {
    srand(12345);
    int bad = 0;
    bad += run_n<PolQ8_0, 1, 2048>("q8_0", 0);
    bad += run_n<PolQ4_K, 1, 2048>("q4_k", 1);
    bad += run_n<PolQ5_K, 1, 2048>("q5_k", 1);
    bad += run_n<PolQ6_K, 1, 2048>("q6_k", 2);
    bad += run_n<PolQ6_K, 1, 4096>("q6_k", 2);
    bad += run_n<PolIQ4_XS, 1, 2048>("iq4_xs", 0);
    bad += run_n<PolIQ2_XXS, 2, 2048>("iq2_xxs", 0);
    bad += run_n<PolIQ2_XS, 2, 2048>("iq2_xs", 0);
    bad += run_n<PolIQ2_S, 2, 2048>("iq2_s", 0);
    bad += run_n<PolQ4_K, 2, 2048>("q4_k", 1);
    bad += run_n<PolQ5_K, 2, 2048>("q5_k", 1);
    bad += run_n<PolIQ4_XS, 2, 2048>("iq4_xs", 0);
    bad += run_n<PolIQ2_XS, 1, 512>("iq2_xs", 0);
    bad += run_n<PolIQ2_S, 1, 512>("iq2_s", 0);
    bad += run_n<PolIQ3_XXS, 1, 512>("iq3_xxs", 0);
    bad += run_n<PolQ4_K, 1, 512>("q4_k", 1);
    bad += run_n<PolQ5_K, 1, 512>("q5_k", 1);
    printf("total mismatching (type, N) configs: %d\n", bad);
    return bad != 0;
}
