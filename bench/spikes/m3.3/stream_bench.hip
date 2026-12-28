// M3.3 spike: weight-streaming efficiency of GEMV phases inside a persistent grid (60 WGs x 256 threads, grid barrier
// between phases), one phase shape at a time, synthetic data (bandwidth does not depend on the bits; the IQ tables are
// filled with real values). Compares the M3.2 tile loop against variants.
// build: bench/spikes/m3.3/build.sh   run: stream_bench <shape> <variant> [nwg]
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "../../../src/kernels/hip/iq_lds_init.h"
#include "../../../src/kernels/hip/pk_quant.h"
#include "../../../src/models/qwen4/kernels/persistent_params.h"

using namespace maavo_dev;
using namespace maavo_pk;

#define HC(call)                                                                                    \
    do {                                                                                            \
        hipError_t e_ = (call);                                                                     \
        if (e_ != hipSuccess) {                                                                     \
            std::fprintf(stderr, "HIP error %s at %s:%d: %s\n", hipGetErrorString(e_), __FILE__, __LINE__, #call); \
            std::exit(2);                                                                           \
        }                                                                                           \
    } while (0)

#define AGENT __HIP_MEMORY_SCOPE_AGENT

struct BP {
    const uint8_t* w;
    size_t layer_stride;
    int nlayers, reps;
    int rows, cols;
    const int8_t* xq;
    const XMeta* xm;
    float* y;
    Ctl* ctl;
    int variant;
    unsigned long long* tsum;   // wg0 in-kernel time
    int abort_;
    int idle_us;
    int idle_mode;
};

struct SyncB {
    Ctl* c;
    unsigned target, G;
};
__shared__ int s_ok;
__device__ __forceinline__ void gsync(SyncB& S) {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    ++S.target;
    if (threadIdx.x == 0) {
        const unsigned old = __hip_atomic_fetch_add(&S.c->count, 1u, __ATOMIC_RELAXED, AGENT);
        if (old == S.G - 1) {
            __hip_atomic_store(&S.c->count, 0u, __ATOMIC_RELAXED, AGENT);
            __hip_atomic_store(&S.c->gen, S.target, __ATOMIC_RELEASE, AGENT);
        } else {
            while ((int)(__hip_atomic_load(&S.c->gen, __ATOMIC_RELAXED, AGENT) - S.target) < 0) {}
        }
    }
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
}

// dummy LDS to mimic the occupancy of the real kernel (31 KB)
__shared__ __attribute__((aligned(16))) char s_tab[8192];
__shared__ __attribute__((aligned(16))) char s_act[21504];

struct EpY {
    float* y;
    int rows;
    __device__ __forceinline__ void store(int row, int n, const float (&v)[1]) const {
        if (row < rows) y[row] = v[0];
    }
};

// ---- variant 0..: the M3.2 tile loop --------------------------------------------------------------
template <class P, int RPW>
__device__ __forceinline__ void phase_cur(const BP& p, const uint8_t* w, int rows, int cols) {
    const int ll = []() { return 0; }();
    (void)ll;
    const int lanes = (cols / P::BE) * P::LPB;
    const int lr = lanes >= 32 ? 5 : lanes >= 16 ? 4 : lanes >= 8 ? 3 : lanes >= 4 ? 2 : lanes >= 2 ? 1 : 0;
    const int rpt = 8 * (32 >> lr) * RPW;
    const int total = (rows + rpt - 1) / rpt;
    const size_t rb = (size_t)(cols / P::BE) * P::BB;
    const uint8_t* wb[1] = {w};
    EpY ep{p.y, rows};
    for (int tile = blockIdx.x; tile < total; tile += gridDim.x)
        gemv_wg<P, 1, RPW, 1, 1>(wb, rb, p.xq, p.xm, cols, 1, rows, lr, 2, tile * rpt, nullptr, ep);
}

// ---- pure streaming reference: coalesced 16 B per lane, U loads in flight ------------------------------
template <int U>
__device__ __forceinline__ void phase_stream(const BP& p, const uint8_t* w, size_t bytes) {
    const size_t n16 = bytes / 16;
    const size_t per_wg = (n16 + gridDim.x - 1) / gridDim.x;
    const size_t b0 = per_wg * blockIdx.x, b1 = min(b0 + per_wg, n16);
    const u32x4* q = reinterpret_cast<const u32x4*>(w);
    unsigned acc = 0;
    size_t i = b0 + threadIdx.x;
    for (; i + (U - 1) * 256 < b1; i += U * 256) {
        u32x4 a[U];
#pragma unroll
        for (int u = 0; u < U; ++u) a[u] = __builtin_nontemporal_load(q + i + u * 256);
#pragma unroll
        for (int u = 0; u < U; ++u) acc ^= a[u].x ^ a[u].y ^ a[u].z ^ a[u].w;
    }
    for (; i < b1; i += 256) {
        const u32x4 a = q[i];
        acc ^= a.x ^ a.y ^ a.z ^ a.w;
    }
    if (acc == 0x9e3779b9u) p.y[0] = (float)acc;
}

// variant 200: rotate through three distinct code versions of the same Q4_K GEMV (I-cache / L2 code-residency test)
__device__ __forceinline__ void phase_rot(const BP& p, const uint8_t* w, int l) {
    const int k = l % 3;
    if (k == 0) phase_cur<PolQ4_K, 1>(p, w, p.rows, p.cols);
    else if (k == 1) phase_cur<PolQ4_K, 2>(p, w, p.rows, p.cols);
    else phase_cur<PolQ4_K, 4>(p, w, p.rows, p.cols);
}
// variant 202: ten distinct code versions (all five dense types), same row/col count; reads at most rows*cols/256*210 bytes per phase
__device__ __forceinline__ void phase_rot10(const BP& p, const uint8_t* w, int l) {
    switch (l % 10) {
        case 0: phase_cur<PolQ4_K, 1>(p, w, p.rows, p.cols); break;
        case 1: phase_cur<PolQ4_K, 2>(p, w, p.rows, p.cols); break;
        case 2: phase_cur<PolQ5_K, 1>(p, w, p.rows, p.cols); break;
        case 3: phase_cur<PolQ5_K, 2>(p, w, p.rows, p.cols); break;
        case 4: phase_cur<PolQ6_K, 1>(p, w, p.rows, p.cols); break;
        case 5: phase_cur<PolQ6_K, 2>(p, w, p.rows, p.cols); break;
        case 6: phase_cur<PolQ8_0, 1>(p, w, p.rows, p.cols); break;
        case 7: phase_cur<PolQ8_0, 2>(p, w, p.rows, p.cols); break;
        case 8: phase_cur<PolIQ4_XS, 1>(p, w, p.rows, p.cols); break;
        default: phase_cur<PolIQ4_XS, 2>(p, w, p.rows, p.cols); break;
    }
}
__device__ __forceinline__ void spin_us(int us, int mode, const uint8_t* keep, size_t keep_bytes) {
    const unsigned long long t0 = wall_clock64();
    float x = threadIdx.x * 0.001f;
    unsigned acc = 0;
    size_t off = ((size_t)blockIdx.x * 256 + threadIdx.x) * 16;
    while (wall_clock64() - t0 < (unsigned long long)us * 100ull) {
        if (mode == 0) { __builtin_amdgcn_s_sleep(0); }
        else if (mode == 1) { for (int i = 0; i < 64; ++i) x = x * 1.0001f + 0.5f; }   // ALU busy
        else {   // ALU busy + keep-alive loads (one 16 B load per lane per ~64 fma)
            for (int i = 0; i < 64; ++i) x = x * 1.0001f + 0.5f;
            const u32x4 a = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(keep + off));
            acc ^= a.x ^ a.y ^ a.z ^ a.w;
            off += 60 * 256 * 16;
            if (off + 16 > keep_bytes) off = ((size_t)blockIdx.x * 256 + threadIdx.x) * 16;
        }
    }
    if (x == 1234.5f && acc == 77u) asm volatile("" ::: "memory");
}
template <int V>
__device__ __forceinline__ void run_phase(const BP& p, const uint8_t* w, int l = 0) {
    if constexpr (V == 200) phase_rot(p, w, l);
    else if constexpr (V == 202) phase_rot10(p, w, l);
    else if constexpr (V == 201) phase_cur<PolQ4_K, 2>(p, w, p.rows, p.cols);
    else if constexpr (V == 0) phase_cur<PolQ4_K, 2>(p, w, p.rows, p.cols);
    else if constexpr (V == 1) phase_cur<PolQ4_K, 1>(p, w, p.rows, p.cols);
    else if constexpr (V == 2) phase_cur<PolQ4_K, 4>(p, w, p.rows, p.cols);
    else if constexpr (V == 10) phase_cur<PolQ6_K, 2>(p, w, p.rows, p.cols);
    else if constexpr (V == 11) phase_cur<PolQ6_K, 1>(p, w, p.rows, p.cols);
    else if constexpr (V == 12) phase_cur<PolQ6_K, 4>(p, w, p.rows, p.cols);
    else if constexpr (V == 20) phase_cur<PolQ5_K, 2>(p, w, p.rows, p.cols);
    else if constexpr (V == 21) phase_cur<PolQ5_K, 1>(p, w, p.rows, p.cols);
    else if constexpr (V == 22) phase_cur<PolQ5_K, 4>(p, w, p.rows, p.cols);
    else if constexpr (V == 30) phase_cur<PolQ8_0, 1>(p, w, p.rows, p.cols);
    else if constexpr (V == 31) phase_cur<PolQ8_0, 2>(p, w, p.rows, p.cols);
    else if constexpr (V == 100) phase_stream<1>(p, w, (size_t)p.rows * p.cols);   // rows*cols = bytes here
    else if constexpr (V == 101) phase_stream<2>(p, w, (size_t)p.rows * p.cols);
    else if constexpr (V == 102) phase_stream<4>(p, w, (size_t)p.rows * p.cols);
    else if constexpr (V == 103) phase_stream<8>(p, w, (size_t)p.rows * p.cols);
    else if constexpr (V == 104) phase_stream<16>(p, w, (size_t)p.rows * p.cols);
}

template <int V>
__global__ __launch_bounds__(256) void bench_k(BP p) {
    SyncB S;
    S.c = p.ctl;
    S.G = gridDim.x;
    S.target = __hip_atomic_load(&p.ctl->gen, __ATOMIC_RELAXED, AGENT);
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    if (p.abort_ == 1) { s_act[threadIdx.x] = 1; s_tab[threadIdx.x] = 2; }   // keep the LDS arrays (occupancy mimic)
    const unsigned long long t0 = wall_clock64();
    unsigned long long gemv_clk = 0, gemv_ticks = 0, spin_ticks = 0, gsync2_ticks = 0;
    for (int r = 0; r < p.reps; ++r)
        for (int l = 0; l < p.nlayers; ++l) {
            if (p.abort_ == 2) asm volatile("s_icache_inv" ::: "memory");
            const unsigned long long ta = wall_clock64();
            const unsigned long long ca = __builtin_readcyclecounter();
            run_phase<V>(p, p.w + (size_t)l * p.layer_stride, l);
            gsync(S);
            gemv_ticks += wall_clock64() - ta;
            gemv_clk += __builtin_readcyclecounter() - ca;
            if (p.idle_us > 0) {
                const unsigned long long tb = wall_clock64();
                spin_us(p.idle_us, p.idle_mode, p.w, p.layer_stride * p.nlayers);
                const unsigned long long tc = wall_clock64();
                gsync(S);
                spin_ticks += tc - tb;
                gsync2_ticks += wall_clock64() - tc;
            }
        }
    if (blockIdx.x == 0 && threadIdx.x == 0) { *p.tsum = wall_clock64() - t0; p.tsum[1] = gemv_ticks; p.tsum[2] = spin_ticks; p.tsum[3] = gsync2_ticks; p.tsum[4] = gemv_clk; }
}

typedef void (*kfn)(BP);
static kfn pick(int v) {
    switch (v) {
#define K(n) case n: return bench_k<n>;
        K(0) K(1) K(2) K(10) K(11) K(12) K(20) K(21) K(22) K(30) K(31) K(200) K(201) K(202) K(100) K(101) K(102) K(103) K(104)
#undef K
    }
    return nullptr;
}

int main(int argc, char** argv) {
    if (argc < 4) { std::fprintf(stderr, "usage: %s rows cols variant [nwg] [layers] [reps] [bytes_per_row_x1000?]\n", argv[0]); return 1; }
    const int rows = atoi(argv[1]), cols = atoi(argv[2]), variant = atoi(argv[3]);
    const int nwg = argc > 4 ? atoi(argv[4]) : 60;
    int nlayers = argc > 5 ? atoi(argv[5]) : 30;
    const int reps = argc > 6 ? atoi(argv[6]) : 3;
    // bytes per phase
    size_t bytes;
    switch (variant / 10) {
        case 0: bytes = (size_t)rows * (cols / 256) * 144; break;   // Q4_K
        case 1: bytes = (size_t)rows * (cols / 256) * 210; break;   // Q6_K
        case 2: bytes = (size_t)rows * (cols / 256) * 176; break;   // Q5_K
        case 3: bytes = (size_t)rows * (cols / 32) * 34; break;     // Q8_0
        case 20: bytes = (size_t)rows * (cols / 256) * 144; break;  // rotation test (Q4_K)
        default: bytes = (size_t)rows * cols; break;                // stream
    }
    const size_t stride = (bytes + 4095) & ~(size_t)4095;
    size_t total = stride * nlayers;
    while (total > (size_t)6 << 30) { nlayers /= 2; total = stride * nlayers; }
    uint8_t* w;
    HC(hipMalloc(&w, total));
    std::vector<uint8_t> h(1 << 24);
    unsigned s = 12345;
    for (auto& b : h) { s = s * 1664525u + 1013904223u; b = (uint8_t)(s >> 24); }
    for (size_t o = 0; o < total; o += h.size()) HC(hipMemcpy(w + o, h.data(), std::min(h.size(), total - o), hipMemcpyHostToDevice));
    // x
    std::vector<int8_t> xq(2 * 16384);
    std::vector<XMeta> xm(2 * 512);
    for (auto& b : xq) { s = s * 1664525u + 1013904223u; b = (int8_t)(s >> 24); }
    for (auto& m : xm) { m.d = 0.01f; m.s0 = 3; m.s1 = -2; }
    int8_t* dxq; XMeta* dxm; float* dy; Ctl* ctl; unsigned long long* dt;
    HC(hipMalloc(&dxq, xq.size())); HC(hipMemcpy(dxq, xq.data(), xq.size(), hipMemcpyHostToDevice));
    HC(hipMalloc(&dxm, xm.size() * 8)); HC(hipMemcpy(dxm, xm.data(), xm.size() * 8, hipMemcpyHostToDevice));
    HC(hipMalloc(&dy, 1 << 20));
    HC(hipMalloc(&ctl, sizeof(Ctl))); HC(hipMemset(ctl, 0, sizeof(Ctl)));
    HC(hipMalloc(&dt, 64));
    BP p{};
    p.w = w; p.layer_stride = stride; p.nlayers = nlayers; p.reps = reps; p.rows = rows; p.cols = cols;
    p.xq = dxq; p.xm = dxm; p.y = dy; p.ctl = ctl; p.variant = variant; p.tsum = dt; p.abort_ = getenv("ICINV") ? 2 : 0; p.idle_us = getenv("IDLE") ? atoi(getenv("IDLE")) : 0; p.idle_mode = getenv("IDLEMODE") ? atoi(getenv("IDLEMODE")) : 0;
    kfn k = pick(variant);
    if (!k) { std::fprintf(stderr, "unknown variant %d\n", variant); return 1; }
    hipFuncAttributes fa;
    HC(hipFuncGetAttributes(&fa, (const void*)k));
    void* args[] = {&p};
    hipEvent_t e0, e1;
    HC(hipEventCreate(&e0)); HC(hipEventCreate(&e1));
    std::vector<double> ms;
    for (int it = 0; it < 7; ++it) {
        HC(hipEventRecord(e0));
        HC(hipLaunchCooperativeKernel((const void*)k, dim3(nwg), dim3(256), args, 0, 0));
        HC(hipEventRecord(e1));
        HC(hipEventSynchronize(e1));
        float m;
        HC(hipEventElapsedTime(&m, e0, e1));
        ms.push_back(m);
    }
    std::sort(ms.begin() + 1, ms.end());   // drop the first (warm-up) from the order statistics
    const double med = ms[1 + 3];
    const double best = ms[1];
    const double phases = (double)reps * nlayers * (p.idle_us > 0 ? 1.0 : 1.0);
    std::printf("shape %dx%d variant %d wg %d: bytes/phase %zu, %d layers x %d reps; median %.2f us/phase (%.1f GB/s = %.1f%% of 616), best %.2f us (%.1f GB/s); vgpr %d lds %zu scratch %zu\n",
                rows, cols, variant, nwg, bytes, nlayers, reps, med * 1000 / phases, bytes * phases / (med * 1e-3) / 1e9,
                100.0 * bytes * phases / (med * 1e-3) / 1e9 / 616.0, best * 1000 / phases, bytes * phases / (best * 1e-3) / 1e9,
                fa.numRegs, fa.sharedSizeBytes, fa.localSizeBytes);
    unsigned long long hv[5];
    HC(hipMemcpy(hv, dt, 40, hipMemcpyDeviceToHost));
    int wk = 0;
    HC(hipDeviceGetAttribute(&wk, hipDeviceAttributeWallClockRate, 0));
    std::printf("  WG0 in-kernel (last launch): gemv+barrier %.2f us/phase (wall clock %d kHz); spin %.2f us, second barrier %.2f us per phase; shader clock during gemv+barrier %.0f MHz\n", hv[1] * 1000.0 / wk / ((double)reps * nlayers), wk, hv[2] * 1000.0 / wk / ((double)reps * nlayers), hv[3] * 1000.0 / wk / ((double)reps * nlayers), hv[4] / (hv[1] / 100.0));
    return 0;
}
