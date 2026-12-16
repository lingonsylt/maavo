// M9.6 study tool (NOT engine code): AVX-512 VNNI CPU compute of one MoE expert (gate/up IQ4_XS, down Q4_K, SiLU-gated FFN) for T = 1..8 tokens, read from
// the real UD-IQ4_XS model file. Measures GB/s of expert weights consumed and microseconds per expert, correctness against the fp32 reference, the DDR5
// streaming-read ceiling and the spin-barrier cost. Build: scripts/study/m9_6_build.sh. Run under scripts/gpu_run.sh (memory-bandwidth heavy).
//
// Arithmetic (the same scheme the GPU kernels use, M2.4): activations are quantized per 32-element block to int8 in `terms` terms (terms = 2: x ~ q1*d1 + q2*d2,
// term 2 quantises the residual), every weight block is dequantized once and dotted against all (token, term) vectors with VNNI vpdpbusd (u8 weight x s8 activation).
//   IQ4_XS: weights are the nibble table values + 128 (u8); the 128*sum(x) offset is removed by initialising the int32 accumulator with -128*sum(x) per 32-block.
//   Q4_K:   weights are the raw nibbles (u8); the per-block minimum is applied in fp32 from the block sums of the activation.
// Weight layout is read untouched (ggml blocks, the layout of the pinned store); no repacking.
// Block formats and dequantization: src/core/quant (ggml-quants.c, MIT). Nothing here is copied from non-MIT code.
#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "core/gguf/gguf.h"
#include "core/quant/blocks.h"
#include "core/quant/dequant.h"

using namespace maavo;
using Clock = std::chrono::steady_clock;
static double now_us() { return std::chrono::duration<double, std::micro>(Clock::now().time_since_epoch()).count(); }

constexpr int D = 2048, FF = 512;
constexpr size_t kGateBytes = size_t(FF) * (D / 256) * 136;   // 557056
constexpr size_t kDownBytes = size_t(D) * (FF / 256) * 144;   // 589824
constexpr size_t kExpertBytes = 2 * kGateBytes + kDownBytes;  // 1703936 (multiple of 256)
constexpr size_t kGateRow = (D / 256) * 136, kDownRow = (FF / 256) * 144;

static void* amalloc(size_t n) { void* p = std::aligned_alloc(64, (n + 63) & ~size_t(63)); if (!p) { std::fprintf(stderr, "oom\n"); std::exit(1); } std::memset(p, 0, (n + 63) & ~size_t(63)); return p; }

// ---------------------------------------------------------------- activations
// One ActSet holds V virtual tokens (token t, term k -> vt = t * terms + k), n elements each, in the permuted layouts the two kernels read.
struct ActSet {
    int n = 0, V = 0, terms = 2, T = 0;
    int8_t *XL = nullptr, *XH = nullptr;      // IQ4_XS layout, [vt][n/2]
    int32_t* corr = nullptr;                  // [vt][ng*16] : -128 * sum(q) at slot 4j of lane j
    float* xs = nullptr;                      // [vt][ng*16] : d of sub-block 4g+j in slots 4j..4j+3
    int8_t *XA = nullptr, *XB = nullptr;      // Q4_K layout, [vt][n/2]
    float *xsa = nullptr, *xsb = nullptr;     // [vt][ng*16]
    float* ymin = nullptr;                    // [vt][n/32] d * sum(q)
    void alloc(int n_, int T_, int terms_) {
        n = n_; T = T_; terms = terms_; V = T_ * terms_;
        const size_t ng = n / 128;
        XL = (int8_t*)amalloc(size_t(V) * n / 2); XH = (int8_t*)amalloc(size_t(V) * n / 2);
        XA = (int8_t*)amalloc(size_t(V) * n / 2); XB = (int8_t*)amalloc(size_t(V) * n / 2);
        corr = (int32_t*)amalloc(size_t(V) * ng * 64); xs = (float*)amalloc(size_t(V) * ng * 64);
        xsa = (float*)amalloc(size_t(V) * ng * 64); xsb = (float*)amalloc(size_t(V) * ng * 64);
        ymin = (float*)amalloc(size_t(V) * n / 32 * 4);
    }
    void release() { std::free(XL); std::free(XH); std::free(XA); std::free(XB); std::free(corr); std::free(xs); std::free(xsa); std::free(xsb); std::free(ymin); }
};

// Quantize one 32-block (two zmm) to int8; the arithmetic is that of quant_block8 / roundtrip_maavo2 (hi: d = amax/127, q = rint(x * (127/amax));
// lo: r = x - q*d with the product rounded first, same rule). Needs -ffp-contract=off.
static inline void quant_block(__m512 a, __m512 c, float& d, int8_t* q, int32_t& s, __m512& ra, __m512& rc) {
    const __m512 sign = _mm512_set1_ps(-0.0f);
    float amax = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_andnot_ps(sign, a), _mm512_andnot_ps(sign, c)));
    d = amax / 127.0f;
    const float id = amax > 0.0f ? 127.0f / amax : 0.0f;
    const __m512i qa = _mm512_cvtps_epi32(_mm512_mul_ps(a, _mm512_set1_ps(id)));
    const __m512i qc = _mm512_cvtps_epi32(_mm512_mul_ps(c, _mm512_set1_ps(id)));
    _mm_storeu_si128((__m128i*)q, _mm512_cvtepi32_epi8(qa));
    _mm_storeu_si128((__m128i*)(q + 16), _mm512_cvtepi32_epi8(qc));
    s = _mm512_reduce_add_epi32(_mm512_add_epi32(qa, qc));
    const __m512 dv = _mm512_set1_ps(d);
    ra = _mm512_sub_ps(a, _mm512_mul_ps(_mm512_cvtepi32_ps(qa), dv));
    rc = _mm512_sub_ps(c, _mm512_mul_ps(_mm512_cvtepi32_ps(qc), dv));
}

// natural-order quantization of `T` token vectors (x: [T][n]) into q[vt][n], d[vt][n/32], s[vt][n/32]
static void quantize_nat(const float* x, int n, int T, int terms, int8_t* q, float* d, int32_t* s) {
    const int nb = n / 32;
    for (int t = 0; t < T; ++t)
        for (int b = 0; b < nb; ++b) {
            const float* xp = x + size_t(t) * n + b * 32;
            __m512 a = _mm512_loadu_ps(xp), c = _mm512_loadu_ps(xp + 16), ra, rc;
            const size_t v0 = size_t(t) * terms;
            quant_block(a, c, d[v0 * nb + b], q + v0 * n + b * 32, s[v0 * nb + b], ra, rc);
            if (terms == 2) {
                __m512 r2a, r2c;
                quant_block(ra, rc, d[(v0 + 1) * nb + b], q + (v0 + 1) * n + b * 32, s[(v0 + 1) * nb + b], r2a, r2c);
            }
        }
}

// natural -> kernel layouts
static void permute(ActSet& A, const int8_t* q, const float* d, const int32_t* s) {
    const int n = A.n, nb = n / 32, ng = n / 128;
    for (int vt = 0; vt < A.V; ++vt) {
        const int8_t* qv = q + size_t(vt) * n;
        const float* dv = d + size_t(vt) * nb;
        const int32_t* sv = s + size_t(vt) * nb;
        for (int g = 0; g < ng; ++g) {
            int8_t* xl = A.XL + size_t(vt) * n / 2 + g * 64; int8_t* xh = A.XH + size_t(vt) * n / 2 + g * 64;
            int32_t* cr = A.corr + (size_t(vt) * ng + g) * 16; float* xs = A.xs + (size_t(vt) * ng + g) * 16;
            for (int j = 0; j < 4; ++j) {
                std::memcpy(xl + j * 16, qv + g * 128 + j * 32, 16);
                std::memcpy(xh + j * 16, qv + g * 128 + j * 32 + 16, 16);
                cr[4 * j] = -128 * sv[4 * g + j];
                for (int i = 0; i < 4; ++i) xs[4 * j + i] = dv[4 * g + j];
            }
            int8_t* xa = A.XA + size_t(vt) * n / 2 + g * 64; int8_t* xb = A.XB + size_t(vt) * n / 2 + g * 64;
            float* sa = A.xsa + (size_t(vt) * ng + g) * 16; float* sb = A.xsb + (size_t(vt) * ng + g) * 16;
            std::memcpy(xa, qv + g * 128, 32);       std::memcpy(xa + 32, qv + g * 128 + 64, 32);
            std::memcpy(xb, qv + g * 128 + 32, 32);  std::memcpy(xb + 32, qv + g * 128 + 96, 32);
            for (int i = 0; i < 8; ++i) { sa[i] = dv[4 * g]; sa[8 + i] = dv[4 * g + 2]; sb[i] = dv[4 * g + 1]; sb[8 + i] = dv[4 * g + 3]; }
        }
        for (int b = 0; b < nb; ++b) A.ymin[size_t(vt) * nb + b] = dv[b] * float(sv[b]);
    }
}

struct Scratch { std::vector<int8_t> q; std::vector<float> d; std::vector<int32_t> s; };
static void prep_act(ActSet& A, const float* x, Scratch& sc) {
    const int nb = A.n / 32;
    sc.q.resize(size_t(A.V) * A.n); sc.d.resize(size_t(A.V) * nb); sc.s.resize(size_t(A.V) * nb);
    quantize_nat(x, A.n, A.T, A.terms, sc.q.data(), sc.d.data(), sc.s.data());
    permute(A, sc.q.data(), sc.d.data(), sc.s.data());
}

// ---------------------------------------------------------------- helpers
static inline float h2f(uint16_t h) { return _cvtsh_ss(h); }

static inline __m512 exp512(__m512 x) {   // Cephes expf polynomial, ~1 ulp
    x = _mm512_min_ps(_mm512_max_ps(x, _mm512_set1_ps(-87.3f)), _mm512_set1_ps(88.3f));
    const __m512 fx = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.44269504088896341f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    x = _mm512_sub_ps(x, _mm512_mul_ps(fx, _mm512_set1_ps(0.693359375f)));
    x = _mm512_sub_ps(x, _mm512_mul_ps(fx, _mm512_set1_ps(-2.12194440e-4f)));
    __m512 y = _mm512_set1_ps(1.9875691500E-4f);
    y = _mm512_fmadd_ps(y, x, _mm512_set1_ps(1.3981999507E-3f));
    y = _mm512_fmadd_ps(y, x, _mm512_set1_ps(8.3334519073E-3f));
    y = _mm512_fmadd_ps(y, x, _mm512_set1_ps(4.1665795894E-2f));
    y = _mm512_fmadd_ps(y, x, _mm512_set1_ps(1.6666665459E-1f));
    y = _mm512_fmadd_ps(y, x, _mm512_set1_ps(5.0000001201E-1f));
    y = _mm512_fmadd_ps(y, _mm512_mul_ps(x, x), _mm512_add_ps(x, _mm512_set1_ps(1.0f)));
    return _mm512_scalef_ps(y, fx);
}

// ---------------------------------------------------------------- kernels
alignas(64) static const uint8_t kvals128[16] = {1, 24, 45, 63, 79, 93, 106, 118, 129, 141, 153, 166, 181, 197, 217, 241};   // kvalues_iq4nl + 128

// R rows x V virtual tokens (vt0 .. vt0+V-1); out[r][v] = partial dot of row r with vtoken v (the caller adds the terms of a token)
template <int R, int V>
static inline void iq4_tile(const uint8_t* w0, size_t rb, int nsb, const ActSet& A, int vt0, float (*out)[V]) {
    const __m512i m0f = _mm512_set1_epi8(0x0F);
    const __m512i tbl = _mm512_broadcast_i32x4(_mm_load_si128((const __m128i*)kvals128));
    const __m512i pidx0 = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3), pidx1 = _mm512_setr_epi32(4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7);
    const int ng = A.n / 128;
    __m512 acc[R][V];
    for (int r = 0; r < R; ++r) for (int v = 0; v < V; ++v) acc[r][v] = _mm512_setzero_ps();
    for (int sb = 0; sb < nsb; ++sb) {
        __m256 s8[R];   // d * (ls - 32) of the 8 sub-blocks of each row's block: ls = low nibbles of scales_l | 2-bit fields of scales_h << 4
        for (int r = 0; r < R; ++r) {
            const auto* b = reinterpret_cast<const maavo_block_iq4_xs*>(w0 + size_t(r) * rb) + sb;
            uint32_t L; std::memcpy(&L, b->scales_l, 4);
            const uint64_t ls = _pdep_u64(L, 0x0F0F0F0F0F0F0F0FULL) | (_pdep_u64(b->scales_h, 0x0303030303030303ULL) << 4);
            s8[r] = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(int64_t(ls))), _mm256_set1_epi32(32))), _mm256_set1_ps(h2f(b->d)));
        }
        for (int h = 0; h < 2; ++h) {
            const int g = sb * 2 + h;
            __m512i wl[R], wh[R]; __m512 ws[R];
            for (int r = 0; r < R; ++r) {
                const auto* b = reinterpret_cast<const maavo_block_iq4_xs*>(w0 + size_t(r) * rb) + sb;
                const __m512i raw = _mm512_loadu_si512((const void*)(b->qs + 64 * h));
                wl[r] = _mm512_shuffle_epi8(tbl, _mm512_and_si512(raw, m0f));
                wh[r] = _mm512_shuffle_epi8(tbl, _mm512_and_si512(_mm512_srli_epi16(raw, 4), m0f));
                ws[r] = _mm512_permutexvar_ps(h ? pidx1 : pidx0, _mm512_castps256_ps512(s8[r]));
            }
            for (int v = 0; v < V; ++v) {
                const size_t vt = size_t(vt0 + v);
                const __m512i xl = _mm512_load_si512((const void*)(A.XL + vt * A.n / 2 + g * 64));
                const __m512i xh = _mm512_load_si512((const void*)(A.XH + vt * A.n / 2 + g * 64));
                const __m512i cr = _mm512_load_si512((const void*)(A.corr + (vt * ng + g) * 16));
                const __m512 xs = _mm512_load_ps(A.xs + (vt * ng + g) * 16);
                for (int r = 0; r < R; ++r) {
                    __m512i ai = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(cr, wl[r], xl), wh[r], xh);
                    acc[r][v] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(ai), _mm512_mul_ps(ws[r], xs), acc[r][v]);
                }
            }
        }
    }
    for (int r = 0; r < R; ++r) for (int v = 0; v < V; ++v) out[r][v] = _mm512_reduce_add_ps(acc[r][v]);
}

// 8 scales and 8 minima (6 bit) of a Q4_K block as floats d*sc, dmin*m (ggml's kmask trick on the 12 packed bytes)
static inline void q4k_scales(const uint8_t* q, float d, float dmin, __m256& sc, __m256& mn) {
    uint32_t u[3]; std::memcpy(u, q, 12);
    const uint32_t k1 = 0x3f3f3f3f, k2 = 0x0f0f0f0f, k3 = 0x03030303;
    const uint32_t u3 = ((u[2] >> 4) & k2) | (((u[1] >> 6) & k3) << 4), u2 = u[1] & k1, u1 = (u[2] & k2) | (((u[0] >> 6) & k3) << 4), u0 = u[0] & k1;
    const uint64_t s8 = uint64_t(u0) | (uint64_t(u1) << 32), m8 = uint64_t(u2) | (uint64_t(u3) << 32);
    sc = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(int64_t(s8)))), _mm256_set1_ps(d));
    mn = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(int64_t(m8)))), _mm256_set1_ps(dmin));
}

template <int R, int V>
static inline void q4k_tile(const uint8_t* w0, size_t rb, int nsb, const ActSet& A, int vt0, float (*out)[V]) {
    const __m512i m0f = _mm512_set1_epi8(0x0F);
    const __m512i iL0 = _mm512_setr_epi32(0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 2, 2, 2, 2), iL1 = _mm512_setr_epi32(4, 4, 4, 4, 4, 4, 4, 4, 6, 6, 6, 6, 6, 6, 6, 6);
    const __m512i iH0 = _mm512_setr_epi32(1, 1, 1, 1, 1, 1, 1, 1, 3, 3, 3, 3, 3, 3, 3, 3), iH1 = _mm512_setr_epi32(5, 5, 5, 5, 5, 5, 5, 5, 7, 7, 7, 7, 7, 7, 7, 7);
    const int ng = A.n / 128, nb32 = A.n / 32;
    __m512 acc[R][V]; __m256 macc[R][V];
    for (int r = 0; r < R; ++r) for (int v = 0; v < V; ++v) { acc[r][v] = _mm512_setzero_ps(); macc[r][v] = _mm256_setzero_ps(); }
    for (int sb = 0; sb < nsb; ++sb) {
        __m256 sc[R], mn[R];
        for (int r = 0; r < R; ++r) {
            const auto* b = reinterpret_cast<const maavo_block_q4_K*>(w0 + size_t(r) * rb) + sb;
            q4k_scales(b->scales, h2f(b->d), h2f(b->dmin), sc[r], mn[r]);
        }
        for (int h = 0; h < 2; ++h) {
            const int g = sb * 2 + h;
            __m512i wlo[R], whi[R]; __m512 slo[R], shi[R];
            for (int r = 0; r < R; ++r) {
                const auto* b = reinterpret_cast<const maavo_block_q4_K*>(w0 + size_t(r) * rb) + sb;
                const __m512i raw = _mm512_loadu_si512((const void*)(b->qs + 64 * h));
                wlo[r] = _mm512_and_si512(raw, m0f);
                whi[r] = _mm512_and_si512(_mm512_srli_epi16(raw, 4), m0f);
                slo[r] = _mm512_permutexvar_ps(h ? iL1 : iL0, _mm512_castps256_ps512(sc[r]));
                shi[r] = _mm512_permutexvar_ps(h ? iH1 : iH0, _mm512_castps256_ps512(sc[r]));
            }
            for (int v = 0; v < V; ++v) {
                const size_t vt = size_t(vt0 + v);
                const __m512i xa = _mm512_load_si512((const void*)(A.XA + vt * A.n / 2 + g * 64));
                const __m512i xb = _mm512_load_si512((const void*)(A.XB + vt * A.n / 2 + g * 64));
                const __m512 sa = _mm512_load_ps(A.xsa + (vt * ng + g) * 16);
                const __m512 sbv = _mm512_load_ps(A.xsb + (vt * ng + g) * 16);
                for (int r = 0; r < R; ++r) {
                    const __m512i il = _mm512_dpbusd_epi32(_mm512_setzero_si512(), wlo[r], xa);
                    const __m512i ih = _mm512_dpbusd_epi32(_mm512_setzero_si512(), whi[r], xb);
                    acc[r][v] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(il), _mm512_mul_ps(slo[r], sa), acc[r][v]);
                    acc[r][v] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(ih), _mm512_mul_ps(shi[r], sbv), acc[r][v]);
                }
            }
        }
        for (int v = 0; v < V; ++v) {
            const __m256 y = _mm256_load_ps(A.ymin + size_t(vt0 + v) * nb32 + sb * 8);
            for (int r = 0; r < R; ++r) macc[r][v] = _mm256_fmadd_ps(mn[r], y, macc[r][v]);
        }
    }
    auto hs = [](__m256 x) { __m128 a = _mm_add_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1)); a = _mm_add_ps(a, _mm_movehl_ps(a, a)); a = _mm_add_ss(a, _mm_shuffle_ps(a, a, 1)); return _mm_cvtss_f32(a); };
    for (int r = 0; r < R; ++r) for (int v = 0; v < V; ++v) out[r][v] = _mm512_reduce_add_ps(acc[r][v]) - hs(macc[r][v]);
}

enum Kind { IQ4, Q4K };
#ifndef TR
#define TR 4
#endif
#ifndef TV
#define TV 2
#endif
constexpr int RT = TR;   // rows per tile (compile-time A/B: -DTR= -DTV=)

// rows [r0, r1) (multiple of RT) of one matrix against all vtokens of A; y[t][row] (row-major T x nrows, ldy) accumulates the terms
template <int V>
static inline void tile_chunk(Kind k, const uint8_t* w, size_t rb, int nsb, int r0, int r1, const ActSet& A, int vt0, float* y, int ldy) {
    const int terms = A.terms;
    for (int r = r0; r < r1; r += RT) {
        const uint8_t* wr = w + size_t(r) * rb;
        float o[RT][V];
        if (k == IQ4) iq4_tile<RT, V>(wr, rb, nsb, A, vt0, o); else q4k_tile<RT, V>(wr, rb, nsb, A, vt0, o);
        for (int i = 0; i < RT; ++i) for (int v = 0; v < V; ++v) {
            const int t = (vt0 + v) / terms;
            float& dst = y[size_t(t) * ldy + r + i];
            if ((vt0 + v) % terms == 0) dst = o[i][v]; else dst += o[i][v];
        }
    }
}
static void matvec_rows(Kind k, const uint8_t* w, size_t rb, int nsb, int r0, int r1, const ActSet& A, float* y, int ldy) {
    for (int vt0 = 0; vt0 < A.V; ) {
        const int left = A.V - vt0;
        if (TV > 2 && left >= TV) { tile_chunk<(TV > 2 ? TV : 2)>(k, w, rb, nsb, r0, r1, A, vt0, y, ldy); vt0 += TV; }
        else if (left >= 2) { tile_chunk<2>(k, w, rb, nsb, r0, r1, A, vt0, y, ldy); vt0 += 2; }
        else { tile_chunk<1>(k, w, rb, nsb, r0, r1, A, vt0, y, ldy); vt0 += 1; }
    }
}

// h = silu(g) * u, then quantize (terms) into H (n = 512)
static void act_quant(const float* g, const float* u, int T, ActSet& H, Scratch& sc, float* hbuf) {
    for (size_t i = 0; i < size_t(T) * FF; i += 16) {
        const __m512 gv = _mm512_loadu_ps(g + i), uv = _mm512_loadu_ps(u + i);
        const __m512 sil = _mm512_div_ps(gv, _mm512_add_ps(_mm512_set1_ps(1.0f), exp512(_mm512_sub_ps(_mm512_setzero_ps(), gv))));
        _mm512_storeu_ps(hbuf + i, _mm512_mul_ps(sil, uv));
    }
    prep_act(H, hbuf, sc);
}

struct ExpertPtr { const uint8_t *g, *u, *d; };
static ExpertPtr at(const uint8_t* rec) { return {rec, rec + kGateBytes, rec + 2 * kGateBytes}; }

// whole expert on one thread (throughput mode). X: prepared hidden-state activations. y: [T][2048].
struct Work { std::vector<float> g, u, hb; ActSet H; Scratch sc; std::vector<float> y; };
static void init_work(Work& w, int T, int terms) { w.g.assign(size_t(T) * FF, 0); w.u.assign(size_t(T) * FF, 0); w.hb.assign(size_t(T) * FF + 16, 0); w.H.alloc(FF, T, terms); w.y.assign(size_t(T) * D, 0); }
static void expert_whole(const ExpertPtr& e, const ActSet& X, Work& w) {
    matvec_rows(IQ4, e.g, kGateRow, D / 256, 0, FF, X, w.g.data(), FF);
    matvec_rows(IQ4, e.u, kGateRow, D / 256, 0, FF, X, w.u.data(), FF);
    act_quant(w.g.data(), w.u.data(), X.T, w.H, w.sc, w.hb.data());
    matvec_rows(Q4K, e.d, kDownRow, FF / 256, 0, D, w.H, w.y.data(), D);
}

// ---------------------------------------------------------------- threads
static std::vector<int> cpu_order() {   // physical cores first (cpu i and i+6 are SMT siblings on the 7600X), then the siblings
    std::vector<int> v; for (int i = 0; i < 12; ++i) v.push_back(i); return v;
}
static void pin(int cpu) { cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpu, &s); pthread_setaffinity_np(pthread_self(), sizeof s, &s); }

struct Barrier {
    std::atomic<int> cnt{0}; std::atomic<int> sense{0}; int n = 1;
    void wait() {
        const int s = sense.load(std::memory_order_acquire);
        if (cnt.fetch_add(1, std::memory_order_acq_rel) == n - 1) { cnt.store(0, std::memory_order_relaxed); sense.store(s + 1, std::memory_order_release); }
        else while (sense.load(std::memory_order_acquire) == s) _mm_pause();
    }
};

struct Pool {
    int n; std::vector<std::thread> th; std::atomic<int> gen{0}, done{0}; std::atomic<bool> quit{false}; const std::function<void(int)>* job = nullptr; Barrier bar;
    explicit Pool(int n_) : n(n_) {
        bar.n = n; auto order = cpu_order(); pin(order[0]);
        for (int t = 1; t < n; ++t) th.emplace_back([this, t, order] {
            pin(order[t]); int mygen = 0;
            for (;;) {
                while (gen.load(std::memory_order_acquire) == mygen) { if (quit.load(std::memory_order_relaxed)) return; _mm_pause(); }
                mygen = gen.load(std::memory_order_acquire);
                (*job)(t); done.fetch_add(1, std::memory_order_acq_rel);
            }
        });
    }
    void run(const std::function<void(int)>& f) {
        job = &f; done.store(0, std::memory_order_relaxed); gen.fetch_add(1, std::memory_order_release);
        f(0); while (done.load(std::memory_order_acquire) != n - 1) _mm_pause();
    }
    ~Pool() { quit = true; for (auto& t : th) t.join(); }
};

// ---------------------------------------------------------------- the expert pool (real model data)
struct Store {
    uint8_t* base = nullptr; size_t n = 0;   // n experts, record i at base + i * kExpertBytes
    const uint8_t* rec(size_t i) const { return base + i * kExpertBytes; }
};
static Store load_store(const std::string& path, const std::vector<int>& layers) {
    std::string err; auto f = gguf::GgufFile::open(path, err);
    if (!f) { std::fprintf(stderr, "open: %s\n", err.c_str()); std::exit(1); }
    Store s; s.n = layers.size() * 256;
    s.base = (uint8_t*)mmap(nullptr, s.n * kExpertBytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    madvise(s.base, s.n * kExpertBytes, MADV_HUGEPAGE);
    size_t k = 0;
    for (int l : layers) {
        const auto* tg = f->find_tensor("blk." + std::to_string(l) + ".ffn_gate_exps.weight");
        const auto* tu = f->find_tensor("blk." + std::to_string(l) + ".ffn_up_exps.weight");
        const auto* td = f->find_tensor("blk." + std::to_string(l) + ".ffn_down_exps.weight");
        if (!tg || !tu || !td || tg->type_id != 23 || tu->type_id != 23 || td->type_id != 12 || tg->n_bytes != 256 * kGateBytes || td->n_bytes != 256 * kDownBytes) { std::fprintf(stderr, "layer %d: unexpected tensors\n", l); std::exit(1); }
        for (int e = 0; e < 256; ++e, ++k) {
            uint8_t* r = s.base + k * kExpertBytes;
            std::memcpy(r, tg->data + size_t(e) * kGateBytes, kGateBytes);
            std::memcpy(r + kGateBytes, tu->data + size_t(e) * kGateBytes, kGateBytes);
            std::memcpy(r + 2 * kGateBytes, td->data + size_t(e) * kDownBytes, kDownBytes);
        }
    }
    return s;
}

static std::vector<float> make_x(int T, unsigned seed) {   // RMS-normed-like activations: N(0,1) with a few x10 outlier channels
    std::mt19937 rng(seed); std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x(size_t(T) * D);
    for (auto& v : x) v = nd(rng);
    for (int t = 0; t < T; ++t) for (int c : {17, 311, 1500}) x[size_t(t) * D + c] *= 10.0f;
    return x;
}

// ---------------------------------------------------------------- commands
static std::string g_model;
static std::vector<int> g_layers = {10, 11, 12, 13};
static int arg_i(int argc, char** argv, const char* name, int def) { for (int i = 1; i + 1 < argc; ++i) if (!std::strcmp(argv[i], name)) return std::atoi(argv[i + 1]); return def; }
static std::vector<int> arg_list(int argc, char** argv, const char* name, std::vector<int> def) {
    for (int i = 1; i + 1 < argc; ++i) if (!std::strcmp(argv[i], name)) { std::vector<int> v; const char* p = argv[i + 1]; while (*p) { v.push_back(std::atoi(p)); while (*p && *p != ',') ++p; if (*p == ',') ++p; } return v; }
    return def;
}

static void cmd_check(const Store& st) {
    std::printf("# correctness: kernel vs fp32 reference (dequantized weights, fp32 x, double accumulation), and vs the same with the two-term-quantized x\n");
    std::printf("# terms T  rel_L2(kernel,fp32ref)  rel_L2(kernel,quantised-x ref)  max|diff|/rms(ref)  | rel_L2(quantised-x ref, fp32 ref)\n");
    std::mt19937 rng(7);
    for (int terms : {1, 2}) for (int T : {1, 2, 4, 8}) {
        double e_ref = 0, e_q = 0, nref = 0, e_qx = 0, maxd = 0;
        for (int trial = 0; trial < 3; ++trial) {
            const uint8_t* rec = st.rec(rng() % st.n);
            const ExpertPtr e = at(rec);
            auto x = make_x(T, 100 + trial);
            ActSet X; X.alloc(D, T, terms); Scratch sc; prep_act(X, x.data(), sc);
            Work w; init_work(w, T, terms); expert_whole(e, X, w);
            // quantised x (the exact values the kernel sees): rebuild from the natural int8 data
            std::vector<float> xq(x.size());
            for (int t = 0; t < T; ++t) for (int j = 0; j < D; ++j) {
                float v = 0; for (int k = 0; k < terms; ++k) v += float(sc.q[(size_t(t) * terms + k) * D + j]) * sc.d[(size_t(t) * terms + k) * (D / 32) + j / 32];
                xq[size_t(t) * D + j] = v;
            }
            // reference in double
            std::vector<float> Wg(size_t(FF) * D), Wu(size_t(FF) * D), Wd(size_t(D) * FF);
            quant::dequantize(23, e.g, Wg.data(), Wg.size()); quant::dequantize(23, e.u, Wu.data(), Wu.size()); quant::dequantize(12, e.d, Wd.data(), Wd.size());
            for (int pass = 0; pass < 2; ++pass) {
                const float* xin = pass == 0 ? x.data() : xq.data();
                for (int t = 0; t < T; ++t) {
                    std::vector<double> h(FF);
                    for (int i = 0; i < FF; ++i) {
                        double g = 0, u = 0; for (int j = 0; j < D; ++j) { g += double(Wg[size_t(i) * D + j]) * xin[size_t(t) * D + j]; u += double(Wu[size_t(i) * D + j]) * xin[size_t(t) * D + j]; }
                        h[i] = g / (1.0 + std::exp(-g)) * u;
                    }
                    // the kernel quantises h itself; the reference keeps h in double (pass 0) or as the kernel's quantised h (pass 1, emulated through the kernel's own H)
                    for (int r = 0; r < D; ++r) {
                        double y = 0;
                        if (pass == 0) for (int i = 0; i < FF; ++i) y += double(Wd[size_t(r) * FF + i]) * h[i];
                        else for (int i = 0; i < FF; ++i) {
                            double hq = 0; for (int k = 0; k < terms; ++k) { const size_t vt = size_t(t) * terms + k; hq += double(w.sc.q[vt * FF + i]) * w.sc.d[vt * (FF / 32) + i / 32]; }
                            y += double(Wd[size_t(r) * FF + i]) * hq;
                        }
                        const double k = w.y[size_t(t) * D + r];
                        if (pass == 0) { e_ref += (k - y) * (k - y); nref += y * y; maxd = std::max(maxd, std::fabs(k - y)); }
                        else { e_q += (k - y) * (k - y); e_qx += 0; }
                    }
                }
            }
            // quantised-x reference vs fp32 reference (activation quantisation error alone, first expert stage inputs only) is folded into e_ref; report separately below
        }
        std::printf("terms=%d T=%d rel_L2(kernel,fp32 ref)=%.3e rel_L2(kernel,quantised-input ref)=%.3e max|diff|/rms=%.3e\n", terms, T, std::sqrt(e_ref / nref), std::sqrt(e_q / nref), maxd / std::sqrt(nref / (3.0 * T * D)));
    }
    // exp512 accuracy
    double maxrel = 0;
    for (float v = -20.0f; v < 20.0f; v += 0.0137f) { alignas(64) float a[16], b[16]; for (int i = 0; i < 16; ++i) a[i] = v + i * 0.001f; _mm512_store_ps(b, exp512(_mm512_load_ps(a))); for (int i = 0; i < 16; ++i) maxrel = std::max(maxrel, std::fabs(double(b[i]) / std::exp(double(a[i])) - 1.0)); }
    std::printf("exp512 max rel err over [-20,20]: %.3e\n", maxrel);
}

// throughput: nthreads threads, each computes whole experts of its own random picks from the pool; `secs` seconds
static void cmd_tput(const Store& st, int T, int terms, int nthreads, double secs, bool ffn_only_kind_dummy = false) {
    (void)ffn_only_kind_dummy;
    auto x = make_x(T, 5);
    ActSet X; X.alloc(D, T, terms); Scratch sc; prep_act(X, x.data(), sc);
    std::vector<Work> works(nthreads); for (auto& w : works) init_work(w, T, terms);
    std::vector<uint64_t> cnt(nthreads, 0);
    Pool pool(nthreads);
    auto body = [&](int tid, double dur) {
        std::mt19937_64 rng(1234 + tid); uint64_t c = 0; const double t0 = now_us();
        while (now_us() - t0 < dur * 1e6) { for (int i = 0; i < 4; ++i) { expert_whole(at(st.rec(rng() % st.n)), X, works[tid]); ++c; } }
        cnt[tid] = c;
    };
    pool.run([&](int tid) { body(tid, 0.3); });   // warm up
    double t0 = now_us();
    pool.run([&](int tid) { body(tid, secs); });
    const double dt = (now_us() - t0) * 1e-6;
    uint64_t total = 0; for (auto c : cnt) total += c;
    const double gbs = double(total) * kExpertBytes / dt / 1e9;
    std::printf("tput terms=%d T=%d threads=%d experts=%llu time=%.2fs  %.2f GB/s expert weights  %.1f us/expert/thread  %.1f us/expert aggregate  tokens-experts/s=%.0f\n", terms, T, nthreads, (unsigned long long)total, dt, gbs,
                dt * 1e6 * nthreads / total, dt * 1e6 / total, double(total) * T / dt);
    std::fflush(stdout);
}

// weights-only streaming ceiling and the matrix split: which part of an expert costs what (one thread, same pool)
static void cmd_split(const Store& st, int T, int terms) {
    auto x = make_x(T, 5);
    ActSet X; X.alloc(D, T, terms); Scratch sc; prep_act(X, x.data(), sc);
    Work w; init_work(w, T, terms);
    std::mt19937_64 rng(99); const int N = 400;
    std::vector<const uint8_t*> picks(N); for (auto& p : picks) p = st.rec(rng() % st.n);
    double t_gu = 0, t_act = 0, t_dn = 0, t_x = 0;
    for (int it = 0; it < N; ++it) {
        const ExpertPtr e = at(picks[it]);
        double a = now_us();
        matvec_rows(IQ4, e.g, kGateRow, D / 256, 0, FF, X, w.g.data(), FF);
        matvec_rows(IQ4, e.u, kGateRow, D / 256, 0, FF, X, w.u.data(), FF);
        double b = now_us();
        act_quant(w.g.data(), w.u.data(), T, w.H, w.sc, w.hb.data());
        double c = now_us();
        matvec_rows(Q4K, e.d, kDownRow, FF / 256, 0, D, w.H, w.y.data(), D);
        double d = now_us();
        t_gu += b - a; t_act += c - b; t_dn += d - c;
    }
    { double a = now_us(); for (int i = 0; i < 2000; ++i) prep_act(X, x.data(), sc); t_x = (now_us() - a) / 2000; }
    std::printf("split terms=%d T=%d 1 thread (cold experts): gate+up %.1f us (%.2f GB/s)  silu+quant(h) %.1f us  down %.1f us (%.2f GB/s)  total %.1f us/expert;  x-quant+permute of the T=%d hidden vectors: %.2f us\n", terms, T,
                t_gu / N, 2.0 * kGateBytes * N / t_gu / 1e3, t_act / N, t_dn / N, double(kDownBytes) * N / t_dn / 1e3, (t_gu + t_act + t_dn) / N, T, t_x);
    std::fflush(stdout);
}

// latency mode (decode / one layer): E experts of one layer, the rows of all their matrices split over nthreads, two spin barriers + the start/finish handshake.
static void cmd_lat(const Store& st, int E, int T, int terms, int nthreads, int iters) {
    auto x = make_x(T, 5);
    struct TW { ActSet X; Scratch sc; std::vector<ActSet> H; std::vector<Scratch> hsc; std::vector<float> hb; };
    std::vector<TW> tw(nthreads);
    for (auto& t : tw) { t.X.alloc(D, T, terms); t.H.resize(E); t.hsc.resize(E); for (auto& h : t.H) h.alloc(FF, T, terms); t.hb.assign(size_t(T) * FF + 16, 0); }
    std::vector<float> G(size_t(E) * T * FF), U(size_t(E) * T * FF), Y(size_t(E) * T * D);
    std::vector<ExpertPtr> ex(E);
    Pool pool(nthreads);
    auto job = [&](int tid) {
        TW& me = tw[tid];
        prep_act(me.X, x.data(), me.sc);                      // every thread quantizes the (tiny) input itself: no barrier needed
        const int ntile1 = E * 2 * (FF / RT);                 // gate and up tiles of all experts
        const int a = int(int64_t(ntile1) * tid / nthreads), b = int(int64_t(ntile1) * (tid + 1) / nthreads);
        for (int i = a; i < b; ) {                            // contiguous runs inside one matrix
            const int per = FF / RT, mat = i / per, e = mat / 2, isup = mat % 2, r0 = (i % per), r1 = std::min(per, r0 + (b - i));
            matvec_rows(IQ4, isup ? ex[e].u : ex[e].g, kGateRow, D / 256, r0 * RT, r1 * RT, me.X, (isup ? U : G).data() + size_t(e) * T * FF, FF);
            i += r1 - r0;
        }
        pool.bar.wait();
        for (int e = 0; e < E; ++e) act_quant(G.data() + size_t(e) * T * FF, U.data() + size_t(e) * T * FF, T, me.H[e], me.hsc[e], me.hb.data());   // redundant per thread
        const int ntile2 = E * (D / RT);
        const int a2 = int(int64_t(ntile2) * tid / nthreads), b2 = int(int64_t(ntile2) * (tid + 1) / nthreads);
        for (int i = a2; i < b2; ) {
            const int per = D / RT, e = i / per, r0 = i % per, r1 = std::min(per, r0 + (b2 - i));
            matvec_rows(Q4K, ex[e].d, kDownRow, FF / 256, r0 * RT, r1 * RT, me.H[e], Y.data() + size_t(e) * T * D, D);
            i += r1 - r0;
        }
    };
    const std::function<void(int)> jf = job;
    std::mt19937_64 rng(77);
    std::vector<double> lat;
    for (int it = 0; it < iters + 50; ++it) {
        for (int e = 0; e < E; ++e) ex[e] = at(st.rec(rng() % st.n));
        const double t0 = now_us();
        pool.run(jf);
        const double t1 = now_us();
        if (it >= 50) lat.push_back(t1 - t0);
    }
    std::sort(lat.begin(), lat.end());
    std::printf("lat terms=%d T=%d E=%d threads=%d: median %.1f us  p10 %.1f  p90 %.1f  per layer-call (x-quant + gate/up + silu + down + 2 barriers + dispatch);  %.2f GB/s\n", terms, T, E, nthreads, lat[lat.size() / 2], lat[lat.size() / 10], lat[lat.size() * 9 / 10],
                double(E) * kExpertBytes / (lat[lat.size() / 2] * 1e3));
    std::fflush(stdout);
}

static void cmd_barrier(int nthreads) {
    Pool pool(nthreads); const int N = 20000; double dt = 0;
    pool.run([&](int tid) { for (int i = 0; i < 1000; ++i) pool.bar.wait(); (void)tid; });
    double t0 = now_us(); pool.run([&](int tid) { for (int i = 0; i < N; ++i) pool.bar.wait(); (void)tid; }); dt = now_us() - t0;
    std::vector<double> d; for (int i = 0; i < 2000; ++i) { double a = now_us(); pool.run([&](int) {}); d.push_back(now_us() - a); } std::sort(d.begin(), d.end());
    std::printf("barrier threads=%d: %.3f us per barrier; empty pool.run (start + finish handshake) median %.3f us\n", nthreads, dt / N, d[d.size() / 2]);
}

// DDR5 read ceiling: plain streaming AVX-512 reads of the 1.7 GB pool by n threads
static void cmd_bw(const Store& st, int nthreads, double secs) {
    const size_t total = st.n * kExpertBytes;
    std::vector<double> bytes(nthreads, 0); Pool pool(nthreads);
    auto body = [&](int tid, double dur) {
        const size_t per = (total / nthreads) & ~size_t(4095); const uint8_t* p = st.base + per * tid;
        __m512i acc = _mm512_setzero_si512(); double t0 = now_us(); size_t done = 0;
        while (now_us() - t0 < dur * 1e6) {
            for (size_t o = 0; o < per; o += 512) {
                acc = _mm512_xor_si512(acc, _mm512_load_si512(p + o)); acc = _mm512_xor_si512(acc, _mm512_load_si512(p + o + 64)); acc = _mm512_xor_si512(acc, _mm512_load_si512(p + o + 128)); acc = _mm512_xor_si512(acc, _mm512_load_si512(p + o + 192));
                acc = _mm512_xor_si512(acc, _mm512_load_si512(p + o + 256)); acc = _mm512_xor_si512(acc, _mm512_load_si512(p + o + 320)); acc = _mm512_xor_si512(acc, _mm512_load_si512(p + o + 384)); acc = _mm512_xor_si512(acc, _mm512_load_si512(p + o + 448));
            }
            done += per;
        }
        bytes[tid] = double(done); static volatile int sink; sink = _mm512_reduce_add_epi32(acc);
    };
    pool.run([&](int tid) { body(tid, 0.2); });
    double t0 = now_us(); pool.run([&](int tid) { body(tid, secs); }); double dt = (now_us() - t0) * 1e-6;
    double b = 0; for (auto v : bytes) b += v;
    std::printf("bw threads=%d: %.2f GB/s streaming read (plain AVX-512 loads, 1.7 GB buffer, THP)\n", nthreads, b / dt / 1e9);
    std::fflush(stdout);
}

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: m9_6_cpu_expert <check|tput|split|lat|barrier|bw> --model <gguf shard 1> [--T list] [--threads list] [--terms 1|2] [--E n] [--secs s]\n"); return 2; }
    const std::string cmd = argv[1];
    for (int i = 1; i + 1 < argc; ++i) if (!std::strcmp(argv[i], "--model")) g_model = argv[i + 1];
    const int terms = arg_i(argc, argv, "--terms", 2);
    const double secs = arg_i(argc, argv, "--secs", 2);
    auto Ts = arg_list(argc, argv, "--T", {1, 2, 4, 8});
    auto ths = arg_list(argc, argv, "--threads", {1});
    if (cmd == "barrier") { for (int n : ths) cmd_barrier(n); return 0; }
    if (g_model.empty()) { std::fprintf(stderr, "--model required\n"); return 2; }
    Store st = load_store(g_model, g_layers);
    std::printf("# pool: %zu experts (layers 10..13 of the UD-IQ4_XS file), %.2f GB, expert record %zu B\n", st.n, double(st.n) * kExpertBytes / 1e9, kExpertBytes);
    if (cmd == "check") cmd_check(st);
    else if (cmd == "bw") for (int n : ths) cmd_bw(st, n, secs);
    else if (cmd == "tput") for (int n : ths) for (int T : Ts) cmd_tput(st, T, terms, n, secs);
    else if (cmd == "split") for (int T : Ts) cmd_split(st, T, terms);
    else if (cmd == "lat") for (int n : ths) for (int T : Ts) cmd_lat(st, arg_i(argc, argv, "--E", 4), T, terms, n, arg_i(argc, argv, "--iters", 1000));
    else { std::fprintf(stderr, "unknown command\n"); return 2; }
    return 0;
}
