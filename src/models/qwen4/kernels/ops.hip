// Non-GEMV device ops of the first correct GPU forward pass (M2.2). Decode / one token at a time (N = 1).
// Launch-per-op and simple on purpose: speed comes later. Each op mirrors the matching function of
// src/cpu/ref (layers.cpp, ops.cpp) and spec docs/spec/qwen4exp_model.md section 3.
//
// All kernels are extern "C"; wave size is 32 (gfx1101). Reductions are deterministic (fixed order).
#include <hip/hip_runtime.h>
#include <stdint.h>

typedef _Float16 f16;

__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float silu_f(float x) { return x / (1.0f + expf(-x)); }

// block sum over blockDim.x threads (any multiple of 32 up to 1024), fixed order; result on all threads.
__device__ __forceinline__ float block_sum(float v, float* sh) {
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor(v, m);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = (blockDim.x + 31) >> 5;
    __syncthreads();
    if (l == 0) sh[w] = v;
    __syncthreads();
    float r = 0.f;
    for (int i = 0; i < nw; ++i) r += sh[i];
    return r;
}
__device__ __forceinline__ int block_sum_i(int v, int* sh) {
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor(v, m);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = (blockDim.x + 31) >> 5;
    __syncthreads();
    if (l == 0) sh[w] = v;
    __syncthreads();
    int r = 0;
    for (int i = 0; i < nw; ++i) r += sh[i];
    return r;
}

// ---------------------------------------------------------------------------------------------
// RMSNorm over rows: y[r][i] = x[r][i] * (1/sqrtf(mean(x^2) + eps)) * w[r*wstride + i]; grid = rows, block = 256.
// y may alias x. n <= 8192.
extern "C" __global__ __launch_bounds__(256) void rmsnorm_rows(const float* x, const float* w, float* y, int n,
                                                              int wstride, float eps) {
    __shared__ float sh[32];
    const float* xr = x + (size_t)blockIdx.x * n;
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += 256) s += xr[i] * xr[i];
    s = block_sum(s, sh);
    const float scale = 1.0f / sqrtf(s / (float)n + eps);
    const float* wr = w + (size_t)blockIdx.x * wstride;
    float* yr = y + (size_t)blockIdx.x * n;
    for (int i = threadIdx.x; i < n; i += 256) yr[i] = xr[i] * scale * wr[i];
}

// ---------------------------------------------------------------------------------------------
// Hyper-connection pieces (spec 3.4).
// z[0..nz): GEMV output of the down projection. lo[i] = silu(z[i]/hc) for i < lr; inj[s] = z[lr+s]/hc.
extern "C" __global__ __launch_bounds__(256) void hc_lo(const float* z, float* lo, float* inj, int lr, int nz,
                                                       float inv_hc) {
    const int i = threadIdx.x;
    for (int k = i; k < nz; k += 256) {
        const float v = z[k] * inv_hc;
        if (k < lr) lo[k] = silu_f(v);
        else inj[k - lr] = v;
    }
}
// a[i] = inv_hc * sum_s xn[s][i] * sigmoid(gate[s][i]) (stream order); grid = 8, block = 256 (E = 2048, hc = 4)
extern "C" __global__ __launch_bounds__(256) void hc_mix_out(const float* xn, const float* gate, float* a, int E,
                                                            int hc, float inv_hc) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= E) return;
    float sum = 0.f;
    for (int s = 0; s < hc; ++s) sum += xn[s * E + i] * sigm(gate[s * E + i]);
    a[i] = inv_hc * sum;
}
// H[s][i] = y[i] * (2 sigmoid(inj[s])) + H[s][i]
extern "C" __global__ __launch_bounds__(256) void hc_combine(float* H, const float* y, const float* inj, int E,
                                                            int hc) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= E) return;
    for (int s = 0; s < hc; ++s) {
        const float wgt = sigm(inj[s]) * 2.0f;
        H[s * E + i] = y[i] * wgt + H[s * E + i];
    }
}

// ---------------------------------------------------------------------------------------------
// F32 / BF16 matrix-vector (F32 activations): one wave per row, 8 rows per block of 256 threads.
// y[row] = sum_c W[row][c] x[c]; cols % 256 == 0.
extern "C" __global__ __launch_bounds__(256) void gemv_f32x(const float* w, const float* x, float* y, int rows,
                                                           int cols) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= rows) return;
    const float* wr = w + (size_t)row * cols;
    float acc = 0.f;
    for (int c = lane * 4; c < cols; c += 128) {
        const float4 a = *reinterpret_cast<const float4*>(wr + c);
        const float4 b = *reinterpret_cast<const float4*>(x + c);
        acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    for (int m = 16; m > 0; m >>= 1) acc += __shfl_xor(acc, m);
    if (lane == 0) y[row] = acc;
}
extern "C" __global__ __launch_bounds__(256) void gemv_bf16x(const uint16_t* w, const float* x, float* y, int rows,
                                                            int cols) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= rows) return;
    const uint16_t* wr = w + (size_t)row * cols;
    float acc = 0.f;
    for (int c = lane * 8; c < cols; c += 256) {
        const uint4 raw = *reinterpret_cast<const uint4*>(wr + c);
        const unsigned rw[4] = {raw.x, raw.y, raw.z, raw.w};
        float p = 0.f;
        for (int k = 0; k < 4; ++k) {
            const float w0 = __uint_as_float(rw[k] << 16);
            const float w1 = __uint_as_float(rw[k] & 0xFFFF0000u);
            p += w0 * x[c + 2 * k] + w1 * x[c + 2 * k + 1];
        }
        acc += p;
    }
    for (int m = 16; m > 0; m >>= 1) acc += __shfl_xor(acc, m);
    if (lane == 0) y[row] = acc;
}

// ---------------------------------------------------------------------------------------------
// PLE / engram (spec 3.3). Dequantize 16 IQ4_NL rows (4 blocks of 18 B each = 72 B per row) into E[2048].
__constant__ int8_t kv_iq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

extern "C" __global__ __launch_bounds__(256) void engram_dequant(const uint8_t* rows, float* E, int row_bytes) {
    const int idx = blockIdx.x * 256 + threadIdx.x;   // 0..2047
    const int h = idx >> 7, j = idx & 127, blk = j >> 5, jj = j & 31;
    const uint8_t* b = rows + (size_t)h * row_bytes + blk * 18;
    const uint16_t dh = (uint16_t)b[0] | ((uint16_t)b[1] << 8);
    const float d = (float)__builtin_bit_cast(f16, dh);
    const uint8_t q = b[2 + (jj & 15)];
    const int nib = jj < 16 ? (q & 15) : (q >> 4);
    E[idx] = d * (float)kv_iq4nl[nib];
}

// One block per stream s (grid = 4), 256 threads, E = 2048 channels per stream. In place on H.
// hist: [9][8192] oldest first (zeros at sequence start); conv: [8192][4] F32 taps, tap 3 = current token.
extern "C" __global__ __launch_bounds__(256) void ple_inject(const float* key, const float* value, float* H, float* hist,
                                                            const float* nk, const float* nq, const float* nc,
                                                            const float* conv, float eps) {
    __shared__ float sh[32];
    constexpr int E = 2048, PER = 8, HD = 8192;
    const int s = blockIdx.x, t = threadIdx.x;
    float kr[PER], hr[PER];
    float sk = 0.f, sq = 0.f;
    for (int m = 0; m < PER; ++m) {
        const int i = t + 256 * m;
        kr[m] = key[s * E + i];
        hr[m] = H[s * E + i];
        sk += kr[m] * kr[m];
        sq += hr[m] * hr[m];
    }
    sk = block_sum(sk, sh);
    sq = block_sum(sq, sh);
    const float ks = 1.0f / sqrtf(sk / (float)E + eps), qs = 1.0f / sqrtf(sq / (float)E + eps);
    float dot = 0.f;
    for (int m = 0; m < PER; ++m) {
        const int i = t + 256 * m;
        const float Kn = kr[m] * ks * nk[s * E + i];
        const float Qn = hr[m] * qs * nq[s * E + i];
        dot += Kn * Qn;
    }
    dot = block_sum(dot, sh);
    const float sc = dot * (1.0f / sqrtf((float)E));
    const float mag = sqrtf(fmaxf(fabsf(sc), 1e-6f));
    const float sgv = sc > 0.f ? 1.f : (sc < 0.f ? -1.f : 0.f);
    const float gate = sigm(sgv * mag);
    float g[PER];
    float sg = 0.f;
    for (int m = 0; m < PER; ++m) {
        g[m] = value[t + 256 * m] * gate;
        sg += g[m] * g[m];
    }
    sg = block_sum(sg, sh);
    const float gs = 1.0f / sqrtf(sg / (float)E + eps);
    for (int m = 0; m < PER; ++m) {
        const int i = t + 256 * m, ch = s * E + i;
        const float Nn = g[m] * gs * nc[ch];
        float sum = 0.f;
        sum += conv[ch * 4 + 0] * hist[0 * HD + ch];
        sum += conv[ch * 4 + 1] * hist[3 * HD + ch];
        sum += conv[ch * 4 + 2] * hist[6 * HD + ch];
        sum += conv[ch * 4 + 3] * Nn;
        H[ch] = hr[m] + (g[m] + silu_f(sum));
        for (int j = 0; j < 8; ++j) hist[j * HD + ch] = hist[(j + 1) * HD + ch];
        hist[8 * HD + ch] = Nn;
    }
}

// ---------------------------------------------------------------------------------------------
// Gated DeltaNet (spec 3.5), one token.
// conv state: [8192][3] oldest first. u = silu(conv). Also beta/g of the 32 V heads from ba[64] (beta_raw | alpha).
extern "C" __global__ __launch_bounds__(256) void gdn_conv(const float* qkvz, const float* conv_w, float* conv_state,
                                                          float* u, const float* ba, const float* dt, const float* A,
                                                          float* beta, float* gdec, int cd, int nv) {
    const int ch = blockIdx.x * 256 + threadIdx.x;
    if (ch < cd) {
        const float x = qkvz[ch];
        float* sc = conv_state + (size_t)ch * 3;
        const float* wc = conv_w + (size_t)ch * 4;
        const float s0 = sc[0], s1 = sc[1], s2 = sc[2];
        float sum = 0.f;
        sum += wc[0] * s0;
        sum += wc[1] * s1;
        sum += wc[2] * s2;
        sum += wc[3] * x;
        u[ch] = silu_f(sum);
        sc[0] = s1;
        sc[1] = s2;
        sc[2] = x;
    }
    if (blockIdx.x == 0 && threadIdx.x < nv) {
        const int j = threadIdx.x;
        beta[j] = sigm(ba[j]);
        const float alpha = ba[nv + j] + dt[j];
        const float sp = alpha > 20.f ? alpha : log1pf(expf(alpha));
        gdec[j] = sp * A[j];
    }
}

// grid = 32 V heads, block = 128 (one thread per state row c). S: [32][128 (c)][128 (i)] F32.
extern "C" __global__ __launch_bounds__(128) void gdn_step(const float* u, const float* qkvz, const float* beta,
                                                          const float* gdec, const float* ssm_norm, float* S, float* o,
                                                          float eps) {
    __shared__ float qs[128], ks[128], sh[32];
    constexpr int D = 128;
    const int j = blockIdx.x, c = threadIdx.x, kh = j & 15;
    const float qv = u[kh * D + c], kv = u[2048 + kh * D + c], vc = u[4096 + j * D + c];
    const float sq = block_sum(qv * qv, sh);
    const float sk = block_sum(kv * kv, sh);
    const float l2eps = eps / (float)D;
    const float isq = 1.0f / sqrtf((float)D);
    qs[c] = qv * (1.0f / sqrtf(sq / (float)D + l2eps)) * isq;
    ks[c] = kv * (1.0f / sqrtf(sk / (float)D + l2eps)) * isq;
    __syncthreads();
    float* row = S + ((size_t)j * D + c) * D;
    const float decay = expf(gdec[j]);
    float r[D];
#pragma unroll
    for (int i = 0; i < D; i += 4) {
        const float4 v4 = *reinterpret_cast<const float4*>(row + i);
        r[i] = v4.x * decay; r[i + 1] = v4.y * decay; r[i + 2] = v4.z * decay; r[i + 3] = v4.w * decay;
    }
    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < D; ++i) sum += r[i] * ks[i];
    const float delta = (vc - sum) * beta[j];
    float out = 0.f;
#pragma unroll
    for (int i = 0; i < D; ++i) {
        r[i] += ks[i] * delta;
        out += r[i] * qs[i];
    }
#pragma unroll
    for (int i = 0; i < D; i += 4) *reinterpret_cast<float4*>(row + i) = make_float4(r[i], r[i + 1], r[i + 2], r[i + 3]);
    out *= isq;   // 1/sqrt(D) on the output
    const float so = block_sum(out * out, sh);
    const float nsc = 1.0f / sqrtf(so / (float)D + eps);
    const float z = qkvz[8192 + j * D + c];
    o[j * D + c] = (out * nsc * ssm_norm[c]) * sigm(z);
}

// ---------------------------------------------------------------------------------------------
// QSA (spec 3.6).
__device__ __forceinline__ float rms_block(float v, float w, int n, float eps, float* sh) {
    const float sq = block_sum(v * v, sh);   // threads >= n must pass v = 0
    return v * (1.0f / sqrtf(sq / (float)n + eps)) * w;
}
// NeoX partial rope on xs[0..n_rot) (LDS); threads t < n_rot/2 rotate the pair (t, t + n_rot/2).
__device__ __forceinline__ void rope_lds(float* xs, int n_rot, int pos, float theta_scale) {
    const int t = threadIdx.x;
    if (t < n_rot / 2) {
        float theta = (float)pos;
        for (int k = 0; k < t; ++k) theta *= theta_scale;
        const float cs = cosf(theta), sn = sinf(theta);
        const float x0 = xs[t], x1 = xs[t + n_rot / 2];
        xs[t] = x0 * cs - x1 * sn;
        xs[t + n_rot / 2] = x0 * sn + x1 * cs;
    }
}

// grid = 16 (q heads) + 2 (kv groups) + 4 (indexer q heads) + 1 (raw indexer key) = 23, block = 256.
extern "C" __global__ __launch_bounds__(256) void qsa_prep(const float* Qf, const float* Kp, const float* Vp,
                                                          const float* Ik, const float* Iq, const float* qn,
                                                          const float* kn, const float* iqn, float* Qn, float* IQn,
                                                          f16* Kc, f16* Vc, f16* idxraw, int pos, float theta_scale,
                                                          int n_rot, float eps) {
    __shared__ float xs[256], sh[32];
    const int b = blockIdx.x, t = threadIdx.x;
    if (b < 16) {
        const float v = Qf[b * 512 + t];
        xs[t] = rms_block(v, qn[t], 256, eps, sh);
        __syncthreads();
        rope_lds(xs, n_rot, pos, theta_scale);
        __syncthreads();
        Qn[b * 256 + t] = xs[t];
    } else if (b < 18) {
        const int g = b - 16;
        const float v = Kp[g * 256 + t];
        xs[t] = rms_block(v, kn[t], 256, eps, sh);
        __syncthreads();
        rope_lds(xs, n_rot, pos, theta_scale);
        __syncthreads();
        Kc[(size_t)pos * 512 + g * 256 + t] = (f16)xs[t];
        Vc[(size_t)pos * 512 + g * 256 + t] = (f16)Vp[g * 256 + t];
    } else if (b < 22) {
        const int h = b - 18;
        const float v = t < 128 ? Iq[h * 128 + t] : 0.f;
        const float y = rms_block(v, t < 128 ? iqn[t] : 0.f, 128, eps, sh);
        xs[t] = y;
        __syncthreads();
        rope_lds(xs, n_rot, pos, theta_scale);
        __syncthreads();
        if (t < 128) IQn[h * 128 + t] = xs[t];
    } else {
        if (t < 128) idxraw[(size_t)pos * 128 + t] = (f16)Ik[t];
    }
}

// Pooled key of the block completed by token `pos` (pos % 4 == 3): mean of the 4 raw (F16) keys, rmsnorm, rope at the
// block's first position, rounded to F16. 1 block of 128 threads.
extern "C" __global__ __launch_bounds__(128) void qsa_pool(const f16* idxraw, f16* pooled, const float* kn, int pos,
                                                          float theta_scale, int n_rot, float eps) {
    __shared__ float xs[128], sh[32];
    const int t = threadIdx.x, blk = pos >> 2;
    const f16* r0 = idxraw + (size_t)(blk * 4) * 128;
    float s = (float)r0[t];
    s = s + (float)r0[128 + t];
    s = s + (float)r0[256 + t];
    s = s + (float)r0[384 + t];
    const float m = s * 0.25f;
    xs[t] = rms_block(m, kn[t], 128, eps, sh);
    __syncthreads();
    rope_lds(xs, n_rot, blk * 4, theta_scale);
    __syncthreads();
    pooled[(size_t)blk * 128 + t] = (f16)xs[t];
}

// scores[b] = sum_h max(IQn[h] . pooled[b], 0) / sqrt(128), blocks b < nv. One wave per block, 8 per workgroup.
extern "C" __global__ __launch_bounds__(256) void qsa_score(const float* IQn, const f16* pooled, float* scores, int nv) {
    __shared__ float qv[512];
    for (int i = threadIdx.x; i < 512; i += 256) qv[i] = IQn[i];
    __syncthreads();
    const int b = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (b >= nv) return;
    const f16* kp = pooled + (size_t)b * 128 + lane * 4;
    const float k0 = (float)kp[0], k1 = (float)kp[1], k2 = (float)kp[2], k3 = (float)kp[3];
    const float w = 1.0f / sqrtf(128.0f);
    float score = 0.f;
    for (int h = 0; h < 4; ++h) {
        const float* q = qv + h * 128 + lane * 4;
        float d = q[0] * k0 + q[1] * k1 + q[2] * k2 + q[3] * k3;
        for (int m = 16; m > 0; m >>= 1) d += __shfl_xor(d, m);
        score += fmaxf(d, 0.f) * w;
    }
    if (lane == 0) scores[b] = score;
}

__device__ __forceinline__ unsigned fkey(float f) {
    const unsigned u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__device__ __forceinline__ int scan_incl(int* s, int v) {
    const int t = threadIdx.x;
    __syncthreads();
    s[t] = v;
    __syncthreads();
    for (int off = 1; off < 1024; off <<= 1) {
        const int add = t >= off ? s[t - off] : 0;
        __syncthreads();
        s[t] += add;
        __syncthreads();
    }
    return s[t];
}

// Top-`top` blocks by score (descending, ties -> lower block index), output ascending block ids in sel[0..nsel).
// If nv <= top every block is selected. One block of 1024 threads.
extern "C" __global__ __launch_bounds__(1024) void qsa_topk(const float* scores, int nv, int top, int* sel, int* nsel) {
    __shared__ int ish[32];
    __shared__ int s_a[1024];
    const int t = threadIdx.x;
    if (nv <= top) {
        for (int i = t; i < nv; i += 1024) sel[i] = i;
        if (t == 0) *nsel = nv;
        return;
    }
    unsigned thr = 0;
    for (int bit = 31; bit >= 0; --bit) {
        const unsigned cand = thr | (1u << bit);
        int c = 0;
        for (int b = t; b < nv; b += 1024) c += fkey(scores[b]) >= cand ? 1 : 0;
        const int tot = block_sum_i(c, ish);
        if (tot >= top) thr = cand;
    }
    int cg = 0;
    for (int b = t; b < nv; b += 1024) cg += fkey(scores[b]) > thr ? 1 : 0;
    const int cgt = block_sum_i(cg, ish);
    const int ties_needed = top - cgt;
    int base = 0, tie_base = 0;
    for (int start = 0; start < nv; start += 1024) {
        const int b = start + t;
        const bool valid = b < nv;
        const unsigned k = valid ? fkey(scores[b]) : 0u;
        const int gt = valid && k > thr, eq = valid && k == thr;
        const int ie = scan_incl(s_a, eq);
        const int tot_eq = s_a[1023];
        const int rank = tie_base + ie - eq;
        const int f = gt || (eq && rank < ties_needed);
        const int is = scan_incl(s_a, f);
        const int tot_sel = s_a[1023];
        if (f) sel[base + is - f] = b;
        base += tot_sel;
        tie_base += tot_eq;
        __syncthreads();
    }
    if (t == 0) *nsel = base;
}

// Attention of one token over the selected blocks (+ tail), one workgroup per query head (grid = 16, block = 256).
// Cells: for each selected block b ascending, cells 4b..4b+3, then the tail cells 4*nv .. pos.
extern "C" __global__ __launch_bounds__(256) void qsa_attn(const float* Qn, const float* Qf, const f16* Kc,
                                                          const f16* Vc, const int* sel, const int* nsel, float* O,
                                                          int pos, float kq_scale) {
    __shared__ float sc[2080];
    __shared__ float qh[256], sh[32];
    const int h = blockIdx.x, g = h >> 3, t = threadIdx.x, w = t >> 5, lane = t & 31;
    const int nv = (pos + 1) >> 2;
    const int nb = *nsel;
    const int ntail = pos + 1 - nv * 4;
    const int ncell = nb * 4 + ntail;
    qh[t] = Qn[h * 256 + t];
    __syncthreads();
    float qr[8];
    for (int k = 0; k < 8; ++k) qr[k] = qh[lane * 8 + k];
    for (int c = w; c < ncell; c += 8) {
        const int cell = c < nb * 4 ? sel[c >> 2] * 4 + (c & 3) : nv * 4 + (c - nb * 4);
        const f16* kp = Kc + (size_t)cell * 512 + g * 256 + lane * 8;
        float d = 0.f;
        for (int k = 0; k < 8; ++k) d += qr[k] * (float)kp[k];
        for (int m = 16; m > 0; m >>= 1) d += __shfl_xor(d, m);
        if (lane == 0) sc[c] = d * kq_scale;
    }
    __syncthreads();
    float mx = -INFINITY;
    for (int c = t; c < ncell; c += 256) mx = fmaxf(mx, sc[c]);
    for (int m = 16; m > 0; m >>= 1) mx = fmaxf(mx, __shfl_xor(mx, m));
    __syncthreads();
    if (lane == 0) sh[w] = mx;
    __syncthreads();
    mx = sh[0];
    for (int i = 1; i < 8; ++i) mx = fmaxf(mx, sh[i]);
    float sum = 0.f;
    for (int c = t; c < ncell; c += 256) {
        const float e = expf(sc[c] - mx);
        sc[c] = e;
        sum += e;
    }
    sum = block_sum(sum, sh);
    const float inv = 1.0f / sum;
    __syncthreads();
    float acc = 0.f;
    for (int c = 0; c < ncell; ++c) {
        const int cell = c < nb * 4 ? sel[c >> 2] * 4 + (c & 3) : nv * 4 + (c - nb * 4);
        acc += sc[c] * (float)Vc[(size_t)cell * 512 + g * 256 + t];
    }
    O[h * 256 + t] = (acc * inv) * sigm(Qf[h * 512 + 256 + t]);
}

// ---------------------------------------------------------------------------------------------
// MoE helpers (spec 3.7). One block of 256 threads (one expert per thread).
extern "C" __global__ __launch_bounds__(256) void moe_route_k(const float* logits, int* ids, float* wts) {
    __shared__ float sv[8], sh[32];
    __shared__ int si[8], pick;
    const int t = threadIdx.x, w = t >> 5, lane = t & 31;
    float l = logits[t];
    float mx = l;
    for (int m = 16; m > 0; m >>= 1) mx = fmaxf(mx, __shfl_xor(mx, m));
    if (lane == 0) sv[w] = mx;
    __syncthreads();
    mx = sv[0];
    for (int i = 1; i < 8; ++i) mx = fmaxf(mx, sv[i]);
    __syncthreads();
    const float e = expf(l - mx);
    const float sum = block_sum(e, sh);
    float p = e * (1.0f / sum);
    bool taken = false;
    for (int r = 0; r < 8; ++r) {
        float v = taken ? -1.f : p;
        int ix = t;
        for (int m = 16; m > 0; m >>= 1) {
            const float ov = __shfl_xor(v, m);
            const int oi = __shfl_xor(ix, m);
            if (ov > v || (ov == v && oi < ix)) { v = ov; ix = oi; }
        }
        __syncthreads();
        if (lane == 0) { sv[w] = v; si[w] = ix; }
        __syncthreads();
        if (t == 0) {
            float bv = sv[0];
            int bi = si[0];
            for (int i = 1; i < 8; ++i)
                if (sv[i] > bv || (sv[i] == bv && si[i] < bi)) { bv = sv[i]; bi = si[i]; }
            pick = bi;
            ids[r] = bi;
        }
        __syncthreads();
        if (t == pick) { taken = true; wts[r] = p; }
        __syncthreads();
    }
    if (t == 0) {
        double s = 0.0;
        for (int r = 0; r < 8; ++r) s += (double)wts[r];
        const float sf = fmaxf((float)s, 6.103515625e-5f);
        for (int r = 0; r < 8; ++r) wts[r] = wts[r] / sf;
    }
}

extern "C" __global__ __launch_bounds__(256) void swiglu_k(const float* g, const float* u, float* h, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) h[i] = silu_f(g[i]) * u[i];
}

// y = routed + sh * sigmoid(gate_w . a);  H[s][i] = y * 2 sigmoid(inj[s]) + H[s][i].  grid = 8, block = 256.
extern "C" __global__ __launch_bounds__(256) void moe_finish(float* H, const float* routed, const float* sh_out,
                                                            const float* gate_w, const float* a, const float* inj,
                                                            float* y_out, int E, int hc) {
    __shared__ float shm[32];
    float d = 0.f;
    for (int i = threadIdx.x; i < E; i += 256) d += gate_w[i] * a[i];
    d = block_sum(d, shm);
    const float sg = sigm(d);
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= E) return;
    const float y = routed[i] + sh_out[i] * sg;
    y_out[i] = y;
    for (int s = 0; s < hc; ++s) {
        const float wgt = sigm(inj[s]) * 2.0f;
        H[s * E + i] = y * wgt + H[s * E + i];
    }
}

// ---------------------------------------------------------------------------------------------
// Greedy argmax over the logits (lower index wins ties). One block of 1024 threads.
extern "C" __global__ __launch_bounds__(1024) void argmax_k(const float* logits, int n, int* out) {
    __shared__ float sv[32];
    __shared__ int si[32];
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (int i = threadIdx.x; i < n; i += 1024) {
        const float v = logits[i];
        if (v > bv) { bv = v; bi = i; }
    }
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int m = 16; m > 0; m >>= 1) {
        const float ov = __shfl_xor(bv, m);
        const int oi = __shfl_xor(bi, m);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { sv[w] = bv; si[w] = bi; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float v = sv[0];
        int ix = si[0];
        for (int i = 1; i < 32; ++i)
            if (sv[i] > v || (sv[i] == v && si[i] < ix)) { v = sv[i]; ix = si[i]; }
        *out = ix;
    }
}
