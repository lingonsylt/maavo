// All device code of the Gemma 4 engine: one launch per operation, F32 activations, for 1..n tokens at once. Written to be checked against llama.cpp, not to be fast
// (docs/RUNBOOK_new_model.md, step 2). Wave32: a wave computes one output row, its 32 lanes share the row's blocks.
#include <hip/hip_runtime.h>
#include <stdint.h>

typedef _Float16 f16;

#define G4_KERNEL extern "C" __global__ __launch_bounds__(256)

namespace {

constexpr int kQ4Bytes = 18, kQ4Elems = 32;   // Q4_0 block: F16 scale, 32 nibbles

// One Q4_0 block at p (2-byte aligned): out[i] = (nibble - 8) * scale. Values 0..15 are the low nibbles, 16..31 the high ones. Reads the 20 aligned bytes around the block.
__device__ __forceinline__ void load_q4_0(const uint8_t* p, float* out) {
    const uint32_t* w = reinterpret_cast<const uint32_t*>(reinterpret_cast<uintptr_t>(p) & ~uintptr_t(3));
    const bool odd = reinterpret_cast<uintptr_t>(p) & 2;
    const uint32_t a = w[0], b = w[1], c = w[2], d = w[3], e = w[4];
    const uint32_t half = odd ? a >> 16 : a & 0xFFFF;
    const uint32_t n[4] = {odd ? b : (a >> 16 | b << 16), odd ? c : (b >> 16 | c << 16), odd ? d : (c >> 16 | d << 16), odd ? e : (d >> 16 | e << 16)};
    const float s = static_cast<float>(__builtin_bit_cast(f16, static_cast<uint16_t>(half)));
    for (int i = 0; i < 16; ++i) {
        const uint32_t byte = n[i >> 2] >> (8 * (i & 3));
        out[i] = static_cast<float>(static_cast<int>(byte & 15) - 8) * s;
        out[i + 16] = static_cast<float>(static_cast<int>(byte >> 4 & 15) - 8) * s;
    }
}

__device__ __forceinline__ float wave_sum(float v) {
    for (int d = 16; d; d >>= 1) v += __shfl_xor(v, d);
    return v;
}

// Dot products of one weight row with N activation rows, partial per lane.
template <int N>
__device__ __forceinline__ void row_dot(const uint8_t* row, const float* x, int x_stride, int blocks, int lane, float* acc) {
    for (int b = lane; b < blocks; b += 32) {
        float w[kQ4Elems];
        load_q4_0(row + static_cast<size_t>(b) * kQ4Bytes, w);
        for (int t = 0; t < N; ++t) {
            const float* v = x + static_cast<size_t>(t) * x_stride + b * kQ4Elems;
            float s = 0;
            for (int i = 0; i < kQ4Elems; ++i) s += w[i] * v[i];
            acc[t] += s;
        }
    }
}

__device__ __forceinline__ float gelu(float x) {   // the tanh form, as ggml
    if (x <= -10.0f) return 0.0f;
    if (x >= 10.0f) return x;
    return 0.5f * x * (1.0f + tanhf(0.79788456080286535587989211986876f * x * (1.0f + 0.044715f * x * x)));
}

// y[t][r] = sum_c W[r][c] x[t][c]. Grid: (rows / 8, tokens / N); the buffers hold a multiple of N tokens.
template <int N>
__device__ __forceinline__ void matmul_q4_0(const uint8_t* w, const float* x, float* y, int rows, int cols) {
    const int r = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32, t0 = blockIdx.y * N;
    if (r >= rows) return;
    float acc[N] = {};
    row_dot<N>(w + static_cast<size_t>(r) * (cols / kQ4Elems) * kQ4Bytes, x + static_cast<size_t>(t0) * cols, cols, cols / kQ4Elems, lane, acc);
    for (int t = 0; t < N; ++t) {
        const float v = wave_sum(acc[t]);
        if (lane == 0) y[static_cast<size_t>(t0 + t) * rows + r] = v;
    }
}

} // namespace

G4_KERNEL void g4_matmul_q4_0_n1(const uint8_t* w, const float* x, float* y, int rows, int cols) { matmul_q4_0<1>(w, x, y, rows, cols); }
G4_KERNEL void g4_matmul_q4_0_n8(const uint8_t* w, const float* x, float* y, int rows, int cols) { matmul_q4_0<8>(w, x, y, rows, cols); }

// F32 weights, one token per grid.y
G4_KERNEL void g4_matmul_f32(const float* w, const float* x, float* y, int rows, int cols) {
    const int r = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32, t = blockIdx.y;
    if (r >= rows) return;
    float s = 0;
    for (int c = lane; c < cols; c += 32) s += w[static_cast<size_t>(r) * cols + c] * x[static_cast<size_t>(t) * cols + c];
    s = wave_sum(s);
    if (lane == 0) y[static_cast<size_t>(t) * rows + r] = s;
}

// Rows of the embedding table times `scale`; one token per workgroup.
G4_KERNEL void g4_embed(const uint8_t* table, const int* ids, float* out, int n_embd, float scale) {
    const int t = blockIdx.x, blocks = n_embd / kQ4Elems;
    const uint8_t* row = table + static_cast<size_t>(ids[t]) * blocks * kQ4Bytes;
    for (int b = threadIdx.x; b < blocks; b += 256) {
        float w[kQ4Elems];
        load_q4_0(row + static_cast<size_t>(b) * kQ4Bytes, w);
        for (int i = 0; i < kQ4Elems; ++i) out[static_cast<size_t>(t) * n_embd + b * kQ4Elems + i] = w[i] * scale;
    }
}

// y = x / sqrt(mean(x^2) + eps) * scale * w, per row of n values; w may be null. One row per workgroup; y may be x.
G4_KERNEL void g4_rms_norm(const float* x, const float* w, float* y, int n, float eps, float scale) {
    __shared__ float part[256];
    __shared__ float factor;
    x += static_cast<size_t>(blockIdx.x) * n;
    y += static_cast<size_t>(blockIdx.x) * n;
    float s = 0;
    for (int i = threadIdx.x; i < n; i += 256) s += x[i] * x[i];
    part[threadIdx.x] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        float sum = 0;
        for (int i = 0; i < 256; ++i) sum += part[i];
        factor = scale / sqrtf(sum / static_cast<float>(n) + eps);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += 256) y[i] = x[i] * factor * (w ? w[i] : 1.0f);
}

// out = (a + b) * scale over n values
G4_KERNEL void g4_add(const float* a, const float* b, float* out, int n, float scale) {
    for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) out[i] = (a[i] + b[i]) * scale;
}

// out = gelu(gate) * up over n values
G4_KERNEL void g4_geglu(const float* gate, const float* up, float* out, int n) {
    for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) out[i] = gelu(gate[i]) * up[i];
}

// x = cap * tanh(x / cap) over n values
G4_KERNEL void g4_softcap(float* x, int n, float cap) {
    for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) x[i] = cap * tanhf(x[i] / cap);
}

// Rotary embedding in place: x [tokens][heads][dim], the pair (i, i + dim/2) turns by position * freq[i]. One (token, head) per workgroup.
G4_KERNEL void g4_rope(float* x, const float* freq, int heads, int dim, int pos0) {
    const int t = blockIdx.x / heads, half = dim / 2;
    x += static_cast<size_t>(blockIdx.x) * dim;
    for (int i = threadIdx.x; i < half; i += 256) {
        const float a = static_cast<float>(pos0 + t) * freq[i], c = cosf(a), s = sinf(a), u = x[i], v = x[i + half];
        x[i] = u * c - v * s;
        x[i + half] = u * s + v * c;
    }
}

// Token t of src [tokens][n] goes to row (pos0 + t) % rows of the F16 cache.
G4_KERNEL void g4_cache_store(const float* src, f16* cache, int n, int pos0, int rows) {
    const int t = blockIdx.x;
    f16* dst = cache + static_cast<size_t>((pos0 + t) % rows) * n;
    for (int i = threadIdx.x; i < n; i += 256) dst[i] = static_cast<f16>(src[static_cast<size_t>(t) * n + i]);
}

// Attention of one (token, head) per workgroup over the cached positions max(0, pos - window + 1) .. pos. Scores are q . k without a factor: Gemma 4 has none.
// q [tokens][heads][dim], k and v [rows][kv_heads][dim], out like q. scratch: [tokens * heads][scratch_stride].
G4_KERNEL void g4_attention(const float* q, const f16* k, const f16* v, float* out, float* scratch, int scratch_stride, int heads, int kv_heads, int dim, int pos0, int window, int rows) {
    __shared__ float part[256];
    __shared__ float shared_value;
    const int t = blockIdx.x / heads, h = blockIdx.x % heads, tid = threadIdx.x;
    const int pos = pos0 + t, first = pos - window + 1 > 0 ? pos - window + 1 : 0, count = pos - first + 1;
    const size_t head = static_cast<size_t>(h / (heads / kv_heads)) * dim, row = static_cast<size_t>(kv_heads) * dim;
    q += static_cast<size_t>(blockIdx.x) * dim;
    out += static_cast<size_t>(blockIdx.x) * dim;
    scratch += static_cast<size_t>(blockIdx.x) * scratch_stride;
    float best = -INFINITY;
    for (int i = tid; i < count; i += 256) {
        const f16* key = k + static_cast<size_t>((first + i) % rows) * row + head;
        float s = 0;
        for (int d = 0; d < dim; ++d) s += q[d] * static_cast<float>(key[d]);
        scratch[i] = s;
        best = fmaxf(best, s);
    }
    part[tid] = best;
    __syncthreads();
    if (tid == 0) {
        for (int i = 1; i < 256; ++i) best = fmaxf(best, part[i]);
        shared_value = best;
    }
    __syncthreads();
    best = shared_value;
    float sum = 0;
    for (int i = tid; i < count; i += 256) {
        const float e = expf(scratch[i] - best);
        scratch[i] = e;
        sum += e;
    }
    __syncthreads();
    part[tid] = sum;
    __syncthreads();
    if (tid == 0) {
        for (int i = 1; i < 256; ++i) sum += part[i];
        shared_value = 1.0f / sum;
    }
    __syncthreads();
    const float norm = shared_value;
    for (int d = tid; d < dim; d += 256) {
        float s = 0;
        for (int i = 0; i < count; ++i) s += scratch[i] * static_cast<float>(v[static_cast<size_t>((first + i) % rows) * row + head + d]);
        out[d] = s * norm;
    }
}

// The 8 experts with the highest probability (ties: the lower number) and their probabilities divided by the sum of the 8. One token per workgroup.
G4_KERNEL void g4_route(const float* logits, int* ids, float* weights, int n_expert) {
    if (threadIdx.x) return;
    const int t = blockIdx.x;
    const float* l = logits + static_cast<size_t>(t) * n_expert;
    int id[8];
    for (int k = 0; k < 8; ++k) {
        int at = -1;
        for (int e = 0; e < n_expert; ++e) {
            bool taken = false;
            for (int j = 0; j < k; ++j) taken |= id[j] == e;
            if (!taken && (at < 0 || l[e] > l[at])) at = e;
        }
        id[k] = at;
    }
    float sum = 0;
    for (int k = 0; k < 8; ++k) sum += expf(l[id[k]] - l[id[0]]);
    for (int k = 0; k < 8; ++k) {
        ids[t * 8 + k] = id[k];
        weights[t * 8 + k] = expf(l[id[k]] - l[id[0]]) / sum;
    }
}

// h[pair][r] = gelu(gate_r . x) * (up_r . x) for expert ids[pair]; the matrix of an expert holds n_ff gate rows and then n_ff up rows. Grid: (n_ff / 8, tokens * 8).
G4_KERNEL void g4_experts_gate_up(const uint8_t* w, const int* ids, const float* x, float* h, int n_embd, int n_ff) {
    const int r = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32, pair = blockIdx.y, blocks = n_embd / kQ4Elems;
    if (r >= n_ff) return;
    const size_t row_bytes = static_cast<size_t>(blocks) * kQ4Bytes;
    const uint8_t* e = w + static_cast<size_t>(ids[pair]) * 2 * n_ff * row_bytes;
    x += static_cast<size_t>(pair / 8) * n_embd;
    float gate = 0, up = 0;
    row_dot<1>(e + r * row_bytes, x, 0, blocks, lane, &gate);
    row_dot<1>(e + (n_ff + r) * row_bytes, x, 0, blocks, lane, &up);
    gate = wave_sum(gate);
    up = wave_sum(up);
    if (lane == 0) h[static_cast<size_t>(pair) * n_ff + r] = gelu(gate) * up;
}

// out[t][r] = sum over the 8 experts of weight * expert_scale * (down_r . h). Grid: (n_embd / 8, tokens).
G4_KERNEL void g4_experts_down(const uint8_t* w, const float* expert_scale, const int* ids, const float* weights, const float* h, float* out, int n_embd, int n_ff) {
    const int r = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32, t = blockIdx.y, blocks = n_ff / kQ4Elems;
    if (r >= n_embd) return;
    const size_t row_bytes = static_cast<size_t>(blocks) * kQ4Bytes;
    float s = 0;
    for (int k = 0; k < 8; ++k) {
        const int pair = t * 8 + k, e = ids[pair];
        float d = 0;
        row_dot<1>(w + (static_cast<size_t>(e) * n_embd + r) * row_bytes, h + static_cast<size_t>(pair) * n_ff, 0, blocks, lane, &d);
        s += d * weights[pair] * expert_scale[e];
    }
    s = wave_sum(s);
    if (lane == 0) out[static_cast<size_t>(t) * n_embd + r] = s;
}
