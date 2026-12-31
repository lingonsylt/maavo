// Sparse attention (docs/spec, 3.6). 16 query heads in two groups, one key and one value of 256 channels per group and position. An indexer scores blocks of four positions by their pooled keys;
// a token attends to the four positions of its idx_top_blocks best blocks and to the positions behind the last full block, its cells.
#pragma once
#include "decode_flow.h"
#include "decode_seq.h"

// ---------------------------------------------------------------------------------------------
// Norms, rotary positions, and the rows that stay: K, V and the indexer keys. One channel of a vector per thread.

// RMS norm over n channels; v = 0 past them
__device__ __forceinline__ float rms_norm(const Here& me, float v, float w, int n, float eps) { return v * (1.0f / sqrtf(group_sum(me, v * v) / (float)n + eps)) * w; }
// Rotary embedding: turns the pairs of channels (i, i + n_rot / 2)
__device__ __forceinline__ float rotate(const PGlobalW* G, const Here& me, float v, int pos) {
    float* const x = reinterpret_cast<float*>(s_x);
    const int t = me.t, half = G->n_rot / 2;
    x[t] = v;
    lds_sync();
    if (t < half) {
        float theta = (float)rope_pos(pos, t);
        for (int k = 0; k < t; ++k) theta *= G->theta_scale;
        const float c = cosf(theta), s = sinf(theta), a = x[t], b = x[t + half];
        x[t] = a * c - b * s;
        x[t + half] = a * s + b * c;
    }
    lds_sync();
    return x[t];
}
__device__ __forceinline__ uint16_t to_f16(float v) { return __builtin_bit_cast(uint16_t, (f16)v); }
__device__ __forceinline__ float from_f16(uint16_t v) { return (float)__builtin_bit_cast(f16, v); }

// Task b of token n: 0..15 query heads, 16..17 K and V of a group, 18..21 indexer queries, 22 raw indexer key, 23 pooled key of the block that the token completes
constexpr int kKvTasks = 18, kPrepTasks = 24;
__device__ __forceinline__ void prep_task(const PGlobalW* G, const PLayer* Ly, int b, int n, int pos0, const Here& me) {
    const int t = me.t;
    const Seq q = seq_of(G, Ly, pos0, n);
    const PKv& kv = q.st->kv;
    const int pos = q.pos;
    const float eps = G->rms_eps;
    if (b < 16) {
        G->Qn[(size_t)n * kMix + b * 256 + t] = rotate(G, me, rms_norm(me, G->Qf[(size_t)n * 8192 + b * 512 + t], Ly->q_norm[t], 256, eps), pos);
    } else if (b < 18) {
        const int g = b - 16;
        const float k = rotate(G, me, rms_norm(me, G->Kp[(size_t)n * 512 + g * 256 + t], Ly->k_norm[t], 256, eps), pos), v = G->Vp[(size_t)n * 512 + g * 256 + t];
        const int row = kv_row(kv, pos);
        const size_t at = (size_t)row * 512 + g * 256 + t;
        if (t == 0) KVG(1, pos);
        if (Ly->kv_i8) {   // int8 with a scale per row: f16(max / 127)
            float m[2] = {fabsf(k), fabsf(v)};
            wave_max(m);
            lds_sync();
            if (me.lane == 0) { s_sum[me.wave] = m[0]; s_sum[8 + me.wave] = m[1]; }
            lds_sync();
            float km = s_sum[0], vm = s_sum[8];
#pragma unroll
            for (int i = 1; i < 8; ++i) { km = fmaxf(km, s_sum[i]); vm = fmaxf(vm, s_sum[8 + i]); }
            const uint16_t ks = to_f16(km * (1.0f / 127.0f)), vs = to_f16(vm * (1.0f / 127.0f));
            const auto round = [](float x, float d) { return (int8_t)(d > 0.f ? fminf(127.f, fmaxf(-127.f, rintf(x / d))) : 0.f); };
            ((int8_t PK_AS*)kv.K)[at] = round(k, from_f16(ks));
            ((int8_t PK_AS*)kv.V)[at] = round(v, from_f16(vs));
            if (t == 0) { kv.Ks[(size_t)row * 2 + g] = ks; kv.Vs[(size_t)row * 2 + g] = vs; }
        } else {
            ((uint16_t PK_AS*)kv.K)[at] = to_f16(k);
            ((uint16_t PK_AS*)kv.V)[at] = to_f16(v);
        }
    } else if (b < 22) {
        const int h = b - 18;
        const bool in = t < 128;
        const float v = rotate(G, me, rms_norm(me, in ? G->Iq[(size_t)n * 512 + h * 128 + t] : 0.f, in ? Ly->idx_q_norm[t] : 0.f, 128, eps), pos);
        if (in) G->IQn[(size_t)n * 512 + h * 128 + t] = v;
    } else if (b == 22) {
        if (t == 0) KVG(2, pos);
        if (t < 128) kv.idx[(size_t)idx_row(kv, pos) * 128 + t] = to_f16(G->Ik[(size_t)n * 128 + t]);
    } else {
        // mean of the raw keys of the block. Those of this pass are taken from Ik: the task above writes their rows in the same phase.
        const int blk = pos >> 2, from = pos - (n - q.first);
        if (t == 0) { KVG(3, blk * 4 + 3); KVG(6, blk * 4); }
        float s = 0.f;
        if (t < 128) {
            for (int j = 0; j < 4; ++j) {
                const int p = blk * 4 + j;
                const float v = p >= from ? (float)(f16)G->Ik[(size_t)(n - (pos - p)) * 128 + t] : from_f16(kv.idx[(size_t)idx_row(kv, p) * 128 + t]);
                s = j == 0 ? v : s + v;
            }
        }
        const float v = rotate(G, me, rms_norm(me, s * 0.25f, t < 128 ? Ly->idx_k_norm[t] : 0.f, 128, eps), blk * 4);
        if (t < 128) kv.pooled[(size_t)block_row(kv, blk) * 128 + t] = to_f16(v);
    }
    lds_sync();
}
// Full blocks in front of the end of a token at position pos: what the indexer chooses from
__device__ __forceinline__ int full_blocks(int pos) { return (pos + 1) >> 2; }
// Tasks `from` .. `to` - 1 of all tokens, by the grid `me`
template <int NT>
__device__ __forceinline__ void prep_tasks(const PGlobalW* G, const PLayer* Ly, int from, int to, int pos0, const Here& me) {
#pragma unroll 1
    for (int i = me.wg; i < (to - from) * NT; i += me.nwg) {
        const int n = i / (to - from), b = from + i % (to - from);
        if (b == kPrepTasks - 1 && ((token_pos(pos0, n) + 1) & 3) != 0) continue;
        prep_task(G, Ly, b, n, pos0, me);
    }
}
template <int NT>
__device__ __forceinline__ void phase_qsa_prep(const PGlobalW* G, const PLayer* Ly, int pos0, const Here& me) { prep_tasks<NT>(G, Ly, 0, kKvTasks, pos0, me); }

// ---------------------------------------------------------------------------------------------
// Block scores: sum over the four indexer queries of the positive part of query times pooled key. A wave takes every (8 nwg)-th block, eight of them at once, for all tokens of a sequence: with the
// four queries that makes 32 products, and every lane ends up with one. The next eight blocks are on their way meanwhile.
constexpr int kScoreBlocks = 8;
template <int NT>
struct Scorer {
    const PKv& kv;
    const Here& me;
    const int nv, stride;            // blocks, and from one block of the wave to the next
    float PK_AS* const out;          // [n][score_stride] of the first token
    const int out_stride;
    float4 q[NT][4];
    u32x2 raw[2][kScoreBlocks];
    template <int SL>
    __device__ __forceinline__ void load(int b0) {   // past the end the last block again: see decode_flow.h
#pragma unroll
        for (int j = 0; j < kScoreBlocks; ++j) raw[SL][j] = at<u32x2>(kv.pooled, (unsigned)block_row(kv, min(b0 + j * stride, nv - 1)) * 256u + (unsigned)me.lane * 8u);
        issued();
    }
    template <int SL>
    __device__ __forceinline__ void compute(int b0, int tokens) {
#pragma clang fp contract(off)
        const float scale = 1.0f / sqrtf(128.0f);
        float k[kScoreBlocks][4];
#pragma unroll
        for (int j = 0; j < kScoreBlocks; ++j) {
            need(raw[SL][j]);
            const unsigned w[2] = {raw[SL][j].x, raw[SL][j].y};
#pragma unroll
            for (int i = 0; i < 4; ++i) k[j][i] = from_f16((uint16_t)(w[i >> 1] >> (16 * (i & 1))));
        }
        const int mine = b0 + me.lane / 4 * stride;   // block of this lane at the end
#pragma unroll
        for (int n = 0; n < NT; ++n) {
            if (n >= tokens) break;
            Floats<4 * kScoreBlocks> d;
#pragma unroll
            for (int j = 0; j < kScoreBlocks; ++j)
#pragma unroll
                for (int h = 0; h < 4; ++h) d.v[4 * j + h] = __builtin_fmaf(q[n][h].w, k[j][3], __builtin_fmaf(q[n][h].z, k[j][2], __builtin_fmaf(q[n][h].x, k[j][0], q[n][h].y * k[j][1])));
            const float p = fmaxf(lane_sums<5, 1, 0xFFFFFFFFull>(d).v[0], 0.f), p1 = xs(p, 1), p2 = xs(p, 2), p3 = xs(p1, 2);
            const float sum = __builtin_fmaf(p3, scale, __builtin_fmaf(p2, scale, __builtin_fmaf(p1, scale, p * scale)));
            if ((me.lane & 3) == 0 && mine < nv) out[(size_t)n * out_stride + mine] = sum;
        }
    }
    __device__ __forceinline__ void run(int b0, int tokens) {
        const int step = kScoreBlocks * stride;
        load<0>(b0);
        for (;; b0 += 2 * step) {
            load<1>(b0 + step);
            compute<0>(b0, tokens);
            if (b0 + step >= nv) break;
            load<0>(b0 + 2 * step);
            compute<1>(b0 + step, tokens);
            if (b0 + 2 * step >= nv) break;
        }
    }
};
template <int NT>
__device__ __forceinline__ void score_blocks(const PGlobalW* G, const PLayer* Ly, int pos0, const Here& me) {
    float4* const q = reinterpret_cast<float4*>(s_x);   // [n][query][32]
    float4 part[(NT + 1) / 2];
#pragma unroll
    for (int i = 0; i < (NT + 1) / 2; ++i) part[i] = *reinterpret_cast<const float4 PK_AS*>(G->IQn + 4 * min(me.t + 256 * i, NT * 128 - 1));
#pragma unroll
    for (int i = 0; i < (NT + 1) / 2; ++i) if (me.t + 256 * i < NT * 128) q[me.t + 256 * i] = part[i];
    lds_sync();
    const int first = me.wg * 8 + me.wave, waves = me.nwg * 8;
#pragma unroll 1
    for (int r = 0; r < runs(); ++r) {
        const Run run = run_of<NT>(r);
        const Seq sq = seq_of(G, Ly, pos0, run.first + run.count - 1);   // of its last token, which has the most blocks
        const int nv = full_blocks(sq.pos);
        if (nv <= G->idx_top_blocks || first >= nv) continue;
        if (me.t == 0) KVG(5, nv * 4 - 1);
        Scorer<NT> s{sq.st->kv, me, nv, waves, G->scores + (size_t)run.first * G->score_stride, G->score_stride};
#pragma unroll
        for (int n = 0; n < NT; ++n)
#pragma unroll
            for (int h = 0; h < 4; ++h) s.q[n][h] = q[min(run.first + n, NT - 1) * 128 + h * 32 + me.lane];
        s.run(first, run.count);
    }
}

// The `top` best of nv scores, the lower block on ties, in ascending order. Three histogram passes (11, 11 and 10 bits of the key) find the top-th largest key, then the blocks are gathered.
// One workgroup does it in rounds of kRound scores, which stay in registers when there is only one round: up to a context of 32K tokens.
constexpr int kKeyWords = 8, kRound = 1024 * kKeyWords;
__device__ __forceinline__ unsigned order_key(unsigned u) { return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }
struct Selector {
    const float PK_AS* const scores;
    const int nv;
    const Here& me;
    unsigned key[kKeyWords][4];      // thread t has the scores 4 t .. 4 t + 3 of every 1024; 0: past the end
    __device__ __forceinline__ int block(int round, int j) const { return round * kRound + j * 1024 + me.t * 4; }
    __device__ __forceinline__ void load(int round) {
        u32x4 w[kKeyWords];
#pragma unroll
        for (int j = 0; j < kKeyWords; ++j) w[j] = at<u32x4>(scores, (unsigned)min(block(round, j), (nv - 1) & ~3) * 4u);
        issued();
#pragma unroll
        for (int j = 0; j < kKeyWords; ++j) {
            const unsigned u[4] = {w[j].x, w[j].y, w[j].z, w[j].w};
            const int b = block(round, j);
#pragma unroll
            for (int c = 0; c < 4; ++c) key[j][c] = b + c < nv ? order_key(u[c]) : 0u;
        }
    }
};
// v: the sum over the lanes before this one; returns the sum of the wave
__device__ __forceinline__ int wave_scan(int& v, int lane) {
    int before = 0, all = v;
#pragma unroll
    for (int m = 1; m <= 16; m <<= 1) {
        const int o = xs(all, m);
        if (lane & m) before += o;
        all += o;
    }
    v = before;
    return all;
}
__device__ __forceinline__ void select_top(const float PK_AS* scores, int nv, int top, int PK_AS* sel, int PK_AS* nsel, const Here& me) {
    const int t = me.t, w = me.wave, rounds = (nv + kRound - 1) / kRound;
    int* const hist = reinterpret_cast<int*>(s_x);   // [2048]
    int* const wc = hist + 2048;                     // [2][kKeyWords][8] counts of the waves, of two rounds in turn
    int* const hit = reinterpret_cast<int*>(s_sum);  // bin with the top-th key, keys above it
    Selector s{scores, nv, me};
    s.load(0);
    unsigned prefix = 0;
    int left = top;                                  // to find at or below the bins that match the prefix
#pragma unroll 1
    for (int pass = 0; pass < 3; ++pass) {
        const int shift = pass == 0 ? 21 : pass == 1 ? 10 : 0, width = pass == 2 ? 10 : 11;
#pragma unroll
        for (int i = 0; i < 8; ++i) hist[t + 256 * i] = 0;
        lds_sync();
#pragma unroll 1
        for (int r = 0; r < rounds; ++r) {
            if (rounds > 1) s.load(r);
#pragma unroll
            for (int j = 0; j < kKeyWords; ++j)
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const unsigned k = s.key[j][c];
                    if (k && (pass == 0 || (k >> (shift + width)) == prefix)) atomicAdd(&hist[(k >> shift) & ((1u << width) - 1u)], 1);
                }
        }
        lds_sync();
        // thread t has the bins 8 b .. 8 b + 7, b = 255 - t: the threads before it have the keys above
        const int b = 255 - t;
        int c[8], sum = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) { c[i] = hist[8 * b + i]; sum += c[i]; }
        int above = sum;
        const int all = wave_scan(above, me.lane);
        lds_sync();
        if (me.lane == 0) wc[w] = all;
        lds_sync();
#pragma unroll
        for (int i = 0; i < 7; ++i) { const int o = wc[i]; if (i < w) above += o; }
        if (above < left && above + sum >= left) {
            int bin = 8 * b;
#pragma unroll
            for (int i = 7; i >= 0; --i) {
                if (above + c[i] >= left) { bin = 8 * b + i; break; }
                above += c[i];
            }
            hit[0] = bin;
            hit[1] = above;
        }
        lds_sync();
        left -= hit[1];
        prefix = (prefix << width) | (unsigned)hit[0];
        lds_sync();
    }
    // `left` keys equal to the threshold are taken, the first ones
    int over = 0, ties = 0;   // keys above and at the threshold in front
#pragma unroll 1
    for (int r = 0; r < rounds; ++r) {
        if (rounds > 1) s.load(r);
        int n[kKeyWords], all[kKeyWords];   // above | at << 16
#pragma unroll
        for (int j = 0; j < kKeyWords; ++j) {
            n[j] = 0;
#pragma unroll
            for (int c = 0; c < 4; ++c) n[j] += s.key[j][c] > prefix ? 1 : s.key[j][c] == prefix ? 1 << 16 : 0;
            all[j] = wave_scan(n[j], me.lane);
        }
        int* const now = wc + (r & 1) * 8 * kKeyWords;   // the next round writes the other counts: no second barrier
        if (me.lane == 0) {
#pragma unroll
            for (int j = 0; j < kKeyWords; ++j) now[8 * j + w] = all[j];
        }
        lds_sync();
#pragma unroll
        for (int j = 0; j < kKeyWords; ++j) {
            int before = n[j], word = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) { const int o = now[8 * j + i]; if (i < w) before += o; word += o; }
            int gt = over + (before & 0xFFFF), eq = ties + (before >> 16);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const unsigned k = s.key[j][c];
                if (k > prefix || (k == prefix && eq < left)) sel[gt + min(eq, left)] = s.block(r, j) + c;
                if (k > prefix) ++gt;
                else if (k == prefix) ++eq;
            }
            over += word & 0xFFFF;
            ties += word >> 16;
        }
    }
    lds_sync();
    if (t == 0) *nsel = over + min(ties, left);
}

// ---------------------------------------------------------------------------------------------
// The input phase. q, k and v read 20 MB; the indexer reads little, but takes four steps that wait for each other: its projections, their norms and the rows that stay, the scores, the choice of the blocks.
// So a part of the grid does it from beginning to end while the others compute q, k and v.
// Workgroups of the indexer when a token chooses from `blocks` blocks: about as many as let it finish with the others. Between 14 and 22 of 50 workgroups the time of the phase is the same.
__device__ __forceinline__ int choosers(int blocks, int nwg) { return min(max(14, blocks >> 9), nwg / 2); }
// us: their grid. choose: a later phase wants the blocks
template <int NT>
__device__ __forceinline__ void choose_blocks(const PGlobalW* G, const PLayer* Ly, int pos0, unsigned tag, int most, bool choose, const Here& us, Gate& gate) {
    const PlainJob<NT, 2> idx{{plain_mat(Ly->idx_k, G->Ik, 128), plain_mat(Ly->idx_q, G->Iq, 512)}};
    constexpr int DEP = NT > 2 ? 3 : 4;   // the activations of a step are 8 registers per token
    float_flow<true, kE, NT, 2, DEP>(idx, G->a_f32, kE, us, us.wg, us.nwg, gate);
    Meet meet{counters(G, tag, 0), us, gate};
    if (!meet.next()) return;
    prep_tasks<NT>(G, Ly, kKvTasks, kPrepTasks, pos0, us);
    if (!choose) return;
    const int top = G->idx_top_blocks;
    if (most > top) {
        if (!meet.next()) return;
        score_blocks<NT>(G, Ly, pos0, us);
        if (!meet.next()) return;
    }
    if (us.wg >= NT) return;
    const int n = us.wg, nv = full_blocks(token_pos(pos0, n));
    int PK_AS* const sel = G->sel + (size_t)n * kSelStride;
    if (nv > top) select_top(G->scores + (size_t)n * G->score_stride, nv, top, sel, G->nsel + n, us);
    else {                       // no more blocks than it may select: it takes all
        for (int i = us.t; i < nv; i += 256) sel[i] = i;
        if (us.t == 0) G->nsel[n] = nv;
    }
}
template <int NT, class T>
__device__ __forceinline__ void phase_qsa_in(const PGlobalW* G, const PLayer* Ly, int pos0, unsigned tag, bool choose, const Here& me, Gate& gate) {
    int most = 0;
#pragma unroll
    for (int n = 0; n < NT; ++n) most = max(most, full_blocks(token_pos(pos0, n)));
    const int c = choosers(choose ? most : 0, me.nwg), m = me.nwg - c, p = me.wg - max(first_lone(G), c);   // workers that have a WGP for themselves get what is left over
    if (me.wg < c) choose_blocks<NT>(G, Ly, pos0, tag, most, choose, {me.wg, c, me.wave, me.lane, me.t}, gate);
    else {
        const PlainJob<NT, 3> qkv{{plain_mat(Ly->q, G->Qf, 8192), plain_mat(Ly->k, G->Kp, 512), plain_mat(Ly->v, G->Vp, 512)}};
        dense_flow<T, kE, NT, 2, NT == 1 ? 4 : 3>(qkv, G->xq_a, G->xm_a, me, p < 0 ? p + m : p, m, gate);
    }
}

// ---------------------------------------------------------------------------------------------
// Attention. A unit is a chunk of a token's cells for the 8 heads of a group: it leaves maximum and sum of the weights of every head, and their weighted sums of the values. Behind a grid barrier
// one wave per 32 channels of a head merges the chunks.
//
// A unit goes in rounds of kCells cells, and a wave requests everything it needs for a round at once.
constexpr int kMinChunk = 32;                      // cells of a chunk at least
constexpr int kCells = 88;                         // cells of a round: a whole unit of this model (at most 2051 cells in 24 chunks)
constexpr int kKeyCells = kCells / 8;              // a wave scores every eighth cell, 8 channels per lane,
constexpr int kValueCells = kCells / 2;            // and a thread sums over every other cell, 2 channels
static_assert(kKeyCells <= 32 && kValueCells <= 64 && kValueCells % 4 == 0 && kCells <= 96);
static_assert(kAttnChunks <= 32, "the merge holds a chunk per lane");

// The cells of a token: the positions of its selected blocks in ascending order, then those behind the last full block
struct Cells {
    const int PK_AS* sel;
    int chosen, tail;     // cells in selected blocks; position of the first one behind them
    __device__ __forceinline__ int operator[](int c) const {
        const int block = sel[max(min(c, chosen - 1), 0) >> 2];
        return c < chosen ? block * 4 + (c & 3) : tail + (c - chosen);
    }
};
// Chunks per group of the tokens, and the first unit of every token. A function of the token's position only: all workgroups make the same plan, and a token gets the same bits in every window and
// on every grid. The cells it counts are the most the token can have: the selection may hold fewer blocks.
template <int NT>
struct AttnPlan {
    int cells[NT], chunks[NT], first[NT + 1];
    __device__ __forceinline__ AttnPlan(const PGlobalW* G, int pos0) {
        first[0] = 0;
#pragma unroll
        for (int n = 0; n < NT; ++n) {
            const int pos = token_pos(pos0, n), nv = full_blocks(pos);
            cells[n] = min(nv, G->idx_top_blocks) * 4 + (pos + 1 - nv * 4);
            chunks[n] = max(1, min((cells[n] + kMinChunk - 1) / kMinChunk, kAttnChunks));
            first[n + 1] = first[n] + 2 * chunks[n];
        }
    }
};

// What a wave needs from memory for a round
template <bool I8>
struct AttnLoads {
    static constexpr unsigned ES = I8 ? 1 : 2, RB = 512 * ES;         // bytes of an element, of a row
    using Key = std::conditional_t<I8, u32x2, u32x4>;                 // 8 channels
    using Value = std::conditional_t<I8, unsigned short, unsigned>;   // 2 channels
    Key key[kKeyCells];
    u32x4 query[8][2];
    unsigned value[kValueCells];
    f16 key_scale, value_scale[3];                                    // of the int8 rows, a cell per lane
    // Cells from .. from + count - 1 of token n for the heads of group g
    __device__ __forceinline__ AttnLoads(const PGlobalW* G, const PKv& kv, const Cells& cells, int from, int count, int n, int g, const Here& me) {
        // Offset of the row of a cell. An empty place takes the first cell of the round: it gets weight 0, and any other row may hold anything (0 x NaN is NaN).
        const auto row = [&](int i) { return (unsigned)kv_row(kv, cells[from + (i < count ? i : 0)]) * RB; };
        const unsigned rk = row(min(me.lane, kKeyCells - 1) * 8 + me.wave), rv[2] = {row(me.lane * 2 + (me.wave >> 2)), row(min(me.lane + 32, kValueCells - 1) * 2 + (me.wave >> 2))};
        unsigned rs[3];
        if constexpr (I8) {
#pragma unroll
            for (int i = 0; i < 3; ++i) rs[i] = row(min(me.lane + 32 * i, kCells - 1));
        }
        const char PK_AS *const K = pin((const char PK_AS*)kv.K + g * 256 * ES), *const V = pin((const char PK_AS*)kv.V + g * 256 * ES);
        const float PK_AS* const Q = pin(G->Qn + (size_t)n * kMix + g * 2048);
        const unsigned kc = (unsigned)me.lane * 8 * ES, vc = (unsigned)(me.t & 127) * 2 * ES;
#pragma unroll
        for (int j = 0; j < kKeyCells; ++j) key[j] = at<Key>(K, (unsigned)lane_of((int)rk, j) + kc);
        if constexpr (I8) key_scale = at<f16>(kv.Ks + g, rk / (RB / 4));
#pragma unroll
        for (int h = 0; h < 8; ++h)
#pragma unroll
            for (int i = 0; i < 2; ++i) query[h][i] = at<u32x4>(Q + h * 256 + i * 4, (unsigned)me.lane * 32);
#pragma unroll
        for (int j = 0; j < kValueCells; ++j) value[j] = at<Value>(V, (unsigned)lane_of((int)rv[j >> 5], j & 31) + vc);
        if constexpr (I8) {
#pragma unroll
            for (int i = 0; i < 3; ++i) value_scale[i] = at<f16>(kv.Vs + g, rs[i] / (RB / 4));
        }
        issued();
    }
};

// Unit u: cells c0 .. c1 - 1 of token n for the heads of group g. Online softmax over its rounds.
template <bool I8>
__device__ __forceinline__ void attn_unit(const PGlobalW* G, const PKv& kv, const Cells& cells, int n, int g, int c0, int c1, int u, const Here& me) {
    const int w = me.wave, lane = me.lane, pair = me.t & 127, half = me.t >> 7;   // the sums: channels 2 pair, 2 pair + 1 of all heads, cells half, half + 2, ..
    float2* const other = reinterpret_cast<float2*>(s_x);       // [8][128] sums of the odd cells
    float* const p = reinterpret_cast<float*>(other + 8 * 128); // [kCells][8] scores, then weights times the scale of the value
    float* const shrink = p + kCells * 8;                       // [8] factor for the sums so far
    const int head = ((lane >> 4) & 1) * 4 + ((lane >> 3) & 1) * 2 + ((lane >> 2) & 1);   // whose score this lane has after the exchange below
    float best = -INFINITY, total = 0.f;                        // wave w: of head w
    float acc[8][2];
#pragma unroll
    for (int h = 0; h < 8; ++h) acc[h][0] = acc[h][1] = 0.f;
#pragma unroll 1
    for (int from = c0; from < c1; from += kCells) {
        const int count = min(kCells, c1 - from);
        AttnLoads<I8> in(G, kv, cells, from, count, n, g, me);

        float q[8][8], score[kKeyCells];
#pragma unroll
        for (int j = 0; j < kKeyCells; ++j) {
            need(in.key[j]);
            if (j == 0) {
#pragma unroll
                for (int k = 0; k < 64; ++k) q[k >> 3][k & 7] = as_f((int)comp4(in.query[k >> 3][(k >> 2) & 1], k & 3));
            }
            float kf[8], v[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) kf[k] = I8 ? (float)(int8_t)(in.key[j][k >> 2] >> (8 * (k & 3))) : from_f16((uint16_t)(in.key[j][k >> 1] >> (16 * (k & 1))));
            const float scale = I8 ? as_f(lane_of(as_i((float)in.key_scale), j)) : 1.0f;
#pragma unroll
            for (int h = 0; h < 8; ++h) {
                float s = 0.f;
#pragma unroll
                for (int k = 0; k < 8; ++k) s += q[h][k] * kf[k];
                v[h] = s * scale;
            }
            // Sums over the wave: three exchanges of halves leave head `head` in every lane, two more finish its sum
#pragma unroll
            for (int b = 4, m = 16; b > 0; b >>= 1, m >>= 1) {
                const bool up = (lane & m) != 0;
#pragma unroll
                for (int k = 0; k < b; ++k) v[k] = pick(up, v[k + b], v[k]) + xs(pick(up, v[k], v[k + b]), m);
            }
            v[0] += xs(v[0], 2);
            v[0] += xs(v[0], 1);
            score[j] = v[0] * (1.0f / 16.0f);
        }
        if ((lane & 3) == 0) {
#pragma unroll
            for (int j = 0; j < kKeyCells; ++j) p[(j * 8 + w) * 8 + head] = score[j];
        }
        lds_sync();
        {   // softmax: wave w has head w
            float e[3], m = best, s = 0.f;
#pragma unroll
            for (int i = 0; i < 3; ++i) {
                const int c = lane + 32 * i;
                e[i] = c < count ? p[min(c, kCells - 1) * 8 + w] : -INFINITY;
                m = fmaxf(m, e[i]);
            }
#pragma unroll
            for (int d = 16; d > 0; d >>= 1) m = fmaxf(m, xs(m, d));
#pragma unroll
            for (int i = 0; i < 3; ++i) {
                const int c = lane + 32 * i;
                const float x = c < count ? expf(e[i] - m) : 0.f;
                s += x;
                if (c < kCells) p[c * 8 + w] = x * (I8 ? (float)in.value_scale[i] : 1.0f);
            }
#pragma unroll
            for (int d = 16; d > 0; d >>= 1) s += xs(s, d);
            const float f = expf(best - m);
            total = total * f + s;
            best = m;
            if (lane == 0) shrink[w] = f;
        }
        lds_sync();
        if (from > c0) {
#pragma unroll
            for (int h = 0; h < 8; ++h) { const float f = shrink[h]; acc[h][0] *= f; acc[h][1] *= f; }
        }
#pragma unroll
        for (int j4 = 0; j4 < kValueCells; j4 += 4) {
            float4 pw[4][2];   // the weights of four cells are read together: one wait
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int k = 0; k < 2; ++k) pw[j][k] = *reinterpret_cast<const float4*>(p + ((j4 + j) * 2 + half) * 8 + 4 * k);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const unsigned r = in.value[j4 + j];
                const float v[2] = {I8 ? (float)(int8_t)(r & 0xFFu) : from_f16((uint16_t)(r & 0xFFFFu)), I8 ? (float)(int8_t)((r >> 8) & 0xFFu) : from_f16((uint16_t)(r >> 16))};
                const float x[8] = {pw[j][0].x, pw[j][0].y, pw[j][0].z, pw[j][0].w, pw[j][1].x, pw[j][1].y, pw[j][1].z, pw[j][1].w};
#pragma unroll
                for (int h = 0; h < 8; ++h) { acc[h][0] += x[h] * v[0]; acc[h][1] += x[h] * v[1]; }
            }
        }
        if (half == 1 && from + kCells >= c1) {
#pragma unroll
            for (int h = 0; h < 8; ++h) other[h * 128 + pair] = make_float2(acc[h][0], acc[h][1]);
        }
        lds_sync();
    }
    float PK_AS* const out = G->apart + (size_t)u * kAttnPart;
    if (lane == 0) { out[w] = best; out[8 + w] = total; }
    if (half == 0) {
#pragma unroll
        for (int h = 0; h < 8; ++h) {
            const float2 o = other[h * 128 + pair];
            *reinterpret_cast<float2 PK_AS*>(out + 16 + h * 256 + 2 * pair) = make_float2(acc[h][0] + o.x, acc[h][1] + o.y);
        }
    }
}
// Channels blk * 32 .. of head h of token n from the S units u0, u0 + 1, ..; gate: the channel's gate in front of the sigmoid
__device__ __forceinline__ void attn_merge(const PGlobalW* G, int n, int h, int blk, int u0, int S, float gate, int lane) {
    const int hh = h & 7, d = blk * 32 + lane;
    float a[kAttnChunks];
#pragma unroll
    for (int k = 0; k < kAttnChunks; ++k) a[k] = G->apart[(size_t)(u0 + min(k, S - 1)) * kAttnPart + 16 + hh * 256 + d];
    const float PK_AS* const mine = G->apart + (size_t)(u0 + min(lane, S - 1)) * kAttnPart + hh;   // lane j: maximum and sum of chunk j
    float m = mine[0];
    const float l = mine[8];
    if (lane >= S) m = -INFINITY;   // an empty chunk has it too, and nothing else that is valid
    float M = m;
#pragma unroll
    for (int i = 16; i > 0; i >>= 1) M = fmaxf(M, xs(M, i));
    const float f = m == -INFINITY ? 0.f : expf(m - M);
    float L = f * (m == -INFINITY ? 0.f : l);
#pragma unroll
    for (int i = 16; i > 0; i >>= 1) L += xs(L, i);
    float A = 0.f;
#pragma unroll
    for (int k = 0; k < kAttnChunks; ++k) {
        const float fk = as_f(lane_of(as_i(f), k));
        A += fk != 0.f ? fk * a[k] : 0.f;
    }
    put_quant(G->xq_b, G->xm_b, kMix, n, h * 8 + blk, quantize((A / L) * sigm(gate)));
}
template <int NT, bool I8>
__device__ __forceinline__ void phase_qsa_attn(const PGlobalW* G, const PLayer* Ly, int pos0, const Here& me, Gate& gate) {
    const AttnPlan<NT> plan(G, pos0);
    int chosen[NT];   // written by the phases before: past the scalar cache
#pragma unroll
    for (int n = 0; n < NT; ++n) chosen[n] = (int)load_now(G->nsel + n) * 4;
    for (int u = me.wg; u < plan.first[NT]; u += me.nwg) {
        int n = 0, S = plan.chunks[0], first = 0, most = plan.cells[0], sel4 = chosen[0];   // selects: an array indexed at run time lies in scratch memory
#pragma unroll
        for (int k = 1; k < NT; ++k)
            if (u >= plan.first[k]) { n = k; S = plan.chunks[k]; first = plan.first[k]; most = plan.cells[k]; sel4 = chosen[k]; }
        const Seq q = seq_of(G, Ly, pos0, n);
        const int g = u - first >= S ? 1 : 0, chunk = (most + S - 1) / S, tail = full_blocks(q.pos) * 4;
        const int c0 = (u - first - g * S) * chunk, c1 = min(sel4 + q.pos + 1 - tail, c0 + chunk);
        if (c0 < c1) attn_unit<I8>(G, q.st->kv, Cells{G->sel + (size_t)n * kSelStride, sel4, tail}, n, g, c0, c1, u, me);
        else if (me.t < 8) G->apart[(size_t)u * kAttnPart + me.t] = -INFINITY;
    }
    if (!gate.next()) return;
    for (int i = me.wave * me.nwg + me.wg; i < NT * 128; i += me.nwg * 8) {   // over the workgroups first
        const int n = i >> 7, h = (i >> 3) & 15, blk = i & 7;
        int S = plan.chunks[0], first = 0;
#pragma unroll
        for (int k = 1; k < NT; ++k) if (k == n) { S = plan.chunks[k]; first = plan.first[k]; }
        attn_merge(G, n, h, blk, first + (h >> 3) * S, S, G->Qf[(size_t)n * 8192 + h * 512 + 256 + blk * 32 + me.lane], me.lane);
    }
}
