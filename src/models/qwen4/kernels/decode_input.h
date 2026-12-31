// What a pass begins with: the embeddings of its tokens. And the first phase of a window pass, which takes over what the host gives (PInputs).
#pragma once
#include "decode_hc.h"
#include "decode_seq.h"
#include "table_write.h"

__device__ __forceinline__ const PMtp* mtp_of(const PGlobalW* G) { return CONST_MEM(PMtp, G->mtp); }

// Elements ch[] of a row of token embeddings, bit for bit what the host's dequantizer gives (src/core/quant/dequant.cpp: no fma)
template <int N>
__device__ __forceinline__ void embedding(int type, const uint8_t PK_AS* row, const int (&ch)[N], float (&v)[N]) {
#pragma clang fp contract(off)
    if (type == 13) {          // Q5_K
#pragma unroll
        for (int m = 0; m < N; ++m) {
            const uint8_t PK_AS* b = row + (ch[m] >> 8) * PolQ5_K::BB;
            const int i = ch[m] & 255, sub = i >> 5, l = i & 31;
            float sc, mn;
            sub_scales(*(const u32x4 PK_AS*)b, sub, sc, mn);
            v[m] = sc * (float)(((b[48 + (i >> 6) * 32 + l] >> (4 * (sub & 1))) & 15) + 16 * ((b[16 + l] >> sub) & 1)) - mn;
        }
    } else if (type == 8) {    // Q8_0
#pragma unroll
        for (int m = 0; m < N; ++m) {
            const uint8_t PK_AS* b = row + (ch[m] >> 5) * 34;
            v[m] = (float)(int8_t)b[2 + (ch[m] & 31)] * h2f(*(const uint16_t PK_AS*)b);
        }
    } else {                   // IQ4_NL
#pragma unroll
        for (int m = 0; m < N; ++m) {
            const uint8_t PK_AS* b = row + (ch[m] >> 5) * 18;
            const int l = ch[m] & 31;
            v[m] = h2f(*(const uint16_t PK_AS*)b) * (float)kIQ4NL[(b[2 + (l & 15)] >> (l < 16 ? 0 : 4)) & 15];
        }
    }
}

#if !DRAFT
// The residual streams of every token: its embedding in each of them, or what the host says is behind the last block. The rows of the drafts of the chain before the pass are on the device, so the host
// can launch the pass as soon as it knows their number.
// The other workgroups bring the expert tables up to date.
template <int NT>
__device__ __forceinline__ void phase_input(const PGlobalW* G, const Here& me) {
    constexpr int kParts = 2, C = kE / (kParts * 256);     // workgroups per token, channels per thread
    static_assert(C == 4 && kParts * kWMax < kMinWg);
    const PInputs PK_AS* const in = G->in;
    if (const float PK_AS* const h = pin(s_tok.behind)) {
        const int c = (me.wg * 256 + me.t) * 4;
        if (c < kHD) *(float4 PK_AS*)(G->Hb + c) = *(const float4 PK_AS*)(h + c);
        return;
    }
    if (me.wg < kParts * NT) {
        const int n = me.wg / kParts, d = n - (NT - uniform(s_tok.drafts)), c = (me.wg % kParts * 256 + me.t) * C;
        float v[C];
        if (d >= 0) {
            const PMtp* M = mtp_of(G);
            const int ch[C] = {c, c + 1, c + 2, c + 3};
            embedding(uniform(M->emb_type), M->emb + (size_t)uniform(M->d_row[d]) * M->emb_row, ch, v);
        } else {
            const float4 x = *(const float4 PK_AS*)&in->emb[n][c];
            v[0] = x.x; v[1] = x.y; v[2] = x.z; v[3] = x.w;
        }
#pragma unroll
        for (int s = 0; s < kHC; ++s) *(float4 PK_AS*)(G->Hb + ((size_t)n * kHC + s) * kE + c) = make_float4(v[0], v[1], v[2], v[3]);
        return;
    }
    const int id = (me.wg - kParts * NT) * 256 + me.t, stride = (me.nwg - kParts * NT) * 256;
    if (uniform(s_tok.sched))
        for (int i = id; i < (int)sizeof(PSched) / 4; i += stride) ((unsigned PK_AS*)G->sched)[i] = ((const unsigned PK_AS*)&in->sched)[i];
    write_table((const unsigned long long*)s_tok.table, uniform(s_tok.ntable), id, stride);
}
#endif
