// Miss lanes: the MoE phases of a window whose expert cache does not hold every routed expert (MAAVO_LANES = 1, windows of 2..kWMax tokens).
//
// Vector loads of one wave return in the order they were issued, so a wave that reads a missing expert over PCIe stalls on it, however many VRAM loads it issued after it. When the tiles of
// the missing experts are spread over the whole grid, as moe_gu_run / moe_dn_run do, every workgroup stalls and the layer takes the time of the VRAM work plus that of the link. Here a few
// workgroups (the lanes) take the tiles of the missing experts and nothing else, and the others take the resident ones: the layer takes the longer of the two.
//
// PSched, which the host sends with the pass, says which experts are resident and gives free cells to land in. The pointers still come from the expert table, so a wrong bit would cost time, not
// correctness.
//
// Landing: a lane copies the rows it needs into a free cell first and computes from the copy (it is in L2 then). After the pass the cell holds the whole expert and the host only has to publish
// it (engine/expert_cache.h): the expert crosses the link once, not a second time for a refill.
//
// Results are those of moe_gu_run / moe_dn_run bit for bit: rows and tokens are independent, and the partial sums are combined in router order.
#pragma once

__device__ PSched g_sched;        // written by the host before every pass with PTokenW::sched = 1
__device__ __forceinline__ const PSched __attribute__((address_space(4)))* sched_ptr() {   // constant during a pass: address space 4 makes uniform reads scalar loads
    return (const PSched __attribute__((address_space(4)))*)(uintptr_t)&g_sched;
}

__shared__ int s_R;               // the first s_R experts of the union are resident, the others are missing
__shared__ int s_land, s_lnext;   // landing cells taken by the missing experts of the earlier layers; the same including this layer
__shared__ unsigned s_kof[kMaxU]; // byte n: rank of the expert in the top-8 of token n, 0xFF: not routed

template <class P>
__host__ __device__ constexpr int lrow_cx(int cols) {
    const int lanes = (cols / P::BE) * P::LPB;
    return lanes >= 32 ? 5 : lanes >= 16 ? 4 : lanes >= 8 ? 3 : lanes >= 4 ? 2 : lanes >= 2 ? 1 : 0;
}

// build_union_ballot with the resident experts numbered first. on = false: every expert counts as resident.
__device__ __forceinline__ void build_union_lanes(const PGlobalW* G, int ntok, const PLayer* Ly, int il, bool on) {
    static_assert(kMaxU <= 32 && kWMax <= 4, "one wave must cover every route, one word the ranks of an expert");
    if (M76_TM < 32) {
        const int l = M76_TM;
        const auto* Q = sched_ptr();
        unsigned long long rw[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) rw[i] = on ? Q->res[il][i] : ~0ull;
        const bool act = l < ntok * 8;
        const int id = act ? G->ids[l] : -1 - l;
        unsigned peers = (unsigned)__ballot(act);
#pragma unroll
        for (int bit = 0; bit < 8; ++bit) {
            const bool set = (id >> bit) & 1;
            const unsigned ones = (unsigned)__ballot(set);
            peers &= set ? ones : ~ones;
        }
        const int f = __ffs(peers) - 1;
        const bool first = f == l && act;
        const unsigned long long word = id & 128 ? (id & 64 ? rw[3] : rw[2]) : (id & 64 ? rw[1] : rw[0]);
        const bool res = (word >> (id & 63)) & 1;
        const unsigned mr = (unsigned)__ballot(first && res), mm = (unsigned)__ballot(first && !res);
        if (act) {
            const unsigned below = (1u << f) - 1u;
            const int idx = res ? __popc(mr & below) : __popc(mr) + __popc(mm & below);
            s_umap[l] = idx;
            if (first) {
                s_uid[idx] = id;
                unsigned mk = 0;
#pragma unroll
                for (int n = 0; n < kWMax; ++n) if (peers & (255u << (8 * n))) mk |= 1u << n;
                s_umask[idx] = mk;
                s_kof[idx] = 0xFFFFFFFFu;   // before the byte stores below: LDS operations of a wave execute in order
                s_eptr[idx] = ld_expert(G, Ly, id);
            }
            reinterpret_cast<unsigned char*>(s_kof)[idx * 4 + (l >> 3)] = (unsigned char)(l & 7);
        }
        if (l == 0) {
            const int base = il == 0 ? 0 : s_lnext;
            s_U = __popc(mr) + __popc(mm);
            s_R = __popc(mr);
            s_land = base;
            s_lnext = base + __popc(mm);
        }
    }
    __syncthreads();
}

// The calling wave copies nm pieces of n16 16-byte words. Its later loads see the copy: the stores are complete at L2 and the line a neighbour's load may have cached before is dropped.
template <int NM, int N16>
__device__ __forceinline__ void wave_land(const uint8_t PK_AS* const (&src)[NM], uint8_t PK_AS* const (&dst)[NM]) {
    constexpr int NL = (NM * N16 + 31) / 32;
    const int lane = M76_TM & 31;
    u32x4 q[NL];
#pragma unroll
    for (int j = 0; j < NL; ++j) {
        const int i = min(lane + 32 * j, NM * N16 - 1), m = i / N16;
        q[j] = ldx16(src[m] + (size_t)(i - m * N16) * 16);
    }
#pragma unroll
    for (int j = 0; j < NL; ++j) {
        const int i = min(lane + 32 * j, NM * N16 - 1), m = i / N16;
        *reinterpret_cast<u32x4a PK_AS*>(dst[m] + (size_t)(i - m * N16) * 16) = q[j];
    }
    __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "agent");
}

// Landing slot of the m-th missing expert of this layer, null: none left
__device__ __forceinline__ uint8_t PK_AS* land_cell(int m) {
    const auto* Q = sched_ptr();
    const int i = __builtin_amdgcn_readfirstlane(s_land) + m;
    if (i >= Q->nland) return nullptr;
    return (uint8_t PK_AS*)(Q->arena + (unsigned long long)Q->land[i] * 256u);
}
__device__ __forceinline__ int n_lanes(int M) { return M > 0 ? min(sched_ptr()->lanes, (int)gridDim.x / 4) : 0; }

// Gate / up tiles of the missing experts (union index R .. R + M - 1) on the lanes, the last nl workgroups of the grid. xq / xm: the staged activations.
template <class TGU, int NT, int RPW>
__device__ __forceinline__ void moe_gu_lanes(const PGlobalW* G, const PLayer& Ly, const char* tab, int ntok, int R, int M, int nl, const int8_t* xq, const XMeta* xm) {
    constexpr int ROWS = 512, COLS = 2048, LL = lrow_cx<TGU>(COLS), RW = RPW * (32 >> LL), RPT = 8 * RW, TPP = ROWS / RPT;
    constexpr size_t RB = (size_t)(COLS / TGU::BE) * TGU::BB;
    static_assert(RW * RB % 16 == 0, "the rows of a wave are copied in 16-byte words");
    const int wave = (int)(M76_TM >> 5);
    for (int tile = (int)blockIdx.x - ((int)gridDim.x - nl); tile < M * TPP; tile += nl) {
        const int m = tile / TPP, u = R + m, row0 = (tile - m * TPP) * RPT;
        const PExpert ep = s_eptr[u];
        const uint8_t PK_AS* w0[2] = {(const uint8_t PK_AS*)ep.gate, (const uint8_t PK_AS*)ep.up};
        if (uint8_t PK_AS* cell = land_cell(m)) {
            const size_t at = (size_t)(row0 + wave * RW) * RB;
            const uint8_t PK_AS* from[2] = {w0[0] + at, w0[1] + at};
            uint8_t PK_AS* c[2] = {cell + Ly.xrng->off[0], cell + Ly.xrng->off[1]};
            uint8_t PK_AS* to[2] = {c[0] + at, c[1] + at};
            wave_land<2, (int)(RW * RB / 16)>(from, to);
            w0[0] = c[0];
            w0[1] = c[1];
        }
        const uint8_t* wb[2] = {(const uint8_t*)w0[0], (const uint8_t*)w0[1]};
        SwigluEpN e{G->moe_h + (size_t)u * kWMax * 512, ROWS, ntok};
        WGEMV(TGU, NT, RPW, 2, (wb, RB, xq, xm, COLS, ntok, ROWS, LL, 2, row0, tab, e, IdentityRemap(), -1, umask_of<NT>(u)));
    }
}

// Gate / up phase: resident experts on the first workgroups, missing ones on the lanes
template <class TGU, int NT, int RPW>
__device__ __forceinline__ void moe_gu_split(const PGlobalW* G, const PLayer& Ly, const char* tab, int R, int M) {
    constexpr int ROWS = 512, COLS = 2048, LL = lrow_cx<TGU>(COLS), RPT = 8 * RPW * (32 >> LL), TPP = ROWS / RPT;
    constexpr size_t RB = (size_t)(COLS / TGU::BE) * TGU::BB;
    stage_x(G->xq_a, (const XMeta*)G->xm_a, COLS, 2 * NT);
    const int8_t* xq = reinterpret_cast<const int8_t*>(s_x);
    const XMeta* xm = reinterpret_cast<const XMeta*>(s_x + xq_bytes(COLS, 2 * NT));
    const int nl = n_lanes(M), nr = (int)gridDim.x - nl, wg = blockIdx.x;
    if (wg >= nr) {
        moe_gu_lanes<TGU, NT, RPW>(G, Ly, tab, NT, R, M, nl, xq, xm);
    } else if constexpr (NT <= MAAVO_PIPE_GU_MAXN) {
        gemv_pipe<TGU, NT, RPW, 2, kChOf<TGU>>(GuTF{s_eptr, G->moe_h, TPP, RPT, NT}, wg, R * TPP, nr, RB, xq, xm, COLS, NT, ROWS, LL, tab);
    } else {
        for (int tile = wg; tile < R * TPP; tile += nr) {
            const int u = tile / TPP;
            const PExpert ep = s_eptr[u];
            const uint8_t* wb[2] = {(const uint8_t*)ep.gate, (const uint8_t*)ep.up};
            SwigluEpN e{G->moe_h + (size_t)u * kWMax * 512, ROWS, NT};
            WGEMV(TGU, NT, RPW, 2, (wb, RB, xq, xm, COLS, NT, ROWS, LL, 2, (tile - u * TPP) * RPT, tab, e, IdentityRemap(), -1, umask_of<NT>(u)));
        }
    }
}

// Partial sums of one expert's down projection by (token n, rank k of the expert in the token's top-8): pr[(n * 8 + k) * stride + row - row0]
template <int NT>
struct DnPair {
    float* pr;
    int row0, stride;
    int k[NT];
    __device__ __forceinline__ DnPair(float* p, int r0, int st, int u) : pr(p), row0(r0), stride(st) {
        const unsigned f = (unsigned)__builtin_amdgcn_readfirstlane(s_kof[u]);
#pragma unroll
        for (int n = 0; n < NT; ++n) k[n] = (int)((f >> (8 * n)) & 255u);
    }
    __device__ __forceinline__ void store(int row, int n, const float (&v)[1]) const { if (k[n] < 8) pr[(size_t)(n * 8 + k[n]) * stride + (row - row0)] = v[0]; }
};

// First half of the down phase. The lanes compute the partial sums of the missing experts into global memory (G->moe_h: its hidden vectors were quantized by the GQ phase and are dead). Every
// other workgroup computes the resident experts of all its tiles into LDS at once. dn_combine finishes after the grid barrier the lanes' sums need.
constexpr int kDnRows = 8;   // rows per tile
template <int NT> __host__ __device__ constexpr int dn_tile_floats() { return NT * 8 * kDnRows; }
constexpr int kDnTiles = 15;   // tiles of a workgroup: enough for 18 or more of them beside the lanes (n_lanes, and the host refuses grids below kLaneMinWg)
// The sums lie at the end of the staging buffer: the shared expert's down projection, which runs between the two halves, stages its activations at the start.
static_assert(kDnTiles * dn_tile_floats<kWMax>() * 4 + kWMax * 2 * (512 + 16 * 8) <= kXStage, "partial sums and staged activations overlap");
template <int NT> __device__ __forceinline__ float* dn_part() { return reinterpret_cast<float*>(s_x + kXStage) - kDnTiles * dn_tile_floats<NT>(); }
template <class TD, int NT, int RPW>
__device__ __forceinline__ void moe_dn_part(const PGlobalW* G, const PLayer& Ly, const char* tab, int R, int M, int nl) {
    constexpr int ROWS = 2048, COLS = 512, LL = lrow_cx<TD>(COLS), RPT = RPW * (32 >> LL);
    constexpr size_t RB = (size_t)(COLS / TD::BE) * TD::BB;
    static_assert(RPT == kDnRows && RPT * RB % 16 == 0, "one wave computes the 8 rows of a tile and copies them in 16-byte words");
    const int w = (int)(M76_TM >> 5), wg = blockIdx.x, nr = (int)gridDim.x - nl;
    const auto dn = [&](const uint8_t* wb0, int u, int row0, const DnPair<NT>& e) {
        const uint8_t* wb[1] = {wb0};
        WGEMV(TD, NT, RPW, 1, (wb, RB, G->xq_hq + (size_t)u * kWMax * 2 * 512, (const XMeta*)G->xm_hq + (size_t)u * kWMax * 2 * 16, COLS, NT, ROWS, LL, 2, row0, tab, e, IdentityRemap(), 0, umask_of<NT>(u)));
    };
    if (wg < nr) {
        float* pr = dn_part<NT>();
        const int cnt = (ROWS / RPT - wg + nr - 1) / nr;
        for (int j = 0, u = w; j < cnt && u < R;) {   // (tile, expert) pairs dealt over the waves; fewer than 8 experts use as many waves
            const int row0 = (wg + j * nr) * RPT;
            dn((const uint8_t*)s_eptr[u].down, u, row0, DnPair<NT>(pr + j * dn_tile_floats<NT>(), row0, RPT, u));
            u += min(R, 8);
            if (u >= R) { u -= R; ++j; }
        }
        return;
    }
    for (int i = (wg - nr) + w * nl; i < M * (ROWS / RPT); i += 8 * nl) {
        const int m = i / (ROWS / RPT), u = R + m, row0 = (i - m * (ROWS / RPT)) * RPT;
        const uint8_t PK_AS* from = (const uint8_t PK_AS*)s_eptr[u].down;
        if (uint8_t PK_AS* cell = land_cell(m)) {
            uint8_t PK_AS* c = cell + Ly.xrng->off[2];
            const uint8_t PK_AS* a[1] = {from + (size_t)row0 * RB};
            uint8_t PK_AS* b[1] = {c + (size_t)row0 * RB};
            wave_land<1, (int)(RPT * RB / 16)>(a, b);
            from = c;
        }
        dn((const uint8_t*)from, u, row0, DnPair<NT>(G->moe_h, 0, ROWS, u));
    }
}
// Second half: one wave per tile adds the partial sums in router order
template <int NT>
__device__ __forceinline__ void moe_dn_combine(const PGlobalW* G, int R, int M, int nl) {
    constexpr int ROWS = 2048;
    const int w = (int)(M76_TM >> 5), n = (M76_TM >> 3) & 3, r = M76_TM & 7, wg = blockIdx.x, nr = (int)gridDim.x - nl;
    if (wg >= nr || n >= NT) return;
    const float* pr = dn_part<NT>();
    for (int j = w; wg + j * nr < ROWS / kDnRows; j += 8) {
        const int row = (wg + j * nr) * kDnRows + r;
        float acc = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int q = n * 8 + k;
            const float p = M == 0 || s_umap[q] < R ? pr[j * dn_tile_floats<NT>() + q * kDnRows + r] : G->moe_h[(size_t)q * ROWS + row];
            acc += G->wts[q] * p;
        }
        G->routed[(size_t)n * kE + row] = acc;
    }
}
