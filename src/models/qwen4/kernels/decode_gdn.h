// Gated delta net, the token mixer of the recurrent blocks (docs/spec, 3.5). The state after every token of the pass goes to a ring of snapshots, so taking tokens back costs nothing.
#pragma once
#include "decode_flow.h"
#include "decode_seq.h"

// Rows of the input projection: the first kCD (q, k and v) pass a causal convolution over the last three positions and silu, the rest is the gate of the output.
// The convolution state in front of the first token of a sequence comes from memory, the values of the later ones are in the lanes next to each other.
template <int N>
struct ConvJob {
    struct Aux { float4 w; float3 s; };
    const uint8_t PK_AS* m;
    int nrow;
    float PK_AS *z, *u;
    const float PK_AS* cw;
    int j = 0;                     // of the lane's token: its place in its sequence,
    const float PK_AS* in = nullptr;   // the state in front of the sequence,
    float PK_AS* out = nullptr;        // and the one after the token
    __device__ __forceinline__ ConvJob(const PGlobalW* G, const PLayer* Ly, int pos0, int lane)
        : m(pin((const uint8_t PK_AS*)Ly->qkvz.w)), nrow(Ly->qkvz.rows), z(pin(G->z)), u(pin(G->u)), cw(pin(Ly->conv1d)) {
#pragma unroll
        for (int n = 0; n < N; ++n) {
            const Seq q = seq_of(G, Ly, pos0, n), f = seq_of(G, Ly, pos0, q.first);
            const float PK_AS* const front = pin(f.st->gdn_conv + (size_t)f.slot(1) * kCSlot);
            float PK_AS* const behind = pin(q.st->gdn_conv + (size_t)q.slot(0) * kCSlot);
            const bool mine = min(Grid<N, 1>::token(lane), N - 1) == n;   // lanes without a token load too
            j = mine ? n - q.first : j;
            in = mine ? front : in;
            out = mine ? behind : out;
        }
    }
    __device__ __forceinline__ int rows() const { return nrow; }
    __device__ __forceinline__ const uint8_t PK_AS* addr(int row, int rb) const { return m + (size_t)row * rb; }
    __device__ __forceinline__ void load(int row0, int i, int, Aux& x) const {
        const int r = (row0 < kCD ? row0 : 0) + i;
        x.w = at<float4>(cw, byte_off((unsigned)r * 16));
        x.s = *reinterpret_cast<const float3 PK_AS*>(in + r * 3);
    }
    // The value of the token K before the lane's
    template <int K>
    __device__ __forceinline__ static float before(float x) {
        if constexpr (N > 4) {
            constexpr auto from = [](int n) { return (unsigned)(n > K ? n - K : 0) << (3 * n); };   // lane n of eight takes lane max(n - K, 0)
            return as_f((int)__builtin_amdgcn_mov_dpp8((unsigned)as_i(x), from(0) | from(1) | from(2) | from(3) | from(4) | from(5) | from(6) | from(7)));
        } else {
            constexpr int QUAD = K == 1 ? 0x90 : K == 2 ? 0x40 : 0x00;   // the same for four
            return as_f(__builtin_amdgcn_update_dpp(0, as_i(x), QUAD, 0xF, 0xF, false));
        }
    }
    __device__ __forceinline__ void store(int row0, int i, int n, float x, const Aux& a) const {
        if (row0 >= kCD) { put(z, byte_off((unsigned)(n * kMix + row0 - kCD + i) * 4), x); return; }
        const int r = row0 + i;
        float s0 = a.s.x, s1 = a.s.y, s2 = a.s.z;
        if constexpr (N > 1) {
            const float in1 = s1, in2 = s2;
            s0 = pick(j == 1, in1, pick(j == 2, in2, s0));
            s1 = pick(j == 1, in2, s1);
            s2 = pick(j > 0, before<1>(x), in2);
            if constexpr (N > 2) s1 = pick(j > 1, before<2>(x), s1);
            if constexpr (N > 3) s0 = pick(j > 2, before<3>(x), s0);
        }
        float sum = 0.f;
        sum += a.w.x * s0;
        sum += a.w.y * s1;
        sum += a.w.z * s2;
        sum += a.w.w * x;
        put(u, byte_off((unsigned)(n * kCD + r) * 4), silu(sum));
        *reinterpret_cast<float3 PK_AS*>(out + r * 3) = make_float3(s1, s2, x);
    }
};
// The state update of a head needs q, k and v, two thirds of the input projection, and only at its end the gate. There are fewer heads than workgroups. So the workgroups with a head begin with the update as
// soon as q, k and v are there, while the others compute the last rows of the gate, and no barrier stands between the two phases. What is done is counted in line 0 of the counters of the update.
constexpr bool gdn_flows(int nt) { return nt > 1; }   // one token: too short for tickets, they cost more than they save
constexpr int kLateRows = 3072;      // of the gate: about as many as fit into the time of an update
struct GdnDeal {
    int late_workers, late_place;    // workgroups for the late rows, and which of them this one is: those without a head, all if there are not enough
    int head;                        // the first head of this one, every me.nwg-th further one is its own too
    bool split;
    __device__ __forceinline__ GdnDeal(const PGlobalW* G, const Here& me) {
        const int heads = runs() * kNV, rest = me.nwg - heads;
        split = rest >= 8;
        late_workers = split ? rest : me.nwg;
        late_place = place_of(G, me, me.nwg);
        head = !split ? me.wg : late_place >= rest ? late_place - rest : heads;
    }
    __device__ __forceinline__ bool late() const { return late_place < late_workers; }
    __device__ __forceinline__ bool has_head() const { return head < runs() * kNV; }
};
struct GdnReady {
    unsigned PK_AS* const count;     // waves that have done with: q, k, v, beta and alpha; the late rows
    Gate& gate;
    const int lane;
    __device__ __forceinline__ GdnReady(const PGlobalW* G, unsigned tag, Gate& g, const Here& me) : count(counters(G, tag, 0)), gate(g), lane(me.lane) {}
    __device__ __forceinline__ void add(int k) const {
        stores_done();
        if (lane == 0) __hip_atomic_fetch_add((unsigned*)count + k, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    // If the wave gives up, the phase goes on with what is there and reports it at its end
    __device__ __forceinline__ void wait(int k, int workers) const {
        if (gate.ok) gate.ok = wait_until(gate.c, lane, [&] { return load_now(count + k) >= (unsigned)workers * 8; });
    }
};
template <int N>
struct EarlyJob : ConvJob<N> {
    const GdnReady& ready;
    const bool count;
    __device__ __forceinline__ EarlyJob(const PGlobalW* G, const PLayer* Ly, int pos0, int lane, const GdnReady& r, bool count_) : ConvJob<N>(G, Ly, pos0, lane), ready(r), count(count_) {}
    __device__ __forceinline__ void first_pool_done() const { if (count) ready.add(0); }
};
// q, k, v and gate, then beta and alpha. tag: of the phase
template <int NT, class T>
__device__ __forceinline__ void phase_gdn_in(const PGlobalW* G, const PLayer* Ly, int pos0, unsigned tag, const Here& me, Gate& gate) {
    const PlainJob<NT, 1> ba{{plain_mat(Ly->beta_alpha, G->ba, 2 * kNV)}};
    if constexpr (!gdn_flows(NT)) {
        const ConvJob<NT> job(G, Ly, pos0, me.lane);
        const int before = dense_flow<T, kE, NT, 2, 3>(job, G->xq_a, G->xm_a, me, me.wg, me.nwg, gate);
        dense_more<PolQ8_0, kE, NT, 1, 2>(ba, me, next_tile(me.wg, me.nwg, before), me.nwg);
    } else {
        constexpr int ROWS = NT < 4 ? 4 : 2;
        static_assert(kLateRows % ROWS == 0 && kLateRows <= kMix);
        const GdnDeal deal(G, me);
        const GdnReady ready(G, tag + 1, gate, me);
        EarlyJob<NT> job(G, Ly, pos0, me.lane, ready, deal.split);
        const int early = (job.nrow - kLateRows) / ROWS;
        if (!deal.late()) job.nrow -= kLateRows;
        const Pool first{counters(G, tag, 0), me.wave * me.nwg + deal.late_place, me.nwg * 8};
        const Pool second{counters(G, tag + 1, 1), early + me.wave * deal.late_workers + deal.late_place, early + deal.late_workers * 8};
        ticket_flow<T, kE, NT, ROWS, 2>(Tickets(first, deal.late() ? early : kNoEnd, second), job, G->xq_a, G->xm_a, me, gate);
        if (deal.has_head()) ticket_more<PolQ8_0, kE, NT, 1, 2>(G, tag, ba, me);
        if (!deal.split || !deal.late()) ready.add(0);
        if (deal.late()) ready.add(1);
    }
}

// ---------------------------------------------------------------------------------------------
// The state S of a head over the tokens of a sequence (delta rule with decay). For every token: S = decay * S; delta = (v - S k) * beta; S += delta k^T; output S q.
//
// A workgroup takes a head at a time. Waves 0..3 hold its S, thread c row c, in registers from the first load to the last output. Waves 4..7 make the factors: they bring those of the tokens
// between the base and the pass (PFold), and form those of the pass from the projections, a wave per token (the first one also those of a fifth). What the rows need of each other goes through LDS.
//
// Everything that does not come from the phase before is requested in front of the grid barrier. S arrives in the order of its columns, and the rows work on a quarter as soon as it is there.

// Values that all lanes need, eight registers for a whole key: register m of lane l holds element 16 m + l % 16, and an instruction takes its operand from lane i % 16 of either half of the wave.
// The other way, a register of 32 equal values per element, would read sixteen times as much from LDS.
//
// s + k_I * x, rounded once. In assembly because LLVM puts a broadcast into additions and multiplications by itself, but not into fused ones (GCNDPPCombine).
template <int I>
__device__ __forceinline__ float fma_element(const float (&k)[8], float x, float s) {
    __asm__("v_fmac_f32_dpp %0, %1, %2 row_share:%3 row_mask:0xf bank_mask:0xf" : "+v"(s) : "v"(k[I / 16]), "v"(x), "n"(I % 16));
    return s;
}
__device__ __forceinline__ void load_spread(const float* from, int lane, float (&k)[8]) {
    const float4* const p = reinterpret_cast<const float4*>(from + spread_at(lane & 15));
    const float4 a = p[0], b = p[1];
    k[0] = a.x; k[1] = a.y; k[2] = a.z; k[3] = a.w;
    k[4] = b.x; k[5] = b.y; k[6] = b.z; k[7] = b.w;
}

// Four channels, element by element: LLVM leaves a value that is only copied as a whole in scratch memory
__device__ __forceinline__ float4 four(const float PK_AS* p, int lane) {
    const float4 PK_AS& a = reinterpret_cast<const float4 PK_AS*>(p)[lane];
    return make_float4(a.x, a.y, a.z, a.w);
}

template <int NT>
struct HeadShare {                                      // in LDS
    float past_k[kReplay][kGH], past_d[kReplay][kGH];   // of the tokens since the base: keys (spread), deltas
    float k[NT][kGH], q[NT][kGH];                       // of the tokens of the pass: keys and queries (spread),
    float v[NT][kGH];                                   // values; every row puts its output in the place
    float past_decay[kReplay], decay[NT], beta[NT];
    float squares[NT][4];                               // of the outputs, summed over a wave
};

// Sum of the squares of a head's channels, four per lane, added as group_sum adds them with one per lane: by the bits of the channel from the fifth to the first, then over the groups of 32
__device__ __forceinline__ float sum_squares(const float4& v) {
#pragma clang fp contract(off)
    float a[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int e = 0; e < 4; ++e) a[e] = __builtin_fmaf(a[e], a[e], xs(a[e] * a[e], 4));
#pragma unroll
    for (int m = 2; m > 0; m >>= 1)
#pragma unroll
        for (int e = 0; e < 4; ++e) a[e] += xs(a[e], m);
    const int w = as_i((a[0] + a[2]) + (a[1] + a[3]));
    return ((as_f(lane_of(w, 0)) + as_f(lane_of(w, 8))) + as_f(lane_of(w, 16))) + as_f(lane_of(w, 24));
}

// come: waits for the projections
template <int NT, class F>
__device__ __forceinline__ void gdn_factors(const PGlobalW* G, const PLayer* Ly, int j, const Run& run, const Seq& seq, const Here& me, const F& come) {
#pragma clang fp contract(off)
    constexpr int M = (kReplay + 3) / 4;
    HeadShare<NT>& x = *reinterpret_cast<HeadShare<NT>*>(s_x);
    constexpr int SETS = (NT + 3) / 4;                              // tokens of the pass per wave
    const int w = me.wave - 4, l = me.lane, key = (j % kKeyHeads) * kGH, past = seq.pos - run.base;
    float PK_AS* const ring = pin(seq.st->gdn_F);
    const auto slot = [&](int p) { return ring + (size_t)((unsigned)p % kFactors) * kFSlot; };
    float4 pk[M], pd[M];
    float pe[M];
#pragma unroll
    for (int m = 0; m < M; ++m) {
        if (w + 4 * m >= past) continue;
        const float PK_AS* const f = slot(run.base + w + 4 * m);
        pk[m] = four(f + key, l);
        pd[m] = four(f + kFDelta + j * kGH, l);
        pe[m] = f[kFDecay + j];
    }
    const float dt = CONST_MEM(float, Ly->dt)[j], A = CONST_MEM(float, Ly->A)[j];
    issued();
    come();
    float4 q[SETS], k[SETS], v[SETS];
    float a[SETS], b[SETS];
#pragma unroll
    for (int s = 0; s < SETS; ++s) {
        const int n = w + 4 * s;
        if (n >= run.count) continue;
        const float PK_AS* const u = G->u + (size_t)(run.first + n) * kCD;
        const float PK_AS* const ba = G->ba + (size_t)(run.first + n) * 2 * kNV + j;
        q[s] = four(u + key, l);
        k[s] = four(u + 2048 + key, l);
        v[s] = four(u + 4096 + j * kGH, l);
        b[s] = ba[0];
        a[s] = ba[kNV];
        issued();
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
        const int r = w + 4 * m;
        if (r >= past) continue;
        reinterpret_cast<float4*>(x.past_k[r])[l] = pk[m];
        reinterpret_cast<float4*>(x.past_d[r])[l] = pd[m];
        if (l == 0) x.past_decay[r] = pe[m];
    }
#pragma unroll
    for (int s = 0; s < SETS; ++s) {
        const int n = w + 4 * s;
        if (n >= run.count) continue;
        const float isq = 1.0f / sqrtf((float)kGH), eps = G->rms_eps / (float)kGH;
        const float qs = 1.0f / sqrtf(sum_squares(q[s]) / (float)kGH + eps), ks = 1.0f / sqrtf(sum_squares(k[s]) / (float)kGH + eps);
        float PK_AS* const f = slot(seq.pos + n);
        reinterpret_cast<float4*>(x.v[n])[l] = v[s];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int i = spread_at(4 * l + e);
            const float kn = k[s][e] * ks * isq;
            x.q[n][i] = q[s][e] * qs * isq;
            x.k[n][i] = kn;
            if (j < kKeyHeads) f[key + i] = kn;
        }
        const float alpha = a[s] + dt, beta = sigm(b[s]);
        const float decay = expf((alpha > 20.f ? alpha : log1pf(expf(alpha))) * A);
        if (l == 0) {
            x.beta[n] = beta;
            x.decay[n] = decay;
            f[kFDecay + j] = decay;
        }
    }
    lds_sync();   // the rows can start
    lds_sync();   // they exchange their sums
}

// Columns 32 B .. 32 B + 31 of a row: the steps of the tokens since the base, then the decay of the first token of the pass and its part of S k
template <int B, int NT, int... I>
__device__ __forceinline__ void gdn_quarter(const HeadShare<NT>& x, float (&S)[kGH], float PK_AS* row, const Run& run, int past, const float (&k)[8], float decay, float& sum, const Here& me,
                                            std::integer_sequence<int, I...>) {
#pragma clang fp contract(off)
    struct Step { float2 k; float d, e; };
    const int at = spread_at(me.lane & 15) + 2 * B;
    const auto load = [&](int r) { return Step{*reinterpret_cast<const float2*>(&x.past_k[r][at]), x.past_d[r][me.t], x.past_decay[r]}; };
    (need(S[32 * B + I]), ...);
    Step next = load(0);
#pragma nounroll
    for (int r = 0; r < past; ++r) {
        need(next.k.x, next.k.y, next.d, next.e);
        const Step s = next;
        const float e = as_f(uniform(as_i(s.e)));
        next = load(min(r + 1, kReplay - 1));
        const float key[8] = {s.k.x, s.k.y};
        ((S[32 * B + I] = fma_element<I>(key, s.d, S[32 * B + I] * e)), ...);
    }
    if (run.write) {
#pragma unroll
        for (int i = 32 * B; i < 32 * B + 32; i += 4) *reinterpret_cast<float4 PK_AS*>(row + i) = make_float4(S[i], S[i + 1], S[i + 2], S[i + 3]);
    }
    ((S[32 * B + I] *= decay, sum = fma_element<32 * B + I>(k, S[32 * B + I], sum)), ...);
}

// A token over a row: S += delta k^T and the output S q; with MORE also the decay of the token after it and that one's S k. Both sums in one sweep, because the additions of a sum depend on each other
// and one of them alone waits most of the time. The second runs a pair of elements behind the first: its operands are ready by then. The first elements of S are updated while q and k1 arrive.
template <bool MORE>
struct RowSweep {
    static constexpr int AHEAD = 32;
    float (&S)[kGH];
    const float (&k)[8], (&q)[8], (&k1)[8];
    const float delta, decay;
    float out = 0.f, sum = 0.f;
    template <int I> __device__ __forceinline__ void update() { if constexpr (I < kGH) S[I] = fma_element<I>(k, delta, S[I]); }
    template <int I> __device__ __forceinline__ void output() { if constexpr (I < kGH) out = fma_element<I>(q, S[I], out); }
    template <int I> __device__ __forceinline__ void next() { if constexpr (MORE && I >= 0) sum = fma_element<I>(k1, S[I], sum); }
    template <int I> __device__ __forceinline__ void pair() {
        output<I>();
        next<I - 2>();
        update<I + AHEAD>();
        output<I + 1>();
        next<I - 1>();
        update<I + 1 + AHEAD>();
        if constexpr (MORE && I < kGH) { S[I] *= decay; S[I + 1] *= decay; }
    }
    template <int... I> __device__ __forceinline__ void first(std::integer_sequence<int, I...>) { (update<I>(), ...); }
    template <int... P> __device__ __forceinline__ void rest(std::integer_sequence<int, P...>) { (pair<2 * P>(), ...); }
};

// come: waits for the gate
template <int NT, class F>
__device__ __forceinline__ void gdn_rows(const PGlobalW* G, const PLayer* Ly, int j, const Run& run, const Seq& seq, const Here& me, const F& come) {
#pragma clang fp contract(off)
    HeadShare<NT>& x = *reinterpret_cast<HeadShare<NT>*>(s_x);
    const int c = me.t, past = seq.pos - run.base;
    float PK_AS* const row = seq.st->gdn_S + ((size_t)j * kGH + c) * kGH;
    float S[kGH];
#pragma unroll
    for (int i = 0; i < kGH; i += 4) {
        const float4 s = *reinterpret_cast<const float4 PK_AS*>(row + i);
        S[i] = s.x; S[i + 1] = s.y; S[i + 2] = s.z; S[i + 3] = s.w;
    }
    const float weight = Ly->ssm_norm[c];
    issued();
    float z[NT];
    const auto load_z = [&] {
        come();
#pragma unroll
        for (int n = 0; n < NT; ++n) z[n] = G->z[(size_t)(run.first + (n < run.count ? n : 0)) * kMix + j * kGH + c];
        issued();
    };
    if constexpr (!gdn_flows(NT)) load_z();
    lds_sync();   // the factors are there

    float k[8], sum = 0.f, decay = as_f(uniform(as_i(x.decay[0])));
    load_spread(x.k[0], me.lane, k);
    constexpr std::make_integer_sequence<int, 32> quarter{};
    gdn_quarter<0>(x, S, row, run, past, k, decay, sum, me, quarter);
    gdn_quarter<1>(x, S, row, run, past, k, decay, sum, me, quarter);
    gdn_quarter<2>(x, S, row, run, past, k, decay, sum, me, quarter);
    gdn_quarter<3>(x, S, row, run, past, k, decay, sum, me, quarter);

    const float isq = 1.0f / sqrtf((float)kGH);
    float delta = (x.v[0][c] - sum) * x.beta[0];
#pragma nounroll
    for (int n = 0;; ++n) {
        constexpr bool MORE = NT > 1;
        const int m = min(n + 1, NT - 1);
        float q[8], k1[8];
        load_spread(x.q[n], me.lane, q);
        load_spread(x.k[m], me.lane, k1);
        const float v1 = x.v[m][c], beta1 = x.beta[m];
        issued();
        seq.st->gdn_F[(size_t)((unsigned)(seq.pos + n) % kFactors) * kFSlot + kFDelta + j * kGH + c] = delta;
        RowSweep<MORE> w{S, k, q, k1, delta, as_f(uniform(as_i(x.decay[m])))};
        w.first(std::make_integer_sequence<int, RowSweep<MORE>::AHEAD>{});
        w.rest(std::make_integer_sequence<int, kGH / 2 + 1>{});
        x.v[n][c] = w.out * isq;
        if (n + 1 >= run.count) break;
        delta = (v1 - w.sum) * beta1;
#pragma unroll
        for (int i = 0; i < 8; ++i) k[i] = k1[i];
    }

    if constexpr (gdn_flows(NT)) load_z();
    float o[NT], s[NT], v[NT];
#pragma unroll
    for (int n = 0; n < NT; ++n) {
        o[n] = x.v[n][c];
        s[n] = __builtin_fmaf(o[n], o[n], xs(o[n] * o[n], 16));
    }
#pragma unroll
    for (int m = 8; m > 0; m >>= 1)
#pragma unroll
        for (int n = 0; n < NT; ++n) s[n] += xs(s[n], m);
    if (me.lane == 0) {
#pragma unroll
        for (int n = 0; n < NT; ++n) x.squares[n][me.wave] = s[n];
    }
    lds_sync();
#pragma unroll
    for (int n = 0; n < NT; ++n) {
        const float (&w)[4] = x.squares[n];
        const float so = ((w[0] + w[1]) + w[2]) + w[3];
        v[n] = (o[n] * (1.0f / sqrtf(so / (float)kGH + G->rms_eps)) * weight) * sigm(z[n]);
    }
    Quant p[NT];
    quantize(v, p);
#pragma unroll
    for (int n = 0; n < NT; ++n) {
        if (n < run.count) put_quant(G->xq_b, G->xm_b, kMix, run.first + n, j * 4 + me.wave, p[n]);
    }
}
template <int NT>
__device__ __forceinline__ void phase_gdn_step(const PGlobalW* G, const PLayer* Ly, int pos0, unsigned tag, const Here& me, Gate& gate) {
    static_assert(sizeof(HeadShare<NT>) <= sizeof s_x);
    if (gdn_flows(NT) && gate.prof) gate.pass();   // a profiled pass keeps the barrier, for the times of the two phases
    const GdnReady ready(G, tag, gate, me);
    const GdnDeal deal(G, me);
    for (int i = gdn_flows(NT) ? deal.head : me.wg; i < runs() * kNV; i += me.nwg) {
        const Run run = run_of<NT>(i / kNV);
        const Seq seq = seq_of(G, Ly, pos0, run.first);
        if (me.wave < 4) gdn_rows<NT>(G, Ly, i % kNV, run, seq, me, [&] { if constexpr (gdn_flows(NT)) ready.wait(1, deal.late_workers); else gate.pass(); });
        else gdn_factors<NT>(G, Ly, i % kNV, run, seq, me, [&] { if constexpr (gdn_flows(NT)) ready.wait(0, me.nwg); else gate.pass(); });
    }
    if (!gdn_flows(NT)) gate.pass();
}

// Output projections of the token mixers: kE rows of kMix columns. Five rows per wave are enough for 52 workgroups, six for 43.
template <int NT, class T>
__device__ __forceinline__ void phase_mixer_out(const PGlobalW* G, const PLin& L, const Here& me, Gate& gate) {
    if constexpr (RowShape<T, kMix>::NIT == 2) sweep<T, kMix, NT, 3, 2>(L, G->xq_b, G->xm_b, G->ybuf, kE, me, gate);   // Q6_K: more rows do not fit the registers
    else if constexpr (NT <= 2) {
        if (me.nwg * 8 * 5 >= L.rows) sweep<T, kMix, NT, 5, 2>(L, G->xq_b, G->xm_b, G->ybuf, kE, me, gate);
        else sweep<T, kMix, NT, 6, 2>(L, G->xq_b, G->xm_b, G->ybuf, kE, me, gate);
    } else {   // 5 rows per wave, 6 for the waves that are alone on their WGP when that is not enough, or 6 for all
        const int waves = me.nwg * 8, W = place_of(G, me, me.nwg) * 8 + me.wave, lone = lone_workers(G) * 8;
        const int six = waves * 5 >= L.rows ? 0 : waves * 5 + lone >= L.rows ? lone : waves, row = W * 5 + min(W, six), round = waves * 5 + six;
        if (W < six) sweep_from<T, kMix, NT, 6, 2>(row, round, L, G->xq_b, G->xm_b, G->ybuf, kE, me, gate);
        else sweep_from<T, kMix, NT, 5, 2>(row, round, L, G->xq_b, G->xm_b, G->ybuf, kE, me, gate);
    }
}
