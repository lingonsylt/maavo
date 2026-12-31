// The instructions of gfx1101 that our code objects use, for waves of 32 lanes. Semantics: "RDNA3" Instruction Set Architecture (AMD). The input is the text of llvm-objdump.
#include <immintrin.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <utility>

#include "emu.h"

namespace emu {
namespace {

using f16 = _Float16;
using namespace std::literals;

std::string hex(u64 x) { char b[24]; std::snprintf(b, sizeof b, "%#llx", static_cast<unsigned long long>(x)); return b; }

[[noreturn]] void fault(const Wave& w, const Inst& i, const std::string& what, int lane = -1) {
    std::string s = what + "\n    at " + hex(i.at) + ": " + i.text + "\n    workgroup " + std::to_string(w.g->at[0]) + "," + std::to_string(w.g->at[1]) + "," + std::to_string(w.g->at[2]) + ", wave " + std::to_string(w.id) +
                    ", exec " + hex(w.exec());
    const int l = lane < 0 ? (w.exec() ? std::countr_zero(w.exec()) : 0) : lane;
    s += "\n    lane " + std::to_string(l) + ":";
    for (const Operand& o : i.s)   // the registers of the sources
        if (o.kind == Operand::V || o.kind == Operand::S)
            for (int k = 0; k < o.n; ++k) s += (o.kind == Operand::V ? " v" : " s") + std::to_string(o.reg + k) + "=" + hex(o.kind == Operand::V ? w.v[o.reg + k].l[l] : w.s[o.reg + k]);
    if (std::getenv("MAAVO_EMU_DUMP")) {   // all registers of the lane
        for (int r = 0; r < SGPRS; ++r) s += (r % 8 ? " " : "\n    s" + std::to_string(r) + ": ") + hex(w.s[r]);
        for (int r = 0; r < 256; ++r) s += (r % 8 ? " " : "\n    v" + std::to_string(r) + ": ") + hex(w.v[r].l[l]);
    }
    throw std::runtime_error(s);
}

// ---------------------------------------------------------------------------------------------
// Operands. A source is read as 32 values of the type the instruction works on.
template <class A> struct Lanes { alignas(64) A l[32]; };

template <class A> __attribute__((always_inline)) inline const A* get(const Wave& w, const Operand& o, Lanes<A>& t) {
    if constexpr (sizeof(A) == 4) {
        const u32 keep = o.abs ? 0x7fffffffu : ~0u, flip = o.neg ? 0x80000000u : 0u;
        u32* const r = reinterpret_cast<u32*>(t.l);
        if (o.kind == Operand::V) {
            const u32* const p = w.v[o.reg].l;
            if (!o.neg && !o.abs) return reinterpret_cast<const A*>(p);
            for (int l = 0; l < 32; ++l) r[l] = (p[l] & keep) ^ flip;
        } else {
            const u32 x = ((o.kind == Operand::S ? w.s[o.reg] : static_cast<u32>(o.bits)) & keep) ^ flip;
            for (int l = 0; l < 32; ++l) r[l] = x;
        }
    } else if constexpr (sizeof(A) == 8) {
        const u64 keep = o.abs ? ~0ull >> 1 : ~0ull, flip = o.neg ? 1ull << 63 : 0ull;
        u64* const r = reinterpret_cast<u64*>(t.l);
        if (o.kind == Operand::V) {
            const u32 *const p = w.v[o.reg].l, *const q = w.v[o.reg + 1].l;
            for (int l = 0; l < 32; ++l) r[l] = ((u64{q[l]} << 32 | p[l]) & keep) ^ flip;
        } else {
            const u64 x = ((o.kind == Operand::S ? u64{w.s[o.reg + 1]} << 32 | w.s[o.reg] : o.bits) & keep) ^ flip;
            for (int l = 0; l < 32; ++l) r[l] = x;
        }
    } else {
        const u16 keep = o.abs ? 0x7fff : 0xffff, flip = o.neg ? 0x8000 : 0;
        const int shift = o.hi ? 16 : 0;
        u16* const r = reinterpret_cast<u16*>(t.l);
        if (o.kind == Operand::V) {
            const u32* const p = w.v[o.reg].l;
            for (int l = 0; l < 32; ++l) r[l] = static_cast<u16>((static_cast<u16>(p[l] >> shift) & keep) ^ flip);
        } else {
            const u16 x = static_cast<u16>((static_cast<u16>((o.kind == Operand::S ? w.s[o.reg] : static_cast<u32>(o.bits)) >> shift) & keep) ^ flip);
            for (int l = 0; l < 32; ++l) r[l] = x;
        }
    }
    return t.l;
}

__attribute__((always_inline)) inline void put32(u32* d, const u32* r, u32 m) {
    _mm512_mask_storeu_epi32(d, static_cast<__mmask16>(m), _mm512_load_si512(r));
    _mm512_mask_storeu_epi32(d + 16, static_cast<__mmask16>(m >> 16), _mm512_load_si512(r + 16));
}
template <class R> __attribute__((always_inline)) inline void put(Wave& w, const Operand& d, const Lanes<R>& r, u32 m) {
    if constexpr (sizeof(R) == 4) {
        put32(w.v[d.reg].l, reinterpret_cast<const u32*>(r.l), m);
    } else if constexpr (sizeof(R) == 8) {
        const u64* const x = reinterpret_cast<const u64*>(r.l);
        Vec lo, hi;
        for (int l = 0; l < 32; ++l) { lo.l[l] = static_cast<u32>(x[l]); hi.l[l] = static_cast<u32>(x[l] >> 32); }
        put32(w.v[d.reg].l, lo.l, m);
        put32(w.v[d.reg + 1].l, hi.l, m);
    } else {
        const u16* const x = reinterpret_cast<const u16*>(r.l);
        const u32* const old = w.v[d.reg].l;
        Vec v;
        if (d.hi) for (int l = 0; l < 32; ++l) v.l[l] = (old[l] & 0xffffu) | u32{x[l]} << 16;
        else for (int l = 0; l < 32; ++l) v.l[l] = (old[l] & 0xffff0000u) | x[l];
        put32(w.v[d.reg].l, v.l, m);
    }
}

// ---------------------------------------------------------------------------------------------
// The table of instructions. A constant in the text means different bits for different types, so an entry says what its sources are.
enum Type : u8 { B32, B64, I64, F32, F64, F16, B16 };
template <class A> constexpr Type type_of() {
    if constexpr (std::is_same_v<A, float>) return F32;
    else if constexpr (std::is_same_v<A, double>) return F64;
    else if constexpr (std::is_same_v<A, f16>) return F16;
    else if constexpr (sizeof(A) == 2) return B16;
    else if constexpr (std::is_same_v<A, i64>) return I64;
    else if constexpr (sizeof(A) == 8) return B64;
    else return B32;
}
enum Form : u8 {
    Plain,        // d, sources
    TwoOut,       // d, scalar d2, sources
    Fmac,         // d, a, b: a * b + d
    Fmaak,        // d, a, b, K: a * b + K
    Fmamk,        // d, a, K, b: a * K + b
    Cond,         // d, a, b (, condition; vcc when it is missing)
    Sources,      // no result in the text
    Branch, Memory, Nothing,
};
struct Entry {
    Fn fn = nullptr;
    Calc calc = nullptr;
    Form form = Plain;
    std::array<Type, 4> type = {B32, B32, B32, B32};
    u16 unit = 0;       // ds_*2addr: bytes per step of an offset
};

template <auto F, class R, class... A> struct Vop {
    __attribute__((always_inline)) static inline void loop(R* __restrict r, const A* __restrict... a) { for (int l = 0; l < 32; ++l) r[l] = F(a[l]...); }
    template <std::size_t... I> __attribute__((always_inline)) static inline void eval(const Wave& w, const Inst& i, R* r, std::index_sequence<I...>) {
        std::tuple<Lanes<A>...> t;
        loop(r, get<A>(w, i.s[I], std::get<I>(t))...);
    }
    static void exec(Wave& w, const Inst& i) {
        Lanes<R> r;
        eval(w, i, r.l, std::index_sequence_for<A...>{});
        put(w, i.d, r, w.exec());
    }
    static void calc(const Wave& w, const Inst& i, Vec& r) { if constexpr (sizeof(R) == 4) eval(w, i, reinterpret_cast<R*>(r.l), std::index_sequence_for<A...>{}); }
};
template <auto F, class R, class... A> constexpr Entry vop_of(R (*)(A...), Form form) {
    Entry e{Vop<F, R, A...>::exec, sizeof(R) == 4 ? Vop<F, R, A...>::calc : nullptr, form, {}, 0};
    std::size_t k = 0;
    ((e.type[k++] = type_of<A>()), ...);
    return e;
}
template <auto F> constexpr Entry vop(Form form = Plain) { return vop_of<F>(+F, form); }

// Comparisons: a bit per lane, 0 for lanes that are off
template <auto F, class A, class B> void cmp(Wave& w, const Inst& i) {
    Lanes<A> ta;
    Lanes<B> tb;
    const A* const a = get<A>(w, i.s[0], ta);
    const B* const b = get<B>(w, i.s[1], tb);
    alignas(64) u32 r[32];
    for (int l = 0; l < 32; ++l) r[l] = F(a[l], b[l]) ? ~0u : 0u;
    const u32 m = _mm512_movepi32_mask(_mm512_load_si512(r)) | u32{_mm512_movepi32_mask(_mm512_load_si512(r + 16))} << 16;
    w.s[i.d.reg] = m & w.exec();
}
template <auto F, class A, class B = A> constexpr Entry compare() { return {cmp<F, A, B>, nullptr, Plain, {type_of<A>(), type_of<B>()}, 0}; }

// ---------------------------------------------------------------------------------------------
// Vector arithmetic
constexpr float fmax_of(float a, float b) { return a != a ? b : b != b ? a : a > b ? a : b > a ? b : std::bit_cast<float>(std::bit_cast<u32>(a) & std::bit_cast<u32>(b)); }
constexpr float fmin_of(float a, float b) { return a != a ? b : b != b ? a : a < b ? a : b < a ? b : std::bit_cast<float>(std::bit_cast<u32>(a) | std::bit_cast<u32>(b)); }
inline double pow2(int e) { return std::bit_cast<double>(static_cast<u64>(1023 + std::clamp(e, -1000, 1000)) << 52); }
inline float ldexp_of(float a, i32 e) { return static_cast<float>(static_cast<double>(a) * pow2(std::clamp(e, -400, 400))); }
constexpr i32 i24(u32 a) { return static_cast<i32>(a << 8) >> 8; }
constexpr u32 reversed(u32 x) {
    u32 r = 0;
    for (int k = 0; k < 32; ++k) r |= (x >> k & 1) << (31 - k);
    return r;
}
constexpr u32 perm(u32 a, u32 b, u32 sel) {
    const u64 in = u64{a} << 32 | b;
    u32 r = 0;
    for (int k = 0; k < 4; ++k) {
        const u32 s = sel >> (8 * k) & 0xff;
        const u32 sign = static_cast<u32>(in >> (16 * (s & 3) + 15)) & 1 ? 0xffu : 0u;   // 8..11: the sign of a half
        r |= (s < 8 ? static_cast<u32>(in >> (8 * (s & 7))) & 0xffu : s < 12 ? sign : s == 12 ? 0u : 0xffu) << (8 * k);
    }
    return r;
}
inline bool denormal(double x) { return x != 0 && std::fabs(x) < 2.2250738585072014e-308; }
inline bool denormal(float x) { return x != 0 && std::fabs(x) < 1.17549435e-38f; }

// Division: scale, a chain of fused operations, fmas (undoes the scale) and fixup (special cases)
void div_scale_f32(Wave& w, const Inst& i) {
    Lanes<float> ta, tb, tc, r;
    const float *x = get(w, i.s[0], ta), *den = get(w, i.s[1], tb), *num = get(w, i.s[2], tc);
    u32 odd = 0;   // the usual case: exponents in the middle, nothing to scale
    for (int l = 0; l < 32; ++l) {
        const i32 ed = static_cast<i32>(std::bit_cast<u32>(den[l]) >> 23 & 255), en = static_cast<i32>(std::bit_cast<u32>(num[l]) >> 23 & 255);
        odd |= static_cast<u32>((ed < 2) | (ed > 250) | (en < 26) | (en > 254) | (en - ed > 94) | (en - ed < -120));
    }
    if (!odd) {
        for (int l = 0; l < 32; ++l) r.l[l] = x[l];
        put(w, i.d, r, w.exec());
        w.s[i.d2.reg] = 0;
        return;
    }
    u32 vcc = 0;
    for (int l = 0; l < 32; ++l) {
        const float s = x[l], d = den[l], n = num[l];
        const int ed = std::ilogb(d), en = std::ilogb(n);
        const bool same_d = std::bit_cast<u32>(s) == std::bit_cast<u32>(d), same_n = std::bit_cast<u32>(s) == std::bit_cast<u32>(n);
        bool flag = false;
        float v = s;
        if (n == 0 || d == 0) v = std::nanf("");
        else if (en - ed >= 96) { flag = true; if (same_d) v = std::ldexp(s, 64); }
        else if (denormal(d)) v = std::ldexp(s, 64);
        else if (denormal(1.0f / d) && denormal(n / d)) { flag = true; if (same_d) v = std::ldexp(s, 64); }
        else if (denormal(1.0f / d)) v = std::ldexp(s, -64);
        else if (denormal(n / d)) { flag = true; if (same_n) v = std::ldexp(s, 64); }
        else if (en + 127 <= 23) v = std::ldexp(s, 64);
        r.l[l] = v;
        vcc |= u32{flag} << l;
    }
    put(w, i.d, r, w.exec());
    w.s[i.d2.reg] = vcc & w.exec();
}
void div_scale_f64(Wave& w, const Inst& i) {
    Lanes<double> ta, tb, tc, r;
    const double *x = get(w, i.s[0], ta), *den = get(w, i.s[1], tb), *num = get(w, i.s[2], tc);
    u32 vcc = 0;
    for (int l = 0; l < 32; ++l) {
        const double s = x[l], d = den[l], n = num[l];
        const int ed = std::ilogb(d), en = std::ilogb(n);
        const bool same_d = std::bit_cast<u64>(s) == std::bit_cast<u64>(d), same_n = std::bit_cast<u64>(s) == std::bit_cast<u64>(n);
        bool flag = false;
        double v = s;
        if (n == 0 || d == 0) v = std::nan("");
        else if (en - ed >= 768) { flag = true; if (same_d) v = std::ldexp(s, 128); }
        else if (denormal(d)) v = std::ldexp(s, 128);
        else if (denormal(1.0 / d) && denormal(n / d)) { flag = true; if (same_d) v = std::ldexp(s, 128); }
        else if (denormal(1.0 / d)) v = std::ldexp(s, -128);
        else if (denormal(n / d)) { flag = true; if (same_n) v = std::ldexp(s, 128); }
        else if (en + 1023 <= 53) v = std::ldexp(s, 128);
        r.l[l] = v;
        vcc |= u32{flag} << l;
    }
    put(w, i.d, r, w.exec());
    w.s[i.d2.reg] = vcc & w.exec();
}
template <class T, int SCALE> void div_fmas(Wave& w, const Inst& i) {
    Lanes<T> ta, tb, tc, r;
    const T *a = get(w, i.s[0], ta), *b = get(w, i.s[1], tb), *c = get(w, i.s[2], tc);
    for (int l = 0; l < 32; ++l) {
        const T x = std::fma(a[l], b[l], c[l]);
        r.l[l] = w.s[VCC] >> l & 1 ? std::ldexp(x, SCALE) : x;
    }
    put(w, i.d, r, w.exec());
}
template <class T> T div_fixup(T q, T d, T n) {
    const bool minus = std::signbit(d) != std::signbit(n);
    const auto with = [&](T v) { return minus ? -v : v; };
    if (n != n) return n;
    if (d != d) return d;
    if ((n == 0 && d == 0) || (std::isinf(n) && std::isinf(d))) return std::numeric_limits<T>::quiet_NaN();
    if (d == 0 || std::isinf(n)) return with(std::numeric_limits<T>::infinity());
    if (n == 0 || std::isinf(d)) return with(0);
    return with(std::fabs(q));
}

void div_fixup_f32(Wave& w, const Inst& i) {
    Lanes<float> ta, tb, tc, r;
    const float *q = get(w, i.s[0], ta), *d = get(w, i.s[1], tb), *n = get(w, i.s[2], tc);
    u32 odd = 0;
    for (int l = 0; l < 32; ++l) {
        const u32 x = std::bit_cast<u32>(d[l]), y = std::bit_cast<u32>(n[l]), ed = x >> 23 & 255, en = y >> 23 & 255;
        odd |= static_cast<u32>((ed == 0) | (ed == 255) | (en == 0) | (en == 255));
        r.l[l] = std::bit_cast<float>((std::bit_cast<u32>(q[l]) & 0x7fffffffu) | ((x ^ y) & 0x80000000u));
    }
    if (odd) for (int l = 0; l < 32; ++l) r.l[l] = div_fixup(q[l], d[l], n[l]);
    put(w, i.d, r, w.exec());
}

// Sums with a carry per lane
template <auto F> void carry(Wave& w, const Inst& i) {   // F(a, b, carry in) -> 33 bits
    Lanes<u32> ta, tb, r;
    const u32 *a = get(w, i.s[0], ta), *b = get(w, i.s[1], tb), in = i.s[2].kind == Operand::S ? w.s[i.s[2].reg] : static_cast<u32>(i.s[2].bits);
    u32 out = 0;
    for (int l = 0; l < 32; ++l) {
        const u64 x = F(u64{a[l]}, u64{b[l]}, u64{in >> l & 1});
        r.l[l] = static_cast<u32>(x);
        out |= static_cast<u32>(x >> 32 & 1) << l;
    }
    put(w, i.d, r, w.exec());
    w.s[i.d2.reg] = out & w.exec();
}
template <class T, class W> void mad64(Wave& w, const Inst& i) {
    Lanes<T> ta, tb;
    Lanes<u64> tc, r;
    const T *a = get(w, i.s[0], ta), *b = get(w, i.s[1], tb);
    const u64* c = get(w, i.s[2], tc);
    u32 out = 0;
    for (int l = 0; l < 32; ++l) {
        const u64 p = static_cast<u64>(static_cast<W>(a[l]) * static_cast<W>(b[l]));
        r.l[l] = p + c[l];
        out |= u32{r.l[l] < p} << l;
    }
    put(w, i.d, r, w.exec());
    w.s[i.d2.reg] = out & w.exec();
}
template <class T> void cndmask(Wave& w, const Inst& i) {
    Lanes<T> ta, tb, r;
    const T *a = get(w, i.s[0], ta), *b = get(w, i.s[1], tb);
    const u32 c = i.s[2].kind == Operand::S ? w.s[i.s[2].reg] : static_cast<u32>(i.s[2].bits);
    for (int l = 0; l < 32; ++l) r.l[l] = c >> l & 1 ? b[l] : a[l];
    put(w, i.d, r, w.exec());
}
void cndmask_calc(const Wave& w, const Inst& i, Vec& r) {
    Lanes<u32> ta, tb;
    const u32 *a = get(w, i.s[0], ta), *b = get(w, i.s[1], tb), c = i.s[2].kind == Operand::S ? w.s[i.s[2].reg] : static_cast<u32>(i.s[2].bits);
    for (int l = 0; l < 32; ++l) r.l[l] = c >> l & 1 ? b[l] : a[l];
}
void cmp_class_f32(Wave& w, const Inst& i) {
    Lanes<float> ta;
    Lanes<u32> tb;
    const float* a = get(w, i.s[0], ta);
    const u32* b = get(w, i.s[1], tb);
    u32 m = 0;
    for (int l = 0; l < 32; ++l) {
        const u32 x = std::bit_cast<u32>(a[l]);
        const bool minus = x >> 31;
        int c = 0;
        switch (std::fpclassify(a[l])) {
            case FP_NAN: c = x >> 22 & 1 ? 1 : 0; break;
            case FP_INFINITE: c = minus ? 2 : 9; break;
            case FP_NORMAL: c = minus ? 3 : 8; break;
            case FP_SUBNORMAL: c = minus ? 4 : 7; break;
            default: c = minus ? 5 : 6;
        }
        m |= (b[l] >> c & 1) << l;
    }
    w.s[i.d.reg] = m & w.exec();
}
// fma with sources that are f32 or a half of a register: Inst::offset has a bit per source for f16, offset1 for its upper half
const float* mix_source(const Wave& w, const Inst& i, int k, Lanes<float>& t) {
    if (!(i.offset >> k & 1) || i.s[k].kind == Operand::C) return get<float>(w, i.s[k], t);   // 1.0 is 1.0 in both types
    Operand o = i.s[k];
    o.hi = i.offset1 >> k & 1;
    o.neg = o.abs = false;
    Lanes<f16> h;
    const f16* p = get<f16>(w, o, h);
    for (int l = 0; l < 32; ++l) t.l[l] = static_cast<float>(p[l]);
    if (i.s[k].abs) for (float& x : t.l) x = std::fabs(x);
    if (i.s[k].neg) for (float& x : t.l) x = -x;
    return t.l;
}
template <class R> void fma_mix(Wave& w, const Inst& i) {
    Lanes<float> ta, tb, tc;
    Lanes<R> r;
    const float *a = mix_source(w, i, 0, ta), *b = mix_source(w, i, 1, tb), *c = mix_source(w, i, 2, tc);
    if constexpr (sizeof(R) == 4) for (int l = 0; l < 32; ++l) r.l[l] = __builtin_fmaf(a[l], b[l], c[l]);
    else for (int l = 0; l < 32; ++l) r.l[l] = static_cast<f16>(std::fma(double{a[l]}, double{b[l]}, double{c[l]}));   // one rounding, up to ties of the double
    put(w, i.d, r, w.exec());
}
// Dot product of bytes; Inst::offset: bit k set, source k is signed
template <bool SA, bool SB> void dot4_of(Wave& w, const Inst& i) {
    Lanes<u32> ta, tb, tc, r;
    const u32 *a = get(w, i.s[0], ta), *b = get(w, i.s[1], tb), *c = get(w, i.s[2], tc);
    for (int l = 0; l < 32; ++l) {
        i32 sum = static_cast<i32>(c[l]);
        for (int k = 0; k < 32; k += 8) {
            const i32 x = SA ? static_cast<i32>(a[l] << (24 - k)) >> 24 : static_cast<i32>(a[l] >> k & 255), y = SB ? static_cast<i32>(b[l] << (24 - k)) >> 24 : static_cast<i32>(b[l] >> k & 255);
            sum += x * y;
        }
        r.l[l] = static_cast<u32>(sum);
    }
    put(w, i.d, r, w.exec());
}
void dot4(Wave& w, const Inst& i) {
    constexpr Fn f[4] = {dot4_of<false, false>, dot4_of<true, false>, dot4_of<false, true>, dot4_of<true, true>};
    f[i.offset & 3](w, i);
}
// Two halves at a time; Inst::offset: halves for the lower result, offset1: for the upper one
template <auto F> void packed(Wave& w, const Inst& i) {
    Lanes<u32> ta, tb, r;
    const u32 *a = get(w, i.s[0], ta), *b = get(w, i.s[1], tb);
    const auto half = [](u32 x, int hi) { return static_cast<u16>(x >> (hi ? 16 : 0)); };
    for (int l = 0; l < 32; ++l)
        r.l[l] = static_cast<u16>(F(half(a[l], i.offset & 1), half(b[l], i.offset & 2))) | u32{static_cast<u16>(F(half(a[l], i.offset1 & 1), half(b[l], i.offset1 & 2)))} << 16;
    put(w, i.d, r, w.exec());
}
// D[row][column] += the sum of A[row][k] B[k][column]: a lane of A holds a row, a lane of B a column, 16 halves each; register r of D has the rows 2 r (lanes 0..15) and 2 r + 1.
// The hardware's rounding between the terms is not documented: here every term is a fused multiply-add.
template <bool BF> void wmma(Wave& w, const Inst& i) {
    alignas(64) float a[16][16];
    __m512 b[16];
    const auto value = [](__m512i x, int half) {
        if constexpr (BF) return _mm512_castsi512_ps(half ? _mm512_and_si512(x, _mm512_set1_epi32(static_cast<int>(0xffff0000u))) : _mm512_slli_epi32(x, 16));
        else return _mm512_cvtph_ps(_mm512_cvtepi32_epi16(half ? _mm512_srli_epi32(x, 16) : x));
    };
    for (int k = 0; k < 16; ++k) {
        _mm512_store_ps(a[k], value(_mm512_load_si512(w.v[i.s[0].reg + k / 2].l), k & 1));
        b[k] = value(_mm512_load_si512(w.v[i.s[1].reg + k / 2].l), k & 1);
    }
    Vec out[8];
    for (int row = 0; row < 16; ++row) {
        __m512 s = _mm512_load_ps(w.v[i.s[2].reg + row / 2].l + (row & 1) * 16);
        for (int k = 0; k < 16; ++k) s = _mm512_fmadd_ps(_mm512_set1_ps(a[k][row]), b[k], s);
        _mm512_store_ps(out[row / 2].l + (row & 1) * 16, s);
    }
    for (int r = 0; r < 8; ++r) put32(w.v[i.d.reg + r].l, out[r].l, w.exec());
}

// ---------------------------------------------------------------------------------------------
// Between lanes
u32 s32(const Wave& w, const Operand& o) { return o.kind == Operand::S ? w.s[o.reg] : static_cast<u32>(o.bits); }
u64 s64(const Wave& w, const Operand& o) { return o.kind == Operand::S ? u64{w.s[o.reg + 1]} << 32 | w.s[o.reg] : o.bits; }
void set32(Wave& w, const Operand& o, u32 x) { w.s[o.reg] = x; }
void set64(Wave& w, const Operand& o, u64 x) { w.s[o.reg] = static_cast<u32>(x); w.s[o.reg + 1] = static_cast<u32>(x >> 32); }

void readfirstlane(Wave& w, const Inst& i) { set32(w, i.d, i.s[0].kind == Operand::V ? w.v[i.s[0].reg].l[w.exec() ? std::countr_zero(w.exec()) : 0] : s32(w, i.s[0])); }
void readlane(Wave& w, const Inst& i) { set32(w, i.d, w.v[i.s[0].reg].l[s32(w, i.s[1]) & 31]); }
void writelane(Wave& w, const Inst& i) { w.v[i.d.reg].l[s32(w, i.s[1]) & 31] = s32(w, i.s[0]); }
void movrels(Wave& w, const Inst& i) { put32(w.v[i.d.reg].l, w.v[i.s[0].reg + w.s[M0]].l, w.exec()); }
void mbcnt(Wave& w, const Inst& i) {
    Lanes<u32> ta, tb, r;
    const u32 *a = get(w, i.s[0], ta), *b = get(w, i.s[1], tb);
    for (int l = 0; l < 32; ++l) r.l[l] = static_cast<u32>(std::popcount(a[l] & ((1u << l) - 1u))) + b[l];
    put(w, i.d, r, w.exec());
}
// Lane l takes lane from[l]. A source that is off gives 0 (bound) or leaves the result as it was.
void take(Wave& w, const Operand& d, const u32* v, const u8 (&from)[32], bool bound, bool any = false) {
    Vec r;
    u32 m = w.exec();
    for (int l = 0; l < 32; ++l) {
        const bool on = any || (w.exec() >> from[l] & 1);
        r.l[l] = on ? v[from[l]] : 0u;
        if (!on && !bound) m &= ~(1u << l);
    }
    put32(w.v[d.reg].l, r.l, m);
}
void permlanex16(Wave& w, const Inst& i) {   // offset: bit 0, sources that are off count; bit 1, they give 0
    const u64 sel = u64{s32(w, i.s[2])} << 32 | s32(w, i.s[1]);
    u8 from[32];
    for (int l = 0; l < 32; ++l) from[l] = static_cast<u8>((l < 16 ? 16 : 0) + (sel >> (4 * (l & 15)) & 15));
    Vec v = w.v[i.s[0].reg];
    take(w, i.d, v.l, from, i.offset & 2, i.offset & 1);
}
void swizzle(Wave& w, const Inst& i) { const Vec v = w.v[i.s[0].reg]; take(w, i.d, v.l, i.lane, true); }
void bpermute(Wave& w, const Inst& i) {
    u8 from[32];
    for (int l = 0; l < 32; ++l) from[l] = static_cast<u8>((w.v[i.s[0].reg].l[l] + static_cast<u32>(i.offset)) / 4 % 32);
    const Vec v = w.v[i.s[1].reg];
    take(w, i.d, v.l, from, true);
}
void dpp(Wave& w, const Inst& i) {
    const u32* const v = w.v[i.d2.reg].l;   // the source register; the operand itself is the temporary
    u32 m = w.exec() & i.write;
    for (int l = 0; l < 32; ++l) {
        const bool on = i.any || (w.exec() >> i.lane[l] & 1);
        w.v[DPP_TEMP].l[l] = on ? v[i.lane[l]] : 0u;
        if (!on && !i.bound) m &= ~(1u << l);
    }
    Vec r;
    i.calc(w, i, r);
    put32(w.v[i.d.reg].l, r.l, m);
}
void dual(Wave& w, const Inst& i) {   // both halves read before either writes; the second one is the next element of the code
    const Inst& j = *(&i + 1);
    Vec a, b;
    i.calc(w, i, a);
    j.calc(w, j, b);
    put32(w.v[i.d.reg].l, a.l, w.exec());
    put32(w.v[j.d.reg].l, b.l, w.exec());
    ++w.pc;
}

// ---------------------------------------------------------------------------------------------
// Memory
template <class F> __attribute__((always_inline)) inline void each(u32 m, F f) { for (; m; m &= m - 1) f(std::countr_zero(m)); }

// Words read by a wave: lane l gets WORDS words from base + at[l], word k into register d[k]. The caller has checked the addresses, which are below 2 GB from base.
template <int WORDS> __attribute__((always_inline)) inline void gather(u32 (*d)[32], const u8* base, const u32* at, u32 m) {
    const __m512i lo = _mm512_loadu_si512(at), hi = _mm512_loadu_si512(at + 16), step = _mm512_set1_epi32(WORDS * 4);
    const __m512i iota = _mm512_set_epi32(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0), first = _mm512_add_epi32(_mm512_set1_epi32(static_cast<int>(at[0])), _mm512_mullo_epi32(iota, step));
    if constexpr (WORDS == 1 || WORDS == 2 || WORDS == 4) {
        if (m == ~0u && _mm512_cmpneq_epi32_mask(lo, first) == 0 && _mm512_cmpneq_epi32_mask(hi, _mm512_add_epi32(first, _mm512_set1_epi32(WORDS * 64))) == 0) {   // one after the other
            const u8* const p = base + at[0];
            __m512i x[2 * WORDS];
            for (int k = 0; k < 2 * WORDS; ++k) x[k] = _mm512_loadu_si512(p + 64 * k);
            const __m512i even = _mm512_set_epi32(30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0), odd = _mm512_add_epi32(even, _mm512_set1_epi32(1));
            if constexpr (WORDS == 4) {   // words 0 2 0 2 .. and 1 3 1 3 .. of 8 lanes each
                __m512i y[8];
                for (int k = 0; k < 4; ++k) { y[k] = _mm512_permutex2var_epi32(x[2 * k], even, x[2 * k + 1]); y[4 + k] = _mm512_permutex2var_epi32(x[2 * k], odd, x[2 * k + 1]); }
                for (int h = 0; h < 2; ++h) {
                    _mm512_store_si512(d[0] + 16 * h, _mm512_permutex2var_epi32(y[2 * h], even, y[2 * h + 1]));
                    _mm512_store_si512(d[2] + 16 * h, _mm512_permutex2var_epi32(y[2 * h], odd, y[2 * h + 1]));
                    _mm512_store_si512(d[1] + 16 * h, _mm512_permutex2var_epi32(y[4 + 2 * h], even, y[4 + 2 * h + 1]));
                    _mm512_store_si512(d[3] + 16 * h, _mm512_permutex2var_epi32(y[4 + 2 * h], odd, y[4 + 2 * h + 1]));
                }
            } else if constexpr (WORDS == 2) {
                for (int h = 0; h < 2; ++h) {
                    _mm512_store_si512(d[0] + 16 * h, _mm512_permutex2var_epi32(x[2 * h], even, x[2 * h + 1]));
                    _mm512_store_si512(d[1] + 16 * h, _mm512_permutex2var_epi32(x[2 * h], odd, x[2 * h + 1]));
                }
            } else for (int h = 0; h < 2; ++h) _mm512_store_si512(d[0] + 16 * h, x[h]);
            return;
        }
    }
    const __mmask16 ml = static_cast<__mmask16>(m), mh = static_cast<__mmask16>(m >> 16);
    for (int k = 0; k < WORDS; ++k) {
        _mm512_store_si512(d[k], _mm512_mask_i32gather_epi32(_mm512_load_si512(d[k]), ml, lo, base + 4 * k, 1));
        _mm512_store_si512(d[k] + 16, _mm512_mask_i32gather_epi32(_mm512_load_si512(d[k] + 16), mh, hi, base + 4 * k, 1));
    }
}

// Addresses of the lanes of a flat or global instruction, and the lowest and the highest one
struct At { alignas(64) u64 a[32]; u64 low = ~0ull, high = 0; };
__attribute__((always_inline)) inline void addresses(const Wave& w, const Inst& i, int vaddr, int saddr, int bytes, At& t) {
    const Operand &v = i.s[vaddr], &s = i.s[saddr];
    const u32* const lo = w.v[v.reg].l;
    if (s.kind == Operand::S) {
        const u64 b = s64(w, s) + static_cast<u64>(i64{i.offset});
        for (int l = 0; l < 32; ++l) t.a[l] = b + (v.kind == Operand::V ? lo[l] : 0u);
    } else {
        const u32* const hi = w.v[v.reg + 1].l;
        for (int l = 0; l < 32; ++l) t.a[l] = (u64{hi[l]} << 32 | lo[l]) + static_cast<u64>(i64{i.offset});
    }
    __m512i low = _mm512_set1_epi64(-1), high = _mm512_setzero_si512();
    for (int q = 0; q < 4; ++q) {
        const __mmask8 m = static_cast<__mmask8>(w.exec() >> (8 * q));
        const __m512i x = _mm512_load_si512(t.a + 8 * q);
        low = _mm512_mask_min_epu64(low, m, low, x);
        high = _mm512_mask_max_epu64(high, m, high, x);
    }
    t.low = _mm512_reduce_min_epu64(low);
    t.high = _mm512_reduce_max_epu64(high);
    if (w.exec() == 0 || ranges().has(t.low, t.high + static_cast<u64>(bytes))) return;
    each(w.exec(), [&](int l) { if (!ranges().has(t.a[l], t.a[l] + static_cast<u64>(bytes))) fault(w, i, "access outside of the memory in use: " + ranges().describe(t.a[l], bytes), l); });
}
template <int WORDS> void load_words(Wave& w, const Inst& i) {
    w.works();
    At t;
    addresses(w, i, 0, 1, WORDS * 4, t);
    u32 (*const d)[32] = reinterpret_cast<u32 (*)[32]>(w.v[i.d.reg].l);
    if (!i.glc && t.high - t.low < 1u << 31 && w.exec()) {
        alignas(64) u32 at[32];
        for (int l = 0; l < 32; ++l) at[l] = static_cast<u32>(t.a[l] - t.low);
        gather<WORDS>(d, reinterpret_cast<const u8*>(t.low), at, w.exec());
        return;
    }
    each(w.exec(), [&](int l) {
        if constexpr (WORDS == 2) {   // one access: 64-bit values are records of a tag and a value
            const u64 x = __atomic_load_n(reinterpret_cast<const u64*>(t.a[l]), __ATOMIC_RELAXED);
            d[0][l] = static_cast<u32>(x);
            d[1][l] = static_cast<u32>(x >> 32);
        } else {
            u32 x[WORDS];
            std::memcpy(x, reinterpret_cast<const void*>(t.a[l]), sizeof x);
            for (int k = 0; k < WORDS; ++k) d[k][l] = x[k];
        }
    });
    if (i.glc) { w.vague = true; w.polled = w.pc; }
}
template <int WORDS> void store_words(Wave& w, const Inst& i) {
    w.works();
    At t;
    addresses(w, i, 0, 2, WORDS * 4, t);
    const u32 (*const d)[32] = reinterpret_cast<const u32 (*)[32]>(w.v[i.s[1].reg].l);
    each(w.exec(), [&](int l) {
        if constexpr (WORDS == 2) __atomic_store_n(reinterpret_cast<u64*>(t.a[l]), u64{d[1][l]} << 32 | d[0][l], __ATOMIC_RELAXED);
        else {
            u32 x[WORDS];
            for (int k = 0; k < WORDS; ++k) x[k] = d[k][l];
            std::memcpy(reinterpret_cast<void*>(t.a[l]), x, sizeof x);
        }
    });
}
// A byte or a half: T is what memory holds. PART 0: the whole register, 1: its lower half, 2: its upper half
template <class T, int PART> void place(u32& r, T x) {
    const u32 v = static_cast<u32>(static_cast<i32>(x));
    r = PART == 0 ? v : PART == 1 ? (r & 0xffff0000u) | (v & 0xffffu) : (r & 0xffffu) | v << 16;
}
template <class T, int PART> void load_small(Wave& w, const Inst& i) {
    w.works();
    At t;
    addresses(w, i, 0, 1, sizeof(T), t);
    each(w.exec(), [&](int l) {
        T x;
        std::memcpy(&x, reinterpret_cast<const void*>(t.a[l]), sizeof x);
        place<T, PART>(w.v[i.d.reg].l[l], x);
    });
}
template <class T, int SHIFT> void store_small(Wave& w, const Inst& i) {
    w.works();
    At t;
    addresses(w, i, 0, 2, sizeof(T), t);
    each(w.exec(), [&](int l) {
        const T x = static_cast<T>(w.v[i.s[1].reg].l[l] >> SHIFT);
        std::memcpy(reinterpret_cast<void*>(t.a[l]), &x, sizeof x);
    });
}
template <class T, bool SWAP = false> void atomic_op(Wave& w, const Inst& i) {
    w.works();
    At t;
    addresses(w, i, 0, 2, sizeof(T), t);
    each(w.exec(), [&](int l) {
        T x = w.v[i.s[1].reg].l[l];
        if constexpr (sizeof(T) == 8) x |= T{w.v[i.s[1].reg + 1].l[l]} << 32;
        T* const p = reinterpret_cast<T*>(t.a[l]);
        const T old = SWAP ? __atomic_exchange_n(p, x, __ATOMIC_SEQ_CST) : __atomic_fetch_add(p, x, __ATOMIC_SEQ_CST);
        if (i.glc) {
            w.v[i.d.reg].l[l] = static_cast<u32>(old);
            if constexpr (sizeof(T) == 8) w.v[i.d.reg + 1].l[l] = static_cast<u32>(old >> 32);
        }
    });
}
template <int WORDS> void load_scalar(Wave& w, const Inst& i) {
    const u64 a = s64(w, i.s[0]) + s32(w, i.s[1]) + static_cast<u64>(i64{i.offset});
    if (!ranges().has(a, a + WORDS * 4)) fault(w, i, "access outside of the memory in use: " + ranges().describe(a, WORDS * 4));
    u32 x[WORDS];
    if constexpr (WORDS == 1) x[0] = __atomic_load_n(reinterpret_cast<const u32*>(a), __ATOMIC_ACQUIRE);
    else std::memcpy(x, reinterpret_cast<const void*>(a), sizeof x);
    for (int k = 0; k < WORDS; ++k) w.s[i.d.reg + k] = x[k];
    if (i.glc) {
        const u32* const p = reinterpret_cast<const u32*>(a);
        const int k = w.seen[0].at == p || !w.seen[0].at ? 0 : 1;
        w.seen[k] = {p, WORDS};
        u32 h = 0;
        for (const u32 word : x) h = h * 0x01000193u + word;
        w.seen_sum[k] = h;
        w.polled = w.pc;
        w.vague = false;
    }
}

// Memory of the workgroup (LDS) and of a lane (scratch)
u8* local(const Wave& w, const Inst& i, u32 a, std::size_t bytes) {
    if (a + bytes > w.g->lds.size()) fault(w, i, "LDS address " + std::to_string(a) + " + " + std::to_string(bytes) + " outside of " + std::to_string(w.g->lds.size()) + " bytes");
    return w.g->lds.data() + a;
}
template <int WORDS, int PAIRS> void ds_load(Wave& w, const Inst& i) {
    const Vec addr = w.v[i.s[0].reg];
    const u32 last = static_cast<u32>(PAIRS == 1 ? i.offset : std::max(i.offset, i.offset1) * i.unit) + WORDS * 4, m = w.exec();
    const u32 high = std::max(_mm512_mask_reduce_max_epu32(static_cast<__mmask16>(m), _mm512_load_si512(addr.l)), _mm512_mask_reduce_max_epu32(static_cast<__mmask16>(m >> 16), _mm512_load_si512(addr.l + 16)));
    if (m && u64{high} + last <= w.g->lds.size()) {
        if constexpr (PAIRS == 1 && WORDS <= 2) {
            const Wave::Look look{reinterpret_cast<const u32*>(w.g->lds.data() + addr.l[std::countr_zero(m)] + i.offset), WORDS};
            const u32 sum = look.sum();
            if (w.mates[w.mate].pc != w.pc) w.mate ^= 1;
            Wave::Mate& a = w.mates[w.mate];
            const bool again = a.pc == w.pc && a.look.at == look.at && a.sum == sum;
            a = {look, sum, w.pc, again ? a.same + 1 : 0};
        } else w.works();
        for (int p = 0; p < PAIRS; ++p)
            gather<WORDS>(reinterpret_cast<u32 (*)[32]>(w.v[i.d.reg + p * WORDS].l), w.g->lds.data() + (PAIRS == 1 ? i.offset : (p ? i.offset1 : i.offset) * i.unit), addr.l, m);
        return;
    }
    each(m, [&](int l) {
        for (int p = 0; p < PAIRS; ++p) {
            const u32 a = addr.l[l] + static_cast<u32>(PAIRS == 1 ? i.offset : (p ? i.offset1 : i.offset) * i.unit);
            u32 x[WORDS];
            std::memcpy(x, local(w, i, a, sizeof x), sizeof x);
            for (int k = 0; k < WORDS; ++k) w.v[i.d.reg + p * WORDS + k].l[l] = x[k];
        }
    });
}
template <int WORDS, int PAIRS> void ds_store(Wave& w, const Inst& i) {
    w.works();
    each(w.exec(), [&](int l) {
        for (int p = 0; p < PAIRS; ++p) {
            const u32 a = w.v[i.s[0].reg].l[l] + static_cast<u32>(PAIRS == 1 ? i.offset : (p ? i.offset1 : i.offset) * i.unit);
            u32 x[WORDS];
            for (int k = 0; k < WORDS; ++k) x[k] = w.v[i.s[1 + p].reg + k].l[l];
            std::memcpy(local(w, i, a, sizeof x), x, sizeof x);
        }
    });
}
template <class T, int PART> void ds_load_small(Wave& w, const Inst& i) {
    const Vec addr = w.v[i.s[0].reg];
    each(w.exec(), [&](int l) {
        T x;
        std::memcpy(&x, local(w, i, addr.l[l] + static_cast<u32>(i.offset), sizeof x), sizeof x);
        place<T, PART>(w.v[i.d.reg].l[l], x);
    });
}
template <class T, int SHIFT> void ds_store_small(Wave& w, const Inst& i) {
    w.works();
    each(w.exec(), [&](int l) {
        const T x = static_cast<T>(w.v[i.s[1].reg].l[l] >> SHIFT);
        std::memcpy(local(w, i, w.v[i.s[0].reg].l[l] + static_cast<u32>(i.offset), sizeof x), &x, sizeof x);
    });
}
template <class T, auto F, bool RETURN> void ds_atomic(Wave& w, const Inst& i) {
    w.works();
    const Vec addr = w.v[i.s[0].reg];
    each(w.exec(), [&](int l) {
        u8* const p = local(w, i, addr.l[l] + static_cast<u32>(i.offset), sizeof(T));
        T old, x = w.v[i.s[1].reg].l[l];
        if constexpr (sizeof(T) == 8) x |= T{w.v[i.s[1].reg + 1].l[l]} << 32;
        std::memcpy(&old, p, sizeof old);
        x = F(old, x);
        std::memcpy(p, &x, sizeof x);
        if constexpr (RETURN) w.v[i.d.reg].l[l] = static_cast<u32>(old);
    });
}
// Source 1 is the new value, source 2 the one it replaces
void ds_compare_store(Wave& w, const Inst& i) {
    w.works();
    const Vec addr = w.v[i.s[0].reg], x = w.v[i.s[1].reg], expected = w.v[i.s[2].reg];
    each(w.exec(), [&](int l) {
        u8* const p = local(w, i, addr.l[l] + static_cast<u32>(i.offset), 4);
        u32 old;
        std::memcpy(&old, p, 4);
        if (old == expected.l[l]) std::memcpy(p, &x.l[l], 4);
        w.v[i.d.reg].l[l] = old;
    });
}
u8* scratch_at(const Wave& w, const Inst& i, int l, int vaddr, int saddr, std::size_t bytes) {
    const u32 a = (i.s[vaddr].kind == Operand::V ? w.v[i.s[vaddr].reg].l[l] : 0u) + (i.s[saddr].kind == Operand::S ? w.s[i.s[saddr].reg] : 0u) + static_cast<u32>(i.offset);
    if (a + bytes > w.g->scratch_bytes) fault(w, i, "scratch address " + std::to_string(a) + " outside of " + std::to_string(w.g->scratch_bytes) + " bytes");
    return w.scratch + static_cast<std::size_t>(l) * w.g->scratch_bytes + a;
}
template <int WORDS> void scratch_load(Wave& w, const Inst& i) {
    each(w.exec(), [&](int l) {
        u32 x[WORDS];
        std::memcpy(x, scratch_at(w, i, l, 0, 1, sizeof x), sizeof x);
        for (int k = 0; k < WORDS; ++k) w.v[i.d.reg + k].l[l] = x[k];
    });
}
template <int WORDS> void scratch_store(Wave& w, const Inst& i) {
    each(w.exec(), [&](int l) {
        u32 x[WORDS];
        for (int k = 0; k < WORDS; ++k) x[k] = w.v[i.s[1].reg + k].l[l];
        std::memcpy(scratch_at(w, i, l, 0, 2, sizeof x), x, sizeof x);
    });
}

// ---------------------------------------------------------------------------------------------
// Scalar instructions
template <auto F> void sop(Wave& w, const Inst& i) { set32(w, i.d, F(s32(w, i.s[0]), s32(w, i.s[1]), w.scc)); }                        // sets SCC through its third argument
template <auto F> void sop_nz(Wave& w, const Inst& i) { const u32 r = F(s32(w, i.s[0]), s32(w, i.s[1])); set32(w, i.d, r); w.scc = r != 0; }
template <auto F> void sop64_nz(Wave& w, const Inst& i) { const u64 r = F(s64(w, i.s[0]), s64(w, i.s[1])); set64(w, i.d, r); w.scc = r != 0; }
template <auto F> void sshift64(Wave& w, const Inst& i) { const u64 r = F(s64(w, i.s[0]), s32(w, i.s[1]) & 63); set64(w, i.d, r); w.scc = r != 0; }
template <auto F> void scmp(Wave& w, const Inst& i) { w.scc = F(s32(w, i.s[0]), s32(w, i.s[1])); }
template <auto F> void scmp64(Wave& w, const Inst& i) { w.scc = F(s64(w, i.s[0]), s64(w, i.s[1])); }
template <auto F> void saveexec(Wave& w, const Inst& i) {
    const u32 s = s32(w, i.s[0]), old = w.exec();
    set32(w, i.d, old);
    w.exec() = F(s, old);
    w.scc = w.exec() != 0;
}
template <int N> u32 shift_add(u32 a, u32 b, bool& scc) { const u64 r = (u64{a} << N) + b; scc = r >> 32 != 0; return static_cast<u32>(r); }

void jump(Wave& w, const Inst& i) {
    if (i.target < w.polled && w.polled <= w.pc && w.pc - i.target < 1024) w.state = Wave::Poll;
    else if (w.mates[w.mate].same >= 16 && w.pc - i.target < 1024) {
        const auto inside = [&](const Wave::Mate& a) { return i.target < a.pc && a.pc <= w.pc; };
        const Wave::Mate &a = w.mates[w.mate], &b = w.mates[w.mate ^ 1];
        const bool both = inside(b) && b.same + 1 >= a.same;        // the loop has two such loads
        if (inside(a) && (both || !inside(b) || b.same + 16 < a.same)) {
            w.state = Wave::Poll;
            w.seen[0] = a.look;
            w.seen_sum[0] = a.sum;
            w.seen[1] = both ? b.look : Wave::Look{};
            w.seen_sum[1] = b.sum;
            w.vague = false;
            w.works();
        }
    }
    w.pc = i.target;
}
template <auto F> void branch(Wave& w, const Inst& i) { if (F(w)) jump(w, i); }

constexpr Entry S2(Fn f, Type t = B32) { return {f, nullptr, Plain, {t, t, B32, B32}, 0}; }
constexpr Entry SS(Fn f, Type t = B32) { return {f, nullptr, Sources, {t, t, B32, B32}, 0}; }
constexpr Entry BR(Fn f) { return {f, nullptr, Branch, {}, 0}; }
constexpr Entry MEM(Fn f, u16 unit = 0) { return {f, nullptr, Memory, {}, unit}; }
constexpr Entry FN(Fn f, Form form = Plain, std::array<Type, 4> t = {B32, B32, B32, B32}, Calc c = nullptr) { return {f, c, form, t, 0}; }

#define V1(A, ...) vop<[](A a) { return __VA_ARGS__; }>()
#define V2(A, B, ...) vop<[](A a, B b) { return __VA_ARGS__; }>()
#define V3(A, B, C, ...) vop<[](A a, B b, C c) { return __VA_ARGS__; }>()
#define FMA(FORM) vop<[](float a, float b, float c) { return __builtin_fmaf(a, b, c); }>(FORM)

const std::unordered_map<std::string_view, Entry>& table() {
    static const std::unordered_map<std::string_view, Entry> t = [] {
        std::unordered_map<std::string_view, Entry> m = {
            // floating point
            {"v_add_f32", V2(float, float, a + b)}, {"v_sub_f32", V2(float, float, a - b)}, {"v_subrev_f32", V2(float, float, b - a)}, {"v_mul_f32", V2(float, float, a * b)},
            {"v_fma_f32", FMA(Plain)}, {"v_fmac_f32", FMA(Fmac)}, {"v_fmaak_f32", FMA(Fmaak)}, {"v_fmamk_f32", FMA(Fmamk)},
            {"v_max_f32", V2(float, float, fmax_of(a, b))}, {"v_min_f32", V2(float, float, fmin_of(a, b))}, {"v_max3_f32", V3(float, float, float, fmax_of(fmax_of(a, b), c))},
            {"v_maxmin_f32", V3(float, float, float, fmin_of(fmax_of(a, b), c))},
            {"v_rcp_f32", V1(float, 1.0f / a)}, {"v_rcp_iflag_f32", V1(float, 1.0f / a)}, {"v_sqrt_f32", V1(float, __builtin_sqrtf(a))}, {"v_rsq_f32", V1(float, (float)(1.0 / __builtin_sqrt(a)))}, {"v_exp_f32", V1(float, ::exp2f(a))},
            {"v_rndne_f32", V1(float, __builtin_rintf(a))}, {"v_trunc_f32", V1(float, __builtin_truncf(a))}, {"v_floor_f32", V1(float, __builtin_floorf(a))},
            {"v_ldexp_f32", V2(float, i32, ldexp_of(a, b))}, {"v_frexp_mant_f32", V1(float, std::isfinite(a) ? [](float x) { int e; return std::frexp(x, &e); }(a) : a)},
            {"v_frexp_exp_i32_f32", V1(float, std::isfinite(a) ? [](float x) { int e; std::frexp(x, &e); return e; }(a) : 0)},
            {"v_add_f64", V2(double, double, a + b)}, {"v_mul_f64", V2(double, double, a * b)}, {"v_fma_f64", V3(double, double, double, __builtin_fma(a, b, c))}, {"v_rcp_f64", V1(double, 1.0 / a)},
            {"v_trunc_f64", V1(double, __builtin_trunc(a))}, {"v_floor_f64", V1(double, __builtin_floor(a))}, {"v_ceil_f64", V1(double, __builtin_ceil(a))},
            {"v_ldexp_f64", V2(double, i32, std::ldexp(a, b))},
            {"v_div_scale_f32", FN(div_scale_f32, TwoOut, {F32, F32, F32, F32})}, {"v_div_scale_f64", FN(div_scale_f64, TwoOut, {F64, F64, F64, F64})},
            {"v_div_fmas_f32", FN(div_fmas<float, 32>, Plain, {F32, F32, F32, F32})}, {"v_div_fmas_f64", FN(div_fmas<double, 64>, Plain, {F64, F64, F64, F64})},
            {"v_div_fixup_f32", FN(div_fixup_f32, Plain, {F32, F32, F32, F32})}, {"v_div_fixup_f64", V3(double, double, double, div_fixup(a, b, c))},
            {"v_fma_mix_f32", FN(fma_mix<float>, Plain, {F32, F32, F32, F32})}, {"v_fma_mixlo_f16", FN(fma_mix<f16>, Plain, {F32, F32, F32, F32})}, {"v_fma_mixhi_f16", FN(fma_mix<f16>, Plain, {F32, F32, F32, F32})},
            {"v_wmma_f32_16x16x16_f16", FN(wmma<false>)}, {"v_wmma_f32_16x16x16_bf16", FN(wmma<true>)},
            // conversions
            {"v_cvt_f32_i32", V1(i32, static_cast<float>(a))}, {"v_cvt_f32_u32", V1(u32, static_cast<float>(a))}, {"v_cvt_f32_ubyte0", V1(u32, static_cast<float>(static_cast<i32>(a & 255)))},
            {"v_cvt_f32_ubyte1", V1(u32, static_cast<float>(static_cast<i32>(a >> 8 & 255)))}, {"v_cvt_f32_ubyte2", V1(u32, static_cast<float>(static_cast<i32>(a >> 16 & 255)))},
            {"v_cvt_f32_ubyte3", V1(u32, static_cast<float>(static_cast<i32>(a >> 24)))},
            {"v_cvt_i32_f32", V1(float, a != a ? 0 : a >= 2147483648.0f ? 2147483647 : a <= -2147483648.0f ? -2147483647 - 1 : static_cast<i32>(a))},
            {"v_cvt_u32_f32", V1(float, !(a > 0) ? 0u : a >= 4294967296.0f ? ~0u : static_cast<u32>(static_cast<i64>(a)))},
            {"v_cvt_u32_f64", V1(double, !(a > 0) ? 0u : a >= 4294967296.0 ? ~0u : static_cast<u32>(static_cast<i64>(a)))},
            {"v_cvt_f64_f32", V1(float, static_cast<double>(a))}, {"v_cvt_f32_f64", V1(double, static_cast<float>(a))}, {"v_cvt_f64_u32", V1(u32, static_cast<double>(a))},
            {"v_cvt_f32_f16", V1(f16, static_cast<float>(a))}, {"v_cvt_f16_f32", V1(float, static_cast<f16>(a))},
            // integers
            {"v_mov_b32", V1(u32, a)}, {"v_not_b32", V1(u32, ~a)}, {"v_and_b32", V2(u32, u32, a & b)}, {"v_or_b32", V2(u32, u32, a | b)}, {"v_xor_b32", V2(u32, u32, a ^ b)},
            {"v_add_nc_u32", V2(u32, u32, a + b)}, {"v_sub_nc_u32", V2(u32, u32, a - b)}, {"v_subrev_nc_u32", V2(u32, u32, b - a)},
            {"v_lshlrev_b32", V2(u32, u32, b << (a & 31))}, {"v_lshrrev_b32", V2(u32, u32, b >> (a & 31))}, {"v_ashrrev_i32", V2(u32, i32, b >> (a & 31))},
            {"v_lshlrev_b64", V2(u32, u64, b << (a & 63))}, {"v_lshrrev_b64", V2(u32, u64, b >> (a & 63))},
            {"v_mul_lo_u32", V2(u32, u32, a * b)}, {"v_mul_hi_u32", V2(u32, u32, static_cast<u32>(u64{a} * b >> 32))}, {"v_mul_hi_i32", V2(i32, i32, static_cast<i32>(i64{a} * b >> 32))},
            {"v_mul_u32_u24", V2(u32, u32, (a & 0xffffffu) * (b & 0xffffffu))}, {"v_mul_hi_u32_u24", V2(u32, u32, static_cast<u32>(u64{a & 0xffffffu} * (b & 0xffffffu) >> 32))},
            {"v_mul_i32_i24", V2(u32, u32, static_cast<u32>(i24(a)) * static_cast<u32>(i24(b)))},
            {"v_mad_u32_u24", V3(u32, u32, u32, (a & 0xffffffu) * (b & 0xffffffu) + c)}, {"v_mad_i32_i24", V3(u32, u32, u32, static_cast<u32>(i24(a)) * static_cast<u32>(i24(b)) + c)},
            {"v_add3_u32", V3(u32, u32, u32, a + b + c)}, {"v_lshl_add_u32", V3(u32, u32, u32, (a << (b & 31)) + c)}, {"v_add_lshl_u32", V3(u32, u32, u32, (a + b) << (c & 31))},
            {"v_lshl_or_b32", V3(u32, u32, u32, (a << (b & 31)) | c)}, {"v_and_or_b32", V3(u32, u32, u32, (a & b) | c)}, {"v_or3_b32", V3(u32, u32, u32, a | b | c)},
            {"v_xor3_b32", V3(u32, u32, u32, a ^ b ^ c)}, {"v_xad_u32", V3(u32, u32, u32, (a ^ b) + c)}, {"v_bfi_b32", V3(u32, u32, u32, (a & b) | (~a & c))},
            {"v_bfe_u32", V3(u32, u32, u32, (a >> (b & 31)) & ((1u << (c & 31)) - 1u))},
            {"v_bfe_i32", V3(i32, u32, u32, (c & 31) == 0 ? 0 : static_cast<i32>(static_cast<u32>(a >> (b & 31)) << (32 - (c & 31))) >> (32 - (c & 31)))},
            {"v_alignbit_b32", V3(u32, u32, u16, static_cast<u32>((u64{a} << 32 | b) >> (c & 31)))}, {"v_perm_b32", V3(u32, u32, u32, perm(a, b, c))},
            {"v_bfrev_b32", V1(u32, reversed(a))}, {"v_bcnt_u32_b32", V2(u32, u32, static_cast<u32>(std::popcount(a)) + b)},
            {"v_clz_i32_u32", V1(u32, a ? std::countl_zero(a) : -1)}, {"v_ctz_i32_b32", V1(u32, a ? std::countr_zero(a) : -1)},
            {"v_min_i32", V2(i32, i32, a < b ? a : b)}, {"v_max_i32", V2(i32, i32, a > b ? a : b)}, {"v_min_u32", V2(u32, u32, a < b ? a : b)}, {"v_max_u32", V2(u32, u32, a > b ? a : b)},
            {"v_med3_i32", V3(i32, i32, i32, std::max(std::min(a, b), std::min(std::max(a, b), c)))}, {"v_maxmin_i32", V3(i32, i32, i32, std::min(std::max(a, b), c))},
            {"v_max3_i32", V3(i32, i32, i32, std::max(std::max(a, b), c))}, {"v_min3_i32", V3(i32, i32, i32, std::min(std::min(a, b), c))},
            {"v_dot4_i32_iu8", FN(dot4)},
            {"v_add_co_u32", FN(carry<[](u64 a, u64 b, u64) { return a + b; }>, TwoOut)}, {"v_sub_co_u32", FN(carry<[](u64 a, u64 b, u64) { return a - b; }>, TwoOut)},
            {"v_add_co_ci_u32", FN(carry<[](u64 a, u64 b, u64 c) { return a + b + c; }>, TwoOut)}, {"v_sub_co_ci_u32", FN(carry<[](u64 a, u64 b, u64 c) { return a - b - c; }>, TwoOut)},
            {"v_subrev_co_ci_u32", FN(carry<[](u64 a, u64 b, u64 c) { return b - a - c; }>, TwoOut)},
            {"v_mad_u64_u32", FN(mad64<u32, u64>, TwoOut, {B32, B32, B64, B32})}, {"v_mad_i64_i32", FN(mad64<i32, i64>, TwoOut, {B32, B32, I64, B32})},
            {"v_cndmask_b32", FN(cndmask<u32>, Cond, {B32, B32, B32, B32}, cndmask_calc)}, {"v_cndmask_b16", FN(cndmask<u16>, Cond, {B16, B16, B32, B32})},
            {"v_mov_b16", V1(u16, a)}, {"v_and_b16", V2(u16, u16, static_cast<u16>(a & b))}, {"v_or_b16", V2(u16, u16, static_cast<u16>(a | b))}, {"v_xor_b16", V2(u16, u16, static_cast<u16>(a ^ b))},
            {"v_lshlrev_b16", V2(u16, u16, static_cast<u16>(b << (a & 15)))}, {"v_lshrrev_b16", V2(u16, u16, static_cast<u16>(b >> (a & 15)))}, {"v_ashrrev_i16", V2(u16, i16, static_cast<i16>(b >> (a & 15)))},
            {"v_mul_lo_u16", V2(u16, u16, static_cast<u16>(u32{a} * b))}, {"v_sub_nc_u16", V2(u16, u16, static_cast<u16>(a - b))}, {"v_add_nc_u16", V2(u16, u16, static_cast<u16>(a + b))},
            {"v_pk_lshlrev_b16", FN(packed<[](u16 a, u16 b) { return b << (a & 15); }>)}, {"v_pk_lshrrev_b16", FN(packed<[](u16 a, u16 b) { return b >> (a & 15); }>)},
            {"v_pk_sub_u16", FN(packed<[](u16 a, u16 b) { return a - b; }>)},
            {"v_pk_add_f16", FN(packed<[](u16 a, u16 b) { return std::bit_cast<u16>(static_cast<f16>(std::bit_cast<f16>(a) + std::bit_cast<f16>(b))); }>, Plain, {F16, F16, B32, B32})},
            {"v_pk_mul_f16", FN(packed<[](u16 a, u16 b) { return std::bit_cast<u16>(static_cast<f16>(std::bit_cast<f16>(a) * std::bit_cast<f16>(b))); }>, Plain, {F16, F16, B32, B32})},
            // lanes
            {"v_readfirstlane_b32", FN(readfirstlane)}, {"v_readlane_b32", FN(readlane)}, {"v_writelane_b32", FN(writelane)}, {"v_movrels_b32", FN(movrels)}, {"v_mbcnt_lo_u32_b32", FN(mbcnt)},
            {"v_permlanex16_b32", FN(permlanex16)}, {"ds_swizzle_b32", FN(swizzle)}, {"ds_bpermute_b32", FN(bpermute)},
            {"v_cmp_class_f32", FN(cmp_class_f32, Plain, {F32, B32, B32, B32})},
            // memory
            {"flat_load_b32", MEM(load_words<1>)}, {"flat_load_b64", MEM(load_words<2>)}, {"flat_load_b96", MEM(load_words<3>)}, {"flat_load_b128", MEM(load_words<4>)},
            {"flat_store_b32", MEM(store_words<1>)}, {"flat_store_b64", MEM(store_words<2>)}, {"flat_store_b96", MEM(store_words<3>)}, {"flat_store_b128", MEM(store_words<4>)},
            {"flat_load_u8", MEM(load_small<u8, 0>)}, {"flat_load_i8", MEM(load_small<std::int8_t, 0>)}, {"flat_load_u16", MEM(load_small<u16, 0>)}, {"flat_load_i16", MEM(load_small<i16, 0>)},
            {"flat_load_d16_u8", MEM(load_small<u8, 1>)}, {"flat_load_d16_hi_u8", MEM(load_small<u8, 2>)}, {"flat_load_d16_i8", MEM(load_small<std::int8_t, 1>)}, {"flat_load_d16_hi_i8", MEM(load_small<std::int8_t, 2>)},
            {"flat_load_d16_b16", MEM(load_small<u16, 1>)}, {"flat_load_d16_hi_b16", MEM(load_small<u16, 2>)},
            {"flat_store_b8", MEM(store_small<u8, 0>)}, {"flat_store_b16", MEM(store_small<u16, 0>)}, {"flat_store_d16_hi_b16", MEM(store_small<u16, 16>)},
            {"flat_atomic_add_u32", MEM(atomic_op<u32>)}, {"flat_atomic_add_u64", MEM(atomic_op<u64>)}, {"flat_atomic_swap_b32", MEM(atomic_op<u32, true>)},
            {"scratch_load_b32", MEM(scratch_load<1>)}, {"scratch_load_b64", MEM(scratch_load<2>)}, {"scratch_load_b96", MEM(scratch_load<3>)}, {"scratch_load_b128", MEM(scratch_load<4>)},
            {"scratch_store_b32", MEM(scratch_store<1>)}, {"scratch_store_b64", MEM(scratch_store<2>)}, {"scratch_store_b96", MEM(scratch_store<3>)}, {"scratch_store_b128", MEM(scratch_store<4>)},
            {"ds_load_b32", MEM(ds_load<1, 1>)}, {"ds_load_b64", MEM(ds_load<2, 1>)}, {"ds_load_b96", MEM(ds_load<3, 1>)}, {"ds_load_b128", MEM(ds_load<4, 1>)},
            {"ds_load_2addr_b32", MEM(ds_load<1, 2>, 4)}, {"ds_load_2addr_b64", MEM(ds_load<2, 2>, 8)}, {"ds_load_2addr_stride64_b32", MEM(ds_load<1, 2>, 64 * 4)}, {"ds_load_2addr_stride64_b64", MEM(ds_load<2, 2>, 64 * 8)},
            {"ds_store_b32", MEM(ds_store<1, 1>)}, {"ds_store_b64", MEM(ds_store<2, 1>)}, {"ds_store_b96", MEM(ds_store<3, 1>)}, {"ds_store_b128", MEM(ds_store<4, 1>)},
            {"ds_store_2addr_b32", MEM(ds_store<1, 2>, 4)}, {"ds_store_2addr_b64", MEM(ds_store<2, 2>, 8)}, {"ds_store_2addr_stride64_b32", MEM(ds_store<1, 2>, 64 * 4)}, {"ds_store_2addr_stride64_b64", MEM(ds_store<2, 2>, 64 * 8)},
            {"ds_load_u8", MEM(ds_load_small<u8, 0>)}, {"ds_load_i8", MEM(ds_load_small<std::int8_t, 0>)}, {"ds_load_u16", MEM(ds_load_small<u16, 0>)}, {"ds_load_i16", MEM(ds_load_small<i16, 0>)},
            {"ds_load_u16_d16", MEM(ds_load_small<u16, 1>)}, {"ds_load_u16_d16_hi", MEM(ds_load_small<u16, 2>)},
            {"ds_load_u8_d16", MEM(ds_load_small<u8, 1>)}, {"ds_load_u8_d16_hi", MEM(ds_load_small<u8, 2>)}, {"ds_load_i8_d16", MEM(ds_load_small<std::int8_t, 1>)}, {"ds_load_i8_d16_hi", MEM(ds_load_small<std::int8_t, 2>)},
            {"ds_store_b8", MEM(ds_store_small<u8, 0>)}, {"ds_store_b16", MEM(ds_store_small<u16, 0>)}, {"ds_store_b16_d16_hi", MEM(ds_store_small<u16, 16>)},
            {"ds_add_u32", MEM(ds_atomic<u32, [](u32 a, u32 b) { return a + b; }, false>)}, {"ds_add_rtn_u32", MEM(ds_atomic<u32, [](u32 a, u32 b) { return a + b; }, true>)},
            {"ds_add_u64", MEM(ds_atomic<u64, [](u64 a, u64 b) { return a + b; }, false>)}, {"ds_max_u32", MEM(ds_atomic<u32, [](u32 a, u32 b) { return a > b ? a : b; }, false>)},
            {"ds_or_b32", MEM(ds_atomic<u32, [](u32 a, u32 b) { return a | b; }, false>)}, {"ds_cmpstore_rtn_b32", MEM(ds_compare_store)},
            {"s_load_b32", MEM(load_scalar<1>)}, {"s_load_b64", MEM(load_scalar<2>)}, {"s_load_b128", MEM(load_scalar<4>)}, {"s_load_b256", MEM(load_scalar<8>)}, {"s_load_b512", MEM(load_scalar<16>)},
            // scalar
            {"s_mov_b32", S2([](Wave& w, const Inst& i) { set32(w, i.d, s32(w, i.s[0])); })}, {"s_movk_i32", S2([](Wave& w, const Inst& i) { set32(w, i.d, static_cast<u32>(i32{static_cast<i16>(s32(w, i.s[0]))})); })},
            {"s_mov_b64", S2([](Wave& w, const Inst& i) { set64(w, i.d, s64(w, i.s[0])); }, B64)},
            {"s_cselect_b32", S2([](Wave& w, const Inst& i) { set32(w, i.d, s32(w, i.s[w.scc ? 0 : 1])); })},
            {"s_add_u32", S2(sop<[](u32 a, u32 b, bool& c) { const u32 r = a + b; c = r < a; return r; }>)}, {"s_sub_u32", S2(sop<[](u32 a, u32 b, bool& c) { c = b > a; return a - b; }>)},
            {"s_addc_u32", S2(sop<[](u32 a, u32 b, bool& c) { const u64 r = u64{a} + b + c; c = r >> 32 != 0; return static_cast<u32>(r); }>)},
            {"s_subb_u32", S2(sop<[](u32 a, u32 b, bool& c) { const u64 r = u64{a} - b - c; c = r >> 32 != 0; return static_cast<u32>(r); }>)},
            {"s_add_i32", S2(sop<[](u32 a, u32 b, bool& c) { i32 r; c = __builtin_add_overflow(static_cast<i32>(a), static_cast<i32>(b), &r); return static_cast<u32>(r); }>)},
            {"s_sub_i32", S2(sop<[](u32 a, u32 b, bool& c) { i32 r; c = __builtin_sub_overflow(static_cast<i32>(a), static_cast<i32>(b), &r); return static_cast<u32>(r); }>)},
            {"s_addk_i32", FN([](Wave& w, const Inst& i) { i32 r; w.scc = __builtin_add_overflow(static_cast<i32>(w.s[i.d.reg]), i32{static_cast<i16>(s32(w, i.s[0]))}, &r); set32(w, i.d, static_cast<u32>(r)); })},
            {"s_mulk_i32", FN([](Wave& w, const Inst& i) { set32(w, i.d, w.s[i.d.reg] * static_cast<u32>(i32{static_cast<i16>(s32(w, i.s[0]))})); })},
            {"s_mul_i32", S2(sop<[](u32 a, u32 b, bool&) { return a * b; }>)}, {"s_mul_hi_u32", S2(sop<[](u32 a, u32 b, bool&) { return static_cast<u32>(u64{a} * b >> 32); }>)},
            {"s_mul_hi_i32", S2(sop<[](u32 a, u32 b, bool&) { return static_cast<u32>(i64{static_cast<i32>(a)} * static_cast<i32>(b) >> 32); }>)},
            {"s_lshl1_add_u32", S2(sop<shift_add<1>>)}, {"s_lshl2_add_u32", S2(sop<shift_add<2>>)}, {"s_lshl3_add_u32", S2(sop<shift_add<3>>)}, {"s_lshl4_add_u32", S2(sop<shift_add<4>>)},
            {"s_min_i32", S2(sop<[](u32 a, u32 b, bool& c) { c = static_cast<i32>(a) < static_cast<i32>(b); return c ? a : b; }>)}, {"s_max_i32", S2(sop<[](u32 a, u32 b, bool& c) { c = static_cast<i32>(a) > static_cast<i32>(b); return c ? a : b; }>)},
            {"s_min_u32", S2(sop<[](u32 a, u32 b, bool& c) { c = a < b; return c ? a : b; }>)}, {"s_max_u32", S2(sop<[](u32 a, u32 b, bool& c) { c = a > b; return c ? a : b; }>)},
            {"s_and_b32", S2(sop_nz<[](u32 a, u32 b) { return a & b; }>)}, {"s_or_b32", S2(sop_nz<[](u32 a, u32 b) { return a | b; }>)}, {"s_xor_b32", S2(sop_nz<[](u32 a, u32 b) { return a ^ b; }>)},
            {"s_and_not1_b32", S2(sop_nz<[](u32 a, u32 b) { return a & ~b; }>)}, {"s_or_not1_b32", S2(sop_nz<[](u32 a, u32 b) { return a | ~b; }>)}, {"s_nor_b32", S2(sop_nz<[](u32 a, u32 b) { return ~(a | b); }>)},
            {"s_not_b32", S2(sop_nz<[](u32 a, u32) { return ~a; }>)}, {"s_lshl_b32", S2(sop_nz<[](u32 a, u32 b) { return a << (b & 31); }>)}, {"s_lshr_b32", S2(sop_nz<[](u32 a, u32 b) { return a >> (b & 31); }>)},
            {"s_ashr_i32", S2(sop_nz<[](u32 a, u32 b) { return static_cast<u32>(static_cast<i32>(a) >> (b & 31)); }>)}, {"s_abs_i32", S2(sop_nz<[](u32 a, u32) { return static_cast<i32>(a) < 0 ? 0u - a : a; }>)},
            {"s_bcnt1_i32_b32", S2(sop_nz<[](u32 a, u32) { return static_cast<u32>(std::popcount(a)); }>)},
            {"s_bcnt1_i32_b64", FN([](Wave& w, const Inst& i) { const u32 r = static_cast<u32>(std::popcount(s64(w, i.s[0]))); set32(w, i.d, r); w.scc = r != 0; }, Plain, {B64, B32, B32, B32})},
            {"s_bfe_u32", S2(sop_nz<[](u32 a, u32 b) { const u32 n = b >> 16 & 127; return n >= 32 ? a >> (b & 31) : (a >> (b & 31)) & ((1u << n) - 1u); }>)},
            {"s_bfe_i32", S2(sop_nz<[](u32 a, u32 b) { const u32 o = b & 31, n = std::min(b >> 16 & 127, 32 - o); return n == 0 ? 0u : static_cast<u32>(static_cast<i32>(a << (32 - o - n)) >> (32 - n)); }>)},
            {"s_bfm_b32", S2(sop<[](u32 a, u32 b, bool&) { return ((1u << (a & 31)) - 1u) << (b & 31); }>)}, {"s_brev_b32", S2(sop<[](u32 a, u32, bool&) { return reversed(a); }>)},
            {"s_ctz_i32_b32", S2(sop<[](u32 a, u32, bool&) { return a ? static_cast<u32>(std::countr_zero(a)) : ~0u; }>)}, {"s_clz_i32_u32", S2(sop<[](u32 a, u32, bool&) { return a ? static_cast<u32>(std::countl_zero(a)) : ~0u; }>)},
            {"s_sext_i32_i8", S2(sop<[](u32 a, u32, bool&) { return static_cast<u32>(i32{static_cast<std::int8_t>(a)}); }>)},
            {"s_bitset1_b32", FN([](Wave& w, const Inst& i) { set32(w, i.d, w.s[i.d.reg] | 1u << (s32(w, i.s[0]) & 31)); })},
            {"s_or_b64", S2(sop64_nz<[](u64 a, u64 b) { return a | b; }>, B64)}, {"s_xor_b64", S2(sop64_nz<[](u64 a, u64 b) { return a ^ b; }>, B64)}, {"s_and_b64", S2(sop64_nz<[](u64 a, u64 b) { return a & b; }>, B64)},
            {"s_lshl_b64", FN(sshift64<[](u64 a, u32 b) { return a << b; }>, Plain, {B64, B32, B32, B32})}, {"s_lshr_b64", FN(sshift64<[](u64 a, u32 b) { return a >> b; }>, Plain, {B64, B32, B32, B32})},
            {"s_and_saveexec_b32", S2(saveexec<[](u32 s, u32 e) { return s & e; }>)}, {"s_or_saveexec_b32", S2(saveexec<[](u32 s, u32 e) { return s | e; }>)}, {"s_and_not1_saveexec_b32", S2(saveexec<[](u32 s, u32 e) { return s & ~e; }>)},
            {"s_cmp_eq_u32", SS(scmp<[](u32 a, u32 b) { return a == b; }>)}, {"s_cmp_lg_u32", SS(scmp<[](u32 a, u32 b) { return a != b; }>)}, {"s_cmp_eq_i32", SS(scmp<[](u32 a, u32 b) { return a == b; }>)}, {"s_cmp_lg_i32", SS(scmp<[](u32 a, u32 b) { return a != b; }>)},
            {"s_cmp_lt_u32", SS(scmp<[](u32 a, u32 b) { return a < b; }>)}, {"s_cmp_le_u32", SS(scmp<[](u32 a, u32 b) { return a <= b; }>)}, {"s_cmp_gt_u32", SS(scmp<[](u32 a, u32 b) { return a > b; }>)}, {"s_cmp_ge_u32", SS(scmp<[](u32 a, u32 b) { return a >= b; }>)},
            {"s_cmp_lt_i32", SS(scmp<[](u32 a, u32 b) { return static_cast<i32>(a) < static_cast<i32>(b); }>)}, {"s_cmp_le_i32", SS(scmp<[](u32 a, u32 b) { return static_cast<i32>(a) <= static_cast<i32>(b); }>)},
            {"s_cmp_gt_i32", SS(scmp<[](u32 a, u32 b) { return static_cast<i32>(a) > static_cast<i32>(b); }>)}, {"s_cmp_ge_i32", SS(scmp<[](u32 a, u32 b) { return static_cast<i32>(a) >= static_cast<i32>(b); }>)},
            {"s_cmp_eq_u64", SS(scmp64<[](u64 a, u64 b) { return a == b; }>, B64)}, {"s_cmp_lg_u64", SS(scmp64<[](u64 a, u64 b) { return a != b; }>, B64)},
            {"s_bitcmp0_b32", SS(scmp<[](u32 a, u32 b) { return !(a >> (b & 31) & 1); }>)}, {"s_bitcmp1_b32", SS(scmp<[](u32 a, u32 b) { return (a >> (b & 31) & 1) != 0; }>)},
            {"s_branch", BR(branch<[](const Wave&) { return true; }>)}, {"s_cbranch_scc0", BR(branch<[](const Wave& w) { return !w.scc; }>)}, {"s_cbranch_scc1", BR(branch<[](const Wave& w) { return w.scc; }>)},
            {"s_cbranch_vccz", BR(branch<[](const Wave& w) { return w.s[VCC] == 0; }>)}, {"s_cbranch_vccnz", BR(branch<[](const Wave& w) { return w.s[VCC] != 0; }>)},
            {"s_cbranch_execz", BR(branch<[](const Wave& w) { return w.s[EXEC] == 0; }>)}, {"s_cbranch_execnz", BR(branch<[](const Wave& w) { return w.s[EXEC] != 0; }>)},
            {"s_barrier", SS([](Wave& w, const Inst&) { w.state = Wave::Barrier; })}, {"s_endpgm", SS([](Wave& w, const Inst&) { w.state = Wave::Done; })},
            {"s_trap", SS([](Wave& w, const Inst& i) { fault(w, i, "trap"); })},
            {"s_sendmsg_rtn_b64", {[](Wave& w, const Inst& i) { set64(w, i.d, kernel_clock()); }, nullptr, Nothing, {}, 0}}, {"s_sendmsg_rtn_b32", {[](Wave& w, const Inst& i) { set32(w, i.d, 0); }, nullptr, Nothing, {}, 0}},
            {"s_getreg_b32", {[](Wave& w, const Inst& i) { set32(w, i.d, 0); }, nullptr, Nothing, {}, 0}},   // HW_ID1: everything runs on WGP 0
        };
        // global_* are flat_* with other addresses, s_cmpk_* are s_cmp_* with a constant of 16 bits
        std::vector<std::pair<std::string_view, Entry>> more;
        static std::vector<std::unique_ptr<std::string>> names;
        const auto name = [&](std::string s) { names.push_back(std::make_unique<std::string>(std::move(s))); return std::string_view(*names.back()); };
        for (const auto& [k, e] : m) {
            if (k.starts_with("flat_")) more.emplace_back(name("global_" + std::string(k.substr(5))), e);
            if (k.starts_with("s_cmp_") && k.ends_with("32")) more.emplace_back(name("s_cmpk_" + std::string(k.substr(6))), e);
        }
        // comparisons, also those that write EXEC
        const auto all = [&]<class T>(T, std::string_view type) {
            const std::pair<std::string_view, Entry> c[] = {
                {"lt", compare<[](T a, T b) { return a < b; }, T>()}, {"eq", compare<[](T a, T b) { return a == b; }, T>()}, {"le", compare<[](T a, T b) { return a <= b; }, T>()},
                {"gt", compare<[](T a, T b) { return a > b; }, T>()}, {"ge", compare<[](T a, T b) { return a >= b; }, T>()}, {"ne", compare<[](T a, T b) { return a != b; }, T>()},
                {"neq", compare<[](T a, T b) { return a != b; }, T>()}, {"lg", compare<[](T a, T b) { return a < b || a > b; }, T>()}, {"nlt", compare<[](T a, T b) { return !(a < b); }, T>()},
                {"nle", compare<[](T a, T b) { return !(a <= b); }, T>()}, {"ngt", compare<[](T a, T b) { return !(a > b); }, T>()}, {"nge", compare<[](T a, T b) { return !(a >= b); }, T>()},
                {"nlg", compare<[](T a, T b) { return !(a < b || a > b); }, T>()}, {"o", compare<[](T a, T b) { return a == a && b == b; }, T>()}, {"u", compare<[](T a, T b) { return !(a == a && b == b); }, T>()},
            };
            for (const auto& [n, e] : c) {
                more.emplace_back(name("v_cmp_" + std::string(n) + "_" + std::string(type)), e);
                Entry x = e;
                x.form = Sources;
                more.emplace_back(name("v_cmpx_" + std::string(n) + "_" + std::string(type)), x);
            }
        };
        all(float{}, "f32"); all(double{}, "f64"); all(i32{}, "i32"); all(u32{}, "u32"); all(i64{}, "i64"); all(u64{}, "u64"); all(i16{}, "i16"); all(u16{}, "u16");
        for (const auto& [k, e] : more) m.emplace(k, e);
        return m;
    }();
    return t;
}

// ---------------------------------------------------------------------------------------------
// Text of an instruction
std::string_view trim(std::string_view s) {
    while (!s.empty() && s.front() == ' ') s.remove_prefix(1);
    while (!s.empty() && s.back() == ' ') s.remove_suffix(1);
    return s;
}
i64 integer(std::string_view s) {
    const bool minus = s.starts_with('-');
    if (minus) s.remove_prefix(1);
    const bool hex = s.starts_with("0x");
    if (hex) s.remove_prefix(2);
    u64 x = 0;
    const auto r = std::from_chars(s.data(), s.data() + s.size(), x, hex ? 16 : 10);
    if (r.ec != std::errc{} || r.ptr != s.data() + s.size()) throw std::runtime_error("not a number: " + std::string(s));
    return minus ? -static_cast<i64>(x) : static_cast<i64>(x);
}
u64 constant(std::string_view s, Type t) {
    if (s.starts_with("lit(")) s = s.substr(4, s.size() - 5);
    if (s.find('.') != std::string_view::npos && !s.starts_with("0x")) {
        const double d = std::stod(std::string(s));
        switch (t) {
            case F64: case B64: case I64: return std::bit_cast<u64>(d);
            case F16: case B16: return std::bit_cast<u16>(static_cast<f16>(d));
            default: return std::bit_cast<u32>(static_cast<float>(d));
        }
    }
    const i64 x = integer(s);
    if (s.starts_with("0x")) {   // a literal: 32 bits
        if (t == F64) return static_cast<u64>(x) << 32;
        if (t == I64) return static_cast<u64>(i64{static_cast<i32>(x)});
    }
    return static_cast<u64>(x);
}
Operand operand(std::string_view s, Type t) {
    Operand o;
    s = trim(s);
    const auto wrapped = [&](std::string_view f) { return s.starts_with(f) && s.ends_with(')'); };
    if (wrapped("neg(")) { o.neg = true; s = s.substr(4, s.size() - 5); }
    if (s.size() > 1 && s[0] == '-' && (s[1] < '0' || s[1] > '9')) { o.neg = true; s.remove_prefix(1); }
    if (wrapped("abs(")) { o.abs = true; s = s.substr(4, s.size() - 5); }
    if (s.size() > 2 && s.front() == '|') { o.abs = true; s = s.substr(1, s.size() - 2); }
    if (s == "off") return o;
    static const std::unordered_map<std::string_view, int> named = {{"vcc_lo", VCC}, {"vcc_hi", VCC + 1}, {"vcc", VCC}, {"exec_lo", EXEC}, {"exec_hi", EXEC + 1}, {"exec", EXEC}, {"m0", M0}, {"null", NULL_REG}};
    if (const auto n = named.find(s); n != named.end()) {
        o.kind = n->second == NULL_REG ? Operand::C : Operand::S;   // null reads as 0; a result that goes there is not read again
        o.reg = static_cast<u16>(n->second);
        return o;
    }
    const auto reg = [&](std::string_view r, Operand::Kind k, int first) {
        o.kind = k;
        if (r.ends_with(".l") || r.ends_with(".h")) { o.hi = r.back() == 'h'; r.remove_suffix(2); }
        if (r.front() == '[') {
            const auto c = r.find(':');
            const i64 a = integer(r.substr(1, c - 1)), b = integer(r.substr(c + 1, r.size() - c - 2));
            o.reg = static_cast<u16>(first + a);
            o.n = static_cast<u8>(b - a + 1);
        } else o.reg = static_cast<u16>(first + integer(r));
    };
    const auto digit = [&](std::size_t at) { return s.size() > at && (s[at] == '[' || (s[at] >= '0' && s[at] <= '9')); };
    if (s[0] == 'v' && digit(1)) reg(s.substr(1), Operand::V, 0);
    else if (s[0] == 's' && digit(1)) reg(s.substr(1), Operand::S, 0);
    else if (s.starts_with("ttmp") && digit(4)) reg(s.substr(4), Operand::S, 108);
    else { o.kind = Operand::C; o.bits = constant(s, t); }
    return o;
}
struct Text {
    std::string_view name;
    std::vector<std::string_view> ops, mods;
    std::string_view mod(std::string_view key) const {   // the value of "key:value"
        for (std::string_view m : mods) if (m.size() > key.size() && m.starts_with(key) && m[key.size()] == ':') return m.substr(key.size() + 1);
        return {};
    }
    bool has(std::string_view flag) const { return std::find(mods.begin(), mods.end(), flag) != mods.end(); }
    i32 number(std::string_view key) const { const auto v = mod(key); return v.empty() ? 0 : static_cast<i32>(integer(v)); }
    // "[1,0,1]" as bits, source 0 lowest
    u32 bits(std::string_view key, u32 otherwise) const {
        std::string_view v = mod(key);
        if (v.empty()) return otherwise;
        u32 r = 0;
        for (int k = 0; k < 4 && static_cast<std::size_t>(2 * k + 1) < v.size(); ++k) r |= static_cast<u32>(v[static_cast<std::size_t>(2 * k + 1)] - '0') << k;
        return r;
    }
};
Text split(std::string_view s) {
    Text t;
    s = trim(s);
    const auto sp = s.find(' ');
    t.name = s.substr(0, sp);
    if (sp == std::string_view::npos) return t;
    s = trim(s.substr(sp));
    int depth = 0;
    std::size_t from = 0;
    const auto piece = [&](std::string_view p, bool operand_first) {
        p = trim(p);
        for (bool first = operand_first; !p.empty(); first = false) {
            int d = 0;
            std::size_t e = 0;
            while (e < p.size() && (p[e] != ' ' || d > 0)) { d += p[e] == '(' || p[e] == '['; d -= p[e] == ')' || p[e] == ']'; ++e; }
            (first ? t.ops : t.mods).push_back(p.substr(0, e));
            p = trim(p.substr(e));
        }
    };
    for (std::size_t k = 0; k <= s.size(); ++k) {
        if (k == s.size() || (s[k] == ',' && depth == 0)) { piece(s.substr(from, k - from), true); from = k + 1; continue; }
        depth += s[k] == '(' || s[k] == '[';
        depth -= s[k] == ')' || s[k] == ']';
    }
    return t;
}

// Source lanes of a DPP instruction or a swizzle
void lanes_of(const Text& t, u8 (&lane)[32]) {
    const auto fill = [&](auto f) { for (int l = 0; l < 32; ++l) lane[l] = static_cast<u8>(f(l)); };
    if (const auto v = t.mod("row_xmask"); !v.empty()) return fill([x = integer(v)](int l) { return l ^ static_cast<int>(x); });
    if (const auto v = t.mod("row_share"); !v.empty()) return fill([x = integer(v)](int l) { return (l & 16) + static_cast<int>(x); });
    if (const auto v = t.mod("quad_perm"); !v.empty()) return fill([v](int l) { return (l & ~3) + (v[static_cast<std::size_t>(2 * (l & 3) + 1)] - '0'); });
    if (const auto v = t.mod("dpp8"); !v.empty()) return fill([v](int l) { return (l & ~7) + (v[static_cast<std::size_t>(2 * (l & 7) + 1)] - '0'); });
    if (const auto v = t.mod("offset"); v.starts_with("swizzle(SWAP,")) return fill([x = integer(v.substr(13, v.size() - 14))](int l) { return l ^ static_cast<int>(x); });
    throw std::runtime_error("unknown permutation");
}

void sources(Inst& i, const Entry& e, const Text& t, std::size_t from) {
    for (std::size_t k = from; k < t.ops.size(); ++k) {
        if (k - from >= 4) throw std::runtime_error("too many operands");
        i.s[k - from] = operand(t.ops[k], e.type[k - from]);
    }
}

// One instruction (or half of a dual one) without its place in the code
Inst decode_one(std::string_view text, const Entry& e, const Text& t, u32 next, u64 base) {
    Inst i;
    i.fn = e.fn;
    i.calc = e.calc;
    i.unit = e.unit;
    i.glc = t.has("glc");
    i.bound = t.mod("bound_ctrl") == "1";
    if (t.has("clamp") || !t.mod("mul").empty() || !t.mod("div").empty()) throw std::runtime_error("output modifiers are not supported");
    const std::string_view name = t.name;
    switch (e.form) {
        case Plain:
            i.d = operand(t.ops.at(0), B32);
            sources(i, e, t, 1);
            break;
        case TwoOut:
            i.d = operand(t.ops.at(0), B32);
            i.d2 = operand(t.ops.at(1), B32);
            sources(i, e, t, 2);
            break;
        case Fmac:
            i.d = operand(t.ops.at(0), B32);
            sources(i, e, t, 1);
            i.s[2] = i.d;
            break;
        case Fmaak:
        case Fmamk:
            i.d = operand(t.ops.at(0), B32);
            sources(i, e, t, 1);
            break;   // the sources are in the order a, b, K or a, K, b: the constant is just one of them
        case Cond:
            i.d = operand(t.ops.at(0), e.type[0]);
            sources(i, e, t, 1);
            if (i.s[2].kind == Operand::None) i.s[2] = operand("vcc_lo", B32);
            break;
        case Sources:
            sources(i, e, t, 0);
            i.d = operand("exec_lo", B32);   // v_cmpx
            break;
        case Branch: {
            const i64 words = static_cast<i16>(integer(t.ops.at(0)));
            i.target = static_cast<u32>(i64{next} + 4 * words);   // an address until the code is complete
            break;
        }
        case Nothing:
            i.d = operand(t.ops.at(0), B32);
            break;
        case Memory: {
            i.offset = t.number(e.unit ? "offset0" : "offset");
            i.offset1 = t.number("offset1");
            // scalar loads have the offset as an operand; stores and atomics without a result have no destination
            const bool scalar = name.starts_with("s_"), store = name.find("_store_") != std::string_view::npos;
            const bool quiet = name.find("_atomic_") != std::string_view::npos ? !i.glc : name.starts_with("ds_") && name.find("_load_") == std::string_view::npos && name.find("_rtn_") == std::string_view::npos;
            std::size_t k = 0;
            if (!store && !quiet) i.d = operand(t.ops.at(k++), B32);
            sources(i, e, t, k);
            if (scalar && i.s[1].kind == Operand::C) { i.offset += static_cast<i32>(i.s[1].bits); i.s[1].bits = 0; }
            break;
        }
    }
    if (name.starts_with("v_fma_mix")) {
        i.offset = static_cast<i32>(t.bits("op_sel_hi", 0));
        i.offset1 = static_cast<i32>(t.bits("op_sel", 0));
        i.d.hi = name.starts_with("v_fma_mixhi");
    }
    if (name == "v_dot4_i32_iu8") i.offset = static_cast<i32>(t.bits("neg_lo", 0));
    if (name.starts_with("v_pk_")) { i.offset = static_cast<i32>(t.bits("op_sel", 0)); i.offset1 = static_cast<i32>(t.bits("op_sel_hi", 3)); }
    if (name.starts_with("v_permlanex16")) i.offset = static_cast<i32>(t.bits("op_sel", 0));
    if (name == "ds_swizzle_b32") lanes_of(t, i.lane);
    if (name == "ds_bpermute_b32") i.offset = t.number("offset");
    (void)text; (void)base;
    return i;
}

const Entry& find(std::string_view& name) {
    for (std::string_view tail : {"_dpp"sv, "_e32"sv, "_e64"sv})
        if (name.ends_with(tail)) name.remove_suffix(4);
    const auto e = table().find(name);
    if (e == table().end()) throw std::runtime_error("unknown instruction");
    return e->second;
}

thread_local const Code* running = nullptr;
}

u32 Code::at(u64 host) const {
    const u64 a = (host - base) / 4 - first;
    if (host < base || (host & 3) || a >= index.size()) throw std::runtime_error("jump out of the code");
    return index[a];
}

// Words of 4 bytes per lane and address of an instruction that uses the LDS, or 0
u8 lds_words(std::string_view text) {
    const std::string_view name = text.substr(0, text.find(' '));
    const auto has = [&](const char* x) { return name.find(x) != std::string_view::npos; };
    if (!name.starts_with("ds_") || has("permute") || has("swizzle") || has("nop") || has("gws")) return 0;
    return has("b128") ? 4 : has("b96") ? 3 : has("64") && !has("2st64_b32") ? 2 : 1;
}
bool decode(Code& code, const std::string& line, u32 address, u32 bytes) {
    static constexpr std::string_view idle[] = {"s_waitcnt", "s_delay_alu", "s_nop", "s_sleep", "s_clause", "s_code_end", "s_sendmsg ", "s_set_inst_prefetch_distance", "buffer_gl", "v_nop", "s_sethalt"};
    for (std::string_view x : idle) if (line.starts_with(x)) return false;
    try {
        code.texts.emplace_back(new char[line.size() + 1]);
        char* const kept = code.texts.back().get();
        std::memcpy(kept, line.c_str(), line.size() + 1);
        const auto add = [&](Inst i) { i.at = address; i.text = kept; i.words = lds_words(kept); code.inst.push_back(i); };
        if (const auto two = line.find(" :: "); two != std::string::npos) {
            const std::string_view all(kept, line.size());
            Inst half[2];
            for (int k = 0; k < 2; ++k) {
                Text t = split(k ? all.substr(two + 4) : all.substr(0, two));
                std::string name = "v_" + std::string(t.name.substr(7));   // v_dual_
                std::string_view n = name;
                const Entry& e = find(n);
                if (!e.calc) throw std::runtime_error("not an instruction for a pair");
                t.name = n;
                half[k] = decode_one(all, e, t, address + bytes, code.base);
            }
            half[0].fn = dual;
            add(half[0]);
            add(half[1]);
            return true;
        }
        const std::string_view all(kept, line.size());
        Text t = split(all);
        const bool is_dpp = t.name.ends_with("_dpp");
        if (t.name == "s_getpc_b64" || t.name == "s_setpc_b64" || t.name == "s_swappc_b64") {
            Inst i;
            if (t.name != "s_setpc_b64") i.d = operand(t.ops.at(0), B32);
            if (t.name != "s_getpc_b64") i.s[0] = operand(t.ops.back(), B64);
            i.s[1].bits = code.base + address + bytes;   // behind this instruction
            i.fn = t.name == "s_getpc_b64" ? Fn([](Wave& w, const Inst& i) { set64(w, i.d, i.s[1].bits); })
                 : t.name == "s_setpc_b64" ? Fn([](Wave& w, const Inst& i) { w.pc = running->at(s64(w, i.s[0])); })
                                           : Fn([](Wave& w, const Inst& i) { const u64 to = s64(w, i.s[0]); set64(w, i.d, i.s[1].bits); w.pc = running->at(to); });
            add(i);
            return true;
        }
        const Entry& e = find(t.name);
        Inst i = decode_one(all, e, t, address + bytes, code.base);
        if (is_dpp) {
            if (!e.calc) throw std::runtime_error("no such DPP instruction");
            lanes_of(t, i.lane);
            // a bit of the row mask is 16 lanes, one of the bank mask 4 lanes of every row
            const auto mask = [&](std::string_view key) { const auto v = t.mod(key); return v.empty() ? 15u : static_cast<u32>(integer(v)); };
            for (u32 l = 0; l < 32; ++l) if (!(mask("row_mask") >> (l / 16) & 1) || !(mask("bank_mask") >> (l / 4 % 4) & 1)) i.write &= ~(1u << l);
            i.any = t.mod("fi") == "1";
            i.bound |= !t.mod("dpp8").empty();   // a source lane that is off gives 0 in this form
            i.d2 = i.s[0];
            i.s[0].reg = DPP_TEMP;
            i.fn = dpp;
        }
        add(i);
        return true;
    } catch (const std::exception& x) {   // code that never runs may hold anything
        code.texts.emplace_back(new char[line.size() + std::strlen(x.what()) + 3]);
        char* const why = code.texts.back().get();
        std::sprintf(why, "%s: %s", x.what(), line.c_str());
        Inst i;
        i.at = address;
        i.text = why;
        i.fn = [](Wave& w, const Inst& bad) { fault(w, bad, "cannot execute this instruction"); };
        code.inst.push_back(i);
        return true;
    }
}

// Clocks that the LDS spends on an access. A workgroup processor has one pipeline for that, with 32 banks of 4 bytes a clock. It serves a wave in parts: all lanes at once if they want 4 bytes each,
// 16 of them if they want 8, and eight if they want 16, the lanes 4 q .. 4 q + 3 together with 4 (q ^ 5) .. 4 (q ^ 5) + 3. A part takes as many clocks as the most wanted bank has different words.
// Measured (docs/reports/task_fourth_draft_report.md), but for the 16 lanes that go together: the lower and the upper half are a guess.
u32 lds_clocks(const Wave& w, const Inst& i) {
    const int parts = i.words > 2 ? 4 : i.words;
    u32 clocks = 0;
    for (int p = 0; p < (i.unit ? 2 : 1); ++p)
        for (int q = 0; q < parts; ++q) {
            u32 wanted[32][32], n[32] = {}, most = 0;   // the words of every bank
            each(w.exec() & (parts == 4 ? 0xFu << 4 * q | 0xFu << 4 * (q ^ 5) : parts == 2 ? 0xFFFFu << 16 * q : ~0u), [&](int l) {
                const u32 at = (w.v[i.s[0].reg].l[l] + static_cast<u32>(i.unit ? (p ? i.offset1 : i.offset) * i.unit : i.offset)) / 4;
                for (u32 x = at; x < at + i.words; ++x) {
                    u32* const bank = wanted[x % 32];
                    u32& k = n[x % 32];
                    if (std::find(bank, bank + k, x) != bank + k) continue;
                    bank[k++] = x;
                    most = std::max(most, k);
                }
            });
            clocks += most;
        }
    return clocks;
}

thread_local Tally* tally = nullptr;
void run(Wave& w, const Code& code) {
    running = &code;
    const Inst* const all = code.inst.data();
    const u32 n = static_cast<u32>(code.inst.size());
    u64 count = 0;
    while (w.state == Wave::Run) {
        if (w.pc >= n) throw std::runtime_error("the code ended without s_endpgm");
        const Inst& i = all[w.pc];
        if (tally) {
            ++tally[w.pc].hits;
            if (i.words) tally[w.pc].lds += lds_clocks(w, i);
        }
        ++w.pc;
        i.fn(w, i);
        ++count;
    }
    w.executed += count;
}

Cost cost(std::string_view text) {
    const std::string_view name = text.substr(0, text.find(' '));
    const auto has = [&](const char* x) { return name.find(x) != std::string_view::npos; };
    Cost c;
    if (name.starts_with("v_")) {
        c.alu = name.starts_with("v_wmma_") ? 32 : has("_f64") ? 16 : has("_mul_lo_u32") || has("_mul_hi_") || has("_mad_u64") || has("_mad_i64") ? 4 : 1;
        return c;
    }
    const bool lds = name.starts_with("ds_");
    if (!lds && !name.starts_with("global_") && !name.starts_with("flat_") && !name.starts_with("scratch_")) return c;
    u32 bytes = has("b128") ? 16 : has("b96") ? 12 : has("b64") || has("u64") ? 8 : has("b32") || has("u32") || has("f32") ? 4 : has("16") ? 2 : 1;
    if (has("_2addr") || has("2st64")) bytes *= 2;
    bytes *= 32;
    if (lds) c.lds = std::max(1u, bytes / 128);
    else (has("store") ? c.store : c.load) = bytes;
    return c;
}
std::string where(const Wave& w, const Code& code) { return w.pc > 0 && w.pc <= code.inst.size() ? code.inst[w.pc - 1].text : "?"; }

} // namespace emu
