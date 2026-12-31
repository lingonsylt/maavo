#pragma once
// Token sampling: parameters, the counter-based RNG and the CPU REFERENCE of the sampling distribution. The GPU sampler
// (src/kernels/hip/sampler.hip, src/gpu/sampler.cpp) implements exactly the semantics defined here; the tests compare the two, and the
// CPU reference is validated against a naive sort-based implementation in tests/test_sampling.cpp.
//
// Distribution (one row of logits z[0..n)):
//   1. penalties on the tokens of the history window (llama.cpp semantics, repeat first, then frequency / presence):
//        z <= 0 ? z * repeat : z / repeat ;  z -= count * frequency + (count > 0) * presence
//   2. temperature <= 0: greedy, the distribution is a point mass on the argmax (lowest index on ties).
//   3. d_t = z_t - max(z); invT = 1 / temperature.  Tempered exponent a_t = d_t * invT.
//      Filter exponent f_t = a_t (default: temperature first, as HF / vLLM / hosted APIs) or d_t (temperature_last: llama.cpp's default order, the
//      truncation filters see the untempered distribution). wf_t = expf(f_t) (float), wd_t = expf(a_t).
//      Integer weights: weight(e) = (uint64) (e * 2^44), e in (0, 1]: every sum below is an exact integer sum, so the result does not depend on
//      the order of the reduction (the GPU reduces in a different order than the CPU) and runs are bit-reproducible. Tokens with e < 2^-44
//      (more than 30.5 below the maximum in tempered units) have weight 0.
//   4. top_k (> 0): keep the tokens whose logit is >= the k-th largest logit (ties at the boundary are all kept).
//   5. top_p (< 1): among the survivors of 4, keep the smallest set of the largest logits whose filter mass (sum of weight(wf)) is >= top_p *
//      (mass of the survivors); ties at the boundary are all kept.
//   6. min_p (> 0): keep the tokens with wf_t >= min_p (relative to the maximum, whose wf is 1).
//   7. P(t) = weight(wd_t) / W over the kept tokens, W = sum of the kept weights. (The maximum token is always kept.)
// Sampling: r = mulhi(R, W) for a uniform 64-bit R; the token is the first kept t whose inclusive cumulative weight exceeds r.
//
// Speculative rejection sampling (exact, Leviathan et al. / Chen et al.): the draft token x ~ q (q = this distribution over the draft vocabulary,
// 0 elsewhere) is accepted with probability min(1, p(x) / q(x)); on rejection the token is drawn from norm(max(0, p - q)); if all k drafts are accepted
// the bonus token is drawn from p. p(x) / q(x) are the integer-weight ratios above; the residual weights are floor(max(0, P - Q) * 2^52) with
// P = wp / Wp, Q = wq / Wq in double precision.
#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace maavo::sampling {

struct Params {
    float temperature = 0.f;       // <= 0: greedy
    int top_k = 0;                 // <= 0: off
    float top_p = 1.f;             // >= 1: off
    float min_p = 0.f;             // <= 0: off
    float repeat_penalty = 1.f;    // 1: off
    float presence_penalty = 0.f;
    float frequency_penalty = 0.f;
    int penalty_last_n = 64;       // history window of the penalties: -1 = the whole history (prompt and generated), 0 = penalties off
    bool temperature_last = false; // llama.cpp order: filters on the untempered distribution

    bool greedy() const { return temperature <= 0.f; }
    bool has_penalties() const {
        return penalty_last_n != 0 && (repeat_penalty != 1.f || presence_penalty != 0.f || frequency_penalty != 0.f);
    }
    // true when decoding cannot use the plain argmax path (any stochastic choice or any penalty)
    bool needs_sampler() const { return !greedy() || has_penalties(); }
    // Rejects values the sampler cannot honour; returns an empty string when fine.
    std::string validate() const;
};

constexpr int kMaxDrafts = 4;      // of a speculative round

// Confidence gate of a sampled draft chain: how many drafts of a round are computed and how many of them are verified, decided step by step from the largest probability q_j of every draft
// distribution (after the filters). Draft 1 is always computed and verified. Draft n + 1 is computed when q_1 .. q_n is at least `compute`. The last of n > 1 computed drafts is verified when
// q_1 .. q_n is at least `verify`; the drafts before it always are.
// Exactness: whether draft j is verified depends on q_1..q_j as distributions, that is on the drafts before j, never on draft j itself or on anything computed from it, such as q_(j+1).
// A rule that breaks this biases the output (docs/reports/task_v1_report.md, section 3).
struct DraftGate {
    using Levels = std::array<double, kMaxDrafts - 1>;   // [i]: of draft i + 2
    Levels compute{}, verify{};
    constexpr DraftGate() = default;                     // off: every draft is computed and verified
    constexpr DraftGate(const Levels& c, const Levels& v) : compute(c), verify(v) {}
    // "0": off, "1": kUsualGate, or the levels c2,c3[,c4],v2,v3[,v4] from 0 to 1; without c4 and v4 there is never a fourth draft. False: s is none of these.
    static bool parse(const std::string& s, DraftGate& out);
    std::string describe() const;
    bool on() const { return compute[0] > 0 || compute[1] > 0; }
    // q[0..n): largest probabilities of the n drafts computed so far
    static double all_right(int n, const double* q) {
        double p = q[0];
        for (int i = 1; i < n; ++i) p *= q[i];
        return p;
    }
    // True: compute draft n + 1 (n < kMaxDrafts; the caller has its own maximum)
    bool more(int n, const double* q) const { return all_right(n, q) >= compute[static_cast<std::size_t>(n - 1)]; }
    // Drafts to verify when the chain has stopped with n computed
    int keep(int n, const double* q) const { return n < 2 || all_right(n, q) >= verify[static_cast<std::size_t>(n - 2)] ? n : n - 1; }
};
inline constexpr DraftGate kUsualGate{{0.8, 0.8, 0.9}, {0.5, 0.5, 0.8}};   // the server's default, from simulations on recorded replies (docs/reports/task_elastic_cache_report.md)

struct Entry { std::int32_t idx; std::int32_t count; };   // penalised logit index and its occurrence count in the window

// Unique tokens of hist[max(0, end - last_n) .. end) with their counts, ascending by token (last_n < 0: from 0). Tokens >= n_limit or < 0 are skipped.
void build_entries(const std::int32_t* hist, int end, int last_n, int n_limit, std::vector<Entry>& out);

// ---- RNG: counter based (no state), the same function on the host and the device ----
inline std::uint64_t mix64(std::uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}
// role: 0 = draw from the target distribution (plain token, first token, bonus token), 1 = draft proposal, 2 = acceptance test, 3 = residual draw
inline std::uint64_t rng64(std::uint64_t seed, std::uint64_t index, std::uint64_t role) { return mix64(mix64(mix64(seed) ^ index) ^ role); }
inline double unit_double(std::uint64_t r) { return static_cast<double>(r >> 11) * (1.0 / 9007199254740992.0); }
inline std::uint64_t mulhi64(std::uint64_t a, std::uint64_t b) {   // high 64 bits of the 128-bit product (portable)
    const std::uint64_t a0 = a & 0xffffffffull, a1 = a >> 32, b0 = b & 0xffffffffull, b1 = b >> 32;
    const std::uint64_t p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
    const std::uint64_t mid = (p00 >> 32) + (p01 & 0xffffffffull) + (p10 & 0xffffffffull);
    return p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
}

constexpr float kWeightScale = 17592186044416.0f;      // 2^44
constexpr double kResidualScale = 4503599627370496.0;  // 2^52
inline std::uint64_t weight_of(float e) { return static_cast<std::uint64_t>(e * kWeightScale); }
// monotone key of a float: key(a) < key(b) iff a < b (and -0 < +0)
inline std::uint32_t fkey(float f) {
    std::uint32_t b;
    __builtin_memcpy(&b, &f, 4);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// The processed distribution of one row (CPU reference).
struct Dist {
    int n = 0;
    std::vector<float> z;          // penalised logits
    float zmax = 0.f;
    int zarg = 0;                  // lowest index of the maximum
    bool greedy = false;
    float invT = 1.f, min_p = 0.f;
    bool tlast = false;
    std::uint32_t kappa = 0;       // keep key(z_t) >= kappa (and the min_p condition)
    std::uint64_t W = 0;           // sum of the kept weights (greedy: 1)
    std::uint64_t weight(int t) const;          // kept weight of token t (0: not kept); greedy: 1 for zarg
    double prob(int t) const { return W ? static_cast<double>(weight(t)) / static_cast<double>(W) : 0.0; }
    int sample(std::uint64_t R) const;          // greedy: zarg
};
// z: n logits (not modified). ent: penalty entries (indices < n).
Dist process(const float* z, int n, const Params& p, const Entry* ent, int n_ent);

// One speculative round on the CPU: P[0..k] are the target distributions (P[j] after window position j), Q[0..k) the draft distributions with the draft
// token of step j being rows[j] of its vocabulary (token id = idmap[rows[j]], idmap = nullptr: identity). `p_of_token` is how a target token indexes P.
// Returns the number of accepted drafts m and the final token (residual sample at m < k, bonus at m == k). index0 = RNG index of the first token of the round.
struct RoundResult { int accepted; std::int32_t token; bool residual_empty; };   // residual_empty: the residual weights summed to 0 (not expected; the token is then drawn from p)
RoundResult verify_round(const std::vector<Dist>& P, const std::vector<Dist>& Q, const std::vector<std::int32_t>& draft_tokens, const std::vector<int>& draft_rows,
                         const std::int32_t* inv_map /* token -> draft row or -1; nullptr: identity */, std::uint64_t seed, std::uint64_t index0);
// The same acceptance test and residual weights, exposed for the exactness unit test: accept iff u * q(x) < p(x) (u in [0, 1)).
bool accept_test(std::uint64_t wp_x, std::uint64_t Wp, std::uint64_t wq_x, std::uint64_t Wq, double u);
std::uint64_t residual_weight(std::uint64_t wp, std::uint64_t Wp, std::uint64_t wq, std::uint64_t Wq);

} // namespace maavo::sampling
