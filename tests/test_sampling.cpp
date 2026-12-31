// CPU tests of the sampling reference (src/core/sampling.h): the distribution against a naive sort-based implementation of the documented semantics,
// penalties, greedy ties, the counter-based RNG, and the exactness of the speculative acceptance / residual arithmetic on synthetic distributions.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
#include <map>
#include <numeric>
#include <random>

#include "core/sampling.h"
#include "gpu/sampler_history.h"
#include "test_framework.h"

using namespace maavo::sampling;

namespace {

std::vector<float> random_logits(std::mt19937_64& g, int n, float spread) {
    std::normal_distribution<float> nd(0.f, spread);
    std::vector<float> z(static_cast<std::size_t>(n));
    for (auto& v : z) v = nd(g);
    return z;
}

// Naive reference in double: penalties, sort, top-k, top-p, min-p exactly as documented (sequential, each filter on the survivors of the previous ones).
std::vector<double> naive_dist(std::vector<float> z, const Params& p, const std::vector<Entry>& ent) {
    const int n = static_cast<int>(z.size());
    for (const Entry& e : ent) {
        float v = z[static_cast<std::size_t>(e.idx)];
        if (p.repeat_penalty != 1.f) v = v <= 0.f ? v * p.repeat_penalty : v / p.repeat_penalty;
        v -= static_cast<float>(e.count) * p.frequency_penalty + static_cast<float>(e.count > 0) * p.presence_penalty;
        z[static_cast<std::size_t>(e.idx)] = v;
    }
    std::vector<int> ord(static_cast<std::size_t>(n));
    std::iota(ord.begin(), ord.end(), 0);
    std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return z[static_cast<std::size_t>(a)] > z[static_cast<std::size_t>(b)]; });
    std::vector<double> out(static_cast<std::size_t>(n), 0.0);
    if (p.greedy()) { out[static_cast<std::size_t>(ord[0])] = 1.0; return out; }
    const double zmax = z[static_cast<std::size_t>(ord[0])];
    auto expo = [&](int t, bool tempered) { const double d = z[static_cast<std::size_t>(t)] - zmax; return std::exp(tempered ? d / p.temperature : d); };
    const bool tf = !p.temperature_last;   // the filters see the tempered distribution
    std::vector<int> keep = ord;
    if (p.top_k > 0 && p.top_k < n) keep.resize(static_cast<std::size_t>(p.top_k));
    if (p.top_p < 1.f) {
        double tot = 0;
        for (int t : keep) tot += expo(t, tf);
        double cum = 0;
        std::size_t cut = keep.size();
        for (std::size_t i = 0; i < keep.size(); ++i) {
            cum += expo(keep[i], tf);
            if (cum >= static_cast<double>(p.top_p) * tot) { cut = i + 1; break; }
        }
        keep.resize(cut);
    }
    if (p.min_p > 0.f) {
        std::vector<int> k2;
        for (int t : keep)
            if (expo(t, tf) >= static_cast<double>(p.min_p)) k2.push_back(t);
        keep = k2;
    }
    double s = 0;
    for (int t : keep) s += expo(t, true);
    for (int t : keep) out[static_cast<std::size_t>(t)] = expo(t, true) / s;
    return out;
}

} // namespace

MAAVO_TEST(samp_build_entries_long_windows) {
    std::vector<Entry> got = {{42, 17}};   // reuse output across different windows and vocabulary sizes
    auto check = [&](const std::vector<std::int32_t>& history, int end, int window, int limit) {
        // Count backwards by position. Invalid IDs still consume a slot in the window.
        std::map<std::int32_t, int> expected;
        for (int age = 0; age < end && (window < 0 || age < window); ++age) {
            const auto token = history[end - 1 - age];
            if (0 <= token && token < limit) ++expected[token];
        }
        maavo::sampling::build_entries(history.data(), end, window, limit, got);
        CHECK(got.size() == expected.size());
        std::size_t i = 0;
        for (const auto& [id, count] : expected) {
            CHECK(got[i].idx == id);
            CHECK(got[i].count == count);
            ++i;
        }
    };

    constexpr int n = 131072, vocab = 262144;
    std::vector<std::int32_t> history(n, 7);   // full-window count exceeds 16 bits
    for (int i = 0; i < n; i += 4) history[i] = (i / 4 * 7919) % vocab;
    history[n - 5] = vocab - 1;
    history[n - 4] = vocab;
    history[n - 3] = 0;
    history[n - 2] = -1;
    history[n - 1] = vocab - 1;
    for (int window : {-1, n + 1, n - 1, 65537, 4096, 5, 4, 1, 0})
        check(history, n, window, vocab);
    for (int limit : {0, 1, 7, 8, 32768, vocab})
        check(history, n - 1, 65536, limit);   // do not include the trailing valid ID
    check(history, n, -1, vocab);              // restore all counts after shrinking the range
    check(history, 0, -1, vocab);

    history[n - 1] = 63;
    history[n - 2] = 64;
    history[n - 3] = 65;
    history[n - 4] = 65534;
    for (int window : {4095, 4096}) check(history, n, window, 65535);
    for (int window : {15519, 15520}) check(history, n, window, 248320);

    constexpr int huge = std::numeric_limits<int>::max();
    const std::vector<std::int32_t> tiny = {huge - 1, 0, -1, huge, huge - 1};
    for (int window : {-1, 4, 2, 0})
        check(tiny, 5, window, huge);
}

MAAVO_TEST(samp_draft_penalty_history) {
    Params p;
    std::vector<std::int32_t> hist(131072, 1), scratch;
    hist.back() = 2;
    maavo::engine::prepare_penalty_history(scratch, p, hist.data(), static_cast<int>(hist.size()), 3);
    CHECK(scratch.empty());
    p.frequency_penalty = 0.5f;
    for (int window : {-1, 0, 1, 2, 64, 131073}) {
        p.penalty_last_n = window;
        const int n = static_cast<int>(hist.size());
        maavo::engine::prepare_penalty_history(scratch, p, hist.data(), n, 3);
        CHECK(static_cast<int>(scratch.size()) == (window < 0 ? n : std::min(n, window)));
        if (!p.has_penalties()) continue;
        auto full = hist;
        for (int draft : {2, 1, 3}) {
            full.push_back(draft);
            scratch.push_back(draft);
            std::vector<Entry> expected, got;
            build_entries(full.data(), static_cast<int>(full.size()), window, 4, expected);
            build_entries(scratch.data(), static_cast<int>(scratch.size()), window, 4, got);
            CHECK(got.size() == expected.size());
            for (std::size_t i = 0; i < got.size(); ++i)
                CHECK(got[i].idx == expected[i].idx && got[i].count == expected[i].count);
        }
    }
    maavo::engine::prepare_penalty_history(scratch, p, nullptr, 0, 3);
    CHECK(scratch.empty());
}

MAAVO_TEST(samp_filters_match_naive_reference) {
    std::mt19937_64 g(12345);
    int cases = 0, set_mismatch = 0;
    double worst = 0;
    for (int it = 0; it < 400; ++it) {
        const int n = 64 + static_cast<int>(g() % 2000);
        const std::vector<float> z = random_logits(g, n, 0.5f + static_cast<float>(g() % 40) / 10.f);
        Params p;
        p.temperature = 0.3f + static_cast<float>(g() % 15) / 10.f;
        if (g() % 2) p.top_k = 1 + static_cast<int>(g() % 60);
        if (g() % 2) p.top_p = 0.2f + static_cast<float>(g() % 79) / 100.f;
        if (g() % 2) p.min_p = static_cast<float>(g() % 30) / 100.f;
        p.temperature_last = g() % 3 == 0;
        std::vector<Entry> ent;
        if (g() % 2) {
            p.repeat_penalty = 1.f + static_cast<float>(g() % 10) / 10.f;
            p.presence_penalty = static_cast<float>(g() % 10) / 10.f;
            p.frequency_penalty = static_cast<float>(g() % 10) / 20.f;
            std::vector<std::int32_t> hist;
            for (int i = 0; i < 40; ++i) hist.push_back(static_cast<std::int32_t>(g() % 30));
            build_entries(hist.data(), 40, 32, n, ent);
        }
        const Dist d = process(z.data(), n, p, ent.data(), static_cast<int>(ent.size()));
        const std::vector<double> ref = naive_dist(z, p, ent);
        ++cases;
        bool bad = false;
        for (int t = 0; t < n; ++t) {
            const double a = d.prob(t), b = ref[static_cast<std::size_t>(t)];
            worst = std::max(worst, std::fabs(a - b));
            if ((a > 0) != (b > 0) && std::fabs(a - b) > 1e-9) bad = true;
        }
        if (bad) ++set_mismatch;
        if (bad) std::printf("case %d: kept set differs (n %d T %.2f k %d p %.2f minp %.2f tlast %d pen %d)\n", it, n, p.temperature, p.top_k, p.top_p, p.min_p, p.temperature_last, p.has_penalties());
    }
    std::printf("%d cases, %d kept-set mismatches, worst |P - P_naive| = %.3g\n", cases, set_mismatch, worst);
    CHECK(set_mismatch == 0);
    CHECK(worst < 1e-5);
}

MAAVO_TEST(samp_greedy_ties_and_penalties) {
    const float z[8] = {1.f, 5.f, 5.f, 2.f, -1.f, 5.f, 0.f, 3.f};
    Params p;   // greedy
    Dist d = process(z, 8, p, nullptr, 0);
    CHECK(d.greedy && d.zarg == 1 && d.sample(0x123456789ull) == 1 && d.prob(1) == 1.0 && d.prob(2) == 0.0);
    // repeat penalty 2 on token 1 (logit 5 -> 2.5), presence 0.5 and frequency 0.25 with count 2 on token 2 (5 -> 2.5 -> 2.5 - 0.5 - 0.5 = 1.5 after repeat)
    p.repeat_penalty = 2.f;
    p.presence_penalty = 0.5f;
    p.frequency_penalty = 0.25f;
    const Entry ent[3] = {{1, 1}, {2, 2}, {4, 1}};
    d = process(z, 8, p, ent, 3);
    CHECK(d.z[1] == 5.f / 2.f - 0.25f - 0.5f);
    CHECK(d.z[2] == 5.f / 2.f - 2 * 0.25f - 0.5f);
    CHECK(d.z[4] == -1.f * 2.f - 0.25f - 0.5f);   // negative logits are multiplied
    CHECK(d.zarg == 5);                            // the untouched 5.0 wins now
    CHECK(d.sample(42) == 5);
    // penalty window
    const std::int32_t hist[6] = {7, 7, 3, 3, 3, 9};
    std::vector<Entry> e2;
    build_entries(hist, 6, 3, 100, e2);   // last 3: 3, 3, 9
    CHECK(e2.size() == 2 && e2[0].idx == 3 && e2[0].count == 2 && e2[1].idx == 9 && e2[1].count == 1);
    build_entries(hist, 6, -1, 100, e2);
    CHECK(e2.size() == 3 && e2[0].idx == 3 && e2[0].count == 3 && e2[1].idx == 7 && e2[1].count == 2);
    build_entries(hist, 6, 0, 100, e2);
    CHECK(e2.empty());
}

MAAVO_TEST(samp_rng_reproducible_and_uniform) {
    CHECK(rng64(1, 2, 3) == rng64(1, 2, 3));
    CHECK(rng64(1, 2, 3) != rng64(1, 2, 4) && rng64(1, 2, 3) != rng64(1, 3, 3) && rng64(1, 2, 3) != rng64(2, 2, 3));
    // 16 equal bins of the 53-bit unit double over 1.6M draws
    int bins[16] = {};
    const int N = 1600000;
    for (int i = 0; i < N; ++i) ++bins[static_cast<int>(unit_double(rng64(7, static_cast<std::uint64_t>(i), 2)) * 16)];
    double chi = 0;
    for (int b = 0; b < 16; ++b) { const double e = N / 16.0; chi += (bins[b] - e) * (bins[b] - e) / e; }
    std::printf("RNG chi2 over 16 bins = %.2f (15 dof)\n", chi);
    CHECK(chi < 40.0);   // p(chi2_15 > 40) = 4.7e-4
    // the sampled token follows the weights
    const float z[4] = {0.f, std::log(2.f), std::log(3.f), std::log(4.f)};   // probabilities 1/10 .. 4/10
    Params p;
    p.temperature = 1.f;
    const Dist d = process(z, 4, p, nullptr, 0);
    long cnt[4] = {};
    const int M = 400000;
    for (int i = 0; i < M; ++i) ++cnt[d.sample(rng64(99, static_cast<std::uint64_t>(i), 0))];
    double chi2 = 0;
    for (int t = 0; t < 4; ++t) { const double e = M * d.prob(t); chi2 += (cnt[t] - e) * (cnt[t] - e) / e; }
    std::printf("sample chi2 = %.2f (3 dof), P = %.4f %.4f %.4f %.4f\n", chi2, d.prob(0), d.prob(1), d.prob(2), d.prob(3));
    CHECK(chi2 < 21.0);   // p(chi2_3 > 21) = 1e-4
    CHECK(std::fabs(d.prob(3) - 0.4) < 1e-6);
}

// The exact distribution of the token produced by a k = 1 round for a given (p, q): O(t) = sum_x q(x) [a(x) 1{t = x} + (1 - a(x)) rw_t / R], with the same
// integer quantities the sampler uses. It must equal p to the arithmetic precision, for every pair of distributions, including ones with disjoint support
// and a draft support smaller than the target's.
MAAVO_TEST(samp_spec_round_reproduces_p_exactly) {
    std::mt19937_64 g(777);
    double worst = 0;
    int trials = 0;
    for (int it = 0; it < 300; ++it) {
        const int n = 8 + static_cast<int>(g() % 120);
        Params pp, pq;
        pp.temperature = 0.5f + static_cast<float>(g() % 15) / 10.f;
        pq.temperature = pp.temperature;
        if (g() % 2) { pp.top_k = pq.top_k = 1 + static_cast<int>(g() % 20); }
        if (g() % 2) { pp.top_p = pq.top_p = 0.3f + static_cast<float>(g() % 69) / 100.f; }
        if (g() % 2) { pp.min_p = pq.min_p = static_cast<float>(g() % 20) / 100.f; }
        const std::vector<float> zp = random_logits(g, n, 2.f);
        std::vector<float> zq = random_logits(g, n, 2.f);
        if (it % 5 == 0) for (int t = 0; t < n; ++t) zq[static_cast<std::size_t>(t)] = zp[static_cast<std::size_t>(t)] + 0.3f * random_logits(g, 1, 1.f)[0];   // q close to p
        if (it % 7 == 0) for (int t = n / 2; t < n; ++t) zq[static_cast<std::size_t>(t)] = -1e30f;   // draft support is only the first half
        const Dist P = process(zp.data(), n, pp, nullptr, 0);
        const Dist Q = process(zq.data(), n, pq, nullptr, 0);
        // exact output distribution
        std::vector<long double> out(static_cast<std::size_t>(n), 0.0L);
        std::vector<std::uint64_t> rw(static_cast<std::size_t>(n));
        std::uint64_t R = 0;
        for (int t = 0; t < n; ++t) { rw[static_cast<std::size_t>(t)] = residual_weight(P.weight(t), P.W, Q.weight(t), Q.W); R += rw[static_cast<std::size_t>(t)]; }
        long double reject_total = 0;
        for (int x = 0; x < n; ++x) {
            const std::uint64_t wq = Q.weight(x);
            if (!wq) continue;
            const long double qx = static_cast<long double>(wq) / static_cast<long double>(Q.W);
            const long double px = static_cast<long double>(P.weight(x)) / static_cast<long double>(P.W);
            const long double a = std::min<long double>(1.0L, px / qx);   // acceptance probability of the test u * wq * Wp < wp * Wq with u uniform on [0, 1)
            out[static_cast<std::size_t>(x)] += qx * a;
            reject_total += qx * (1.0L - a);
        }
        if (reject_total > 1e-18L) {
            CHECK(R > 0);
            for (int t = 0; t < n; ++t) out[static_cast<std::size_t>(t)] += reject_total * static_cast<long double>(rw[static_cast<std::size_t>(t)]) / static_cast<long double>(R);
        }
        for (int t = 0; t < n; ++t) worst = std::max(worst, static_cast<double>(std::fabsl(out[static_cast<std::size_t>(t)] - static_cast<long double>(P.weight(t)) / static_cast<long double>(P.W))));
        ++trials;
    }
    std::printf("%d synthetic (p, q) pairs: max |O(t) - p(t)| = %.3g\n", trials, worst);
    CHECK(worst < 1e-13);
}

// Monte Carlo of the complete CPU round (k = 2) against p: the first token of a round is d_1 if accepted, else the residual draw; its distribution is p_0.
MAAVO_TEST(samp_spec_round_montecarlo) {
    std::mt19937_64 g(31337);
    const int n = 24;
    Params prm;
    prm.temperature = 0.8f;
    prm.top_p = 0.95f;
    std::vector<Dist> P, Q;
    for (int j = 0; j < 3; ++j) P.push_back(process(random_logits(g, n, 1.5f).data(), n, prm, nullptr, 0));
    for (int j = 0; j < 2; ++j) Q.push_back(process(random_logits(g, n, 1.5f).data(), n, prm, nullptr, 0));
    const int N = 600000;
    std::vector<long> cnt(static_cast<std::size_t>(n), 0), cnt2(static_cast<std::size_t>(n), 0);
    long accepted0 = 0;
    for (int i = 0; i < N; ++i) {
        const std::uint64_t idx = static_cast<std::uint64_t>(i) * 3;
        const int d1 = Q[0].sample(rng64(5, idx, 1)), d2 = Q[1].sample(rng64(5, idx + 1, 1));
        const RoundResult r = verify_round(P, Q, {d1, d2}, {d1, d2}, nullptr, 5, idx);
        CHECK(!r.residual_empty);
        const int first = r.accepted >= 1 ? d1 : r.token;
        ++cnt[static_cast<std::size_t>(first)];
        if (r.accepted >= 1) ++accepted0;
        // second token of the round: d_2 if accepted two drafts; the residual / bonus token at position 1 if exactly one was accepted
        if (r.accepted == 2) ++cnt2[static_cast<std::size_t>(r.token)];   // bonus: drawn from p_2
    }
    double chi = 0;
    int dof = 0;
    for (int t = 0; t < n; ++t) {
        const double e = N * P[0].prob(t);
        if (e < 10) continue;
        chi += (cnt[static_cast<std::size_t>(t)] - e) * (cnt[static_cast<std::size_t>(t)] - e) / e;
        ++dof;
    }
    double expect_acc = 0;
    for (int t = 0; t < n; ++t) expect_acc += std::min(P[0].prob(t), Q[0].prob(t));
    std::printf("round token 1: chi2 = %.1f (%d bins), accepted d1 %.4f (expected sum min(p,q) = %.4f)\n", chi, dof, static_cast<double>(accepted0) / N, expect_acc);
    CHECK(chi < dof - 1 + 6.0 * std::sqrt(2.0 * (dof - 1)));   // about 6 sigma
    CHECK(std::fabs(static_cast<double>(accepted0) / N - expect_acc) < 0.004);
    // the bonus token after two accepted drafts follows p_2
    long tot2 = 0;
    for (long c : cnt2) tot2 += c;
    double chi2 = 0;
    int dof2 = 0;
    for (int t = 0; t < n; ++t) {
        const double e = tot2 * P[2].prob(t);
        if (e < 10) continue;
        chi2 += (cnt2[static_cast<std::size_t>(t)] - e) * (cnt2[static_cast<std::size_t>(t)] - e) / e;
        ++dof2;
    }
    std::printf("bonus token (after %ld rounds with 2 accepted): chi2 = %.1f (%d bins)\n", tot2, chi2, dof2);
    CHECK(tot2 > 20000);
    CHECK(chi2 < dof2 - 1 + 6.0 * std::sqrt(2.0 * (dof2 - 1)));
}

// Negative control: a round that skips the residual (draws the rejected position from p instead of norm(max(0, p - q))) must be caught by the same exact check.
MAAVO_TEST(samp_spec_wrong_residual_is_detected) {
    std::mt19937_64 g(4242);
    const int n = 16;
    Params prm;
    prm.temperature = 1.f;
    const Dist P = process(random_logits(g, n, 2.f).data(), n, prm, nullptr, 0);
    const Dist Q = process(random_logits(g, n, 2.f).data(), n, prm, nullptr, 0);
    long double worst = 0;
    std::vector<long double> out(static_cast<std::size_t>(n), 0.0L);
    long double reject_total = 0;
    for (int x = 0; x < n; ++x) {
        const long double qx = static_cast<long double>(Q.weight(x)) / static_cast<long double>(Q.W);
        const long double px = static_cast<long double>(P.weight(x)) / static_cast<long double>(P.W);
        const long double a = std::min<long double>(1.0L, px / qx);
        out[static_cast<std::size_t>(x)] += qx * a;
        reject_total += qx * (1.0L - a);
    }
    for (int t = 0; t < n; ++t) out[static_cast<std::size_t>(t)] += reject_total * P.prob(t);   // WRONG: residual replaced by p
    for (int t = 0; t < n; ++t) worst = std::max(worst, std::fabsl(out[static_cast<std::size_t>(t)] - static_cast<long double>(P.prob(t))));
    std::printf("wrong residual: max |O - p| = %.4g\n", static_cast<double>(worst));
    CHECK(worst > 1e-3);
}

// The levels of the confidence gate from text (--spec-gate)
MAAVO_TEST(samp_gate_from_text) {
    DraftGate g;
    CHECK(DraftGate::parse("1", g) && g.on() && g.compute == kUsualGate.compute && g.verify == kUsualGate.verify);
    CHECK(DraftGate::parse("0", g) && !g.on() && g.describe() == "off");
    CHECK(DraftGate::parse("0.9,0.85,0.6,0.5", g));
    CHECK(g.compute[0] == 0.9 && g.compute[1] == 0.85 && g.verify[0] == 0.6 && g.verify[1] == 0.5);
    const double sure[3] = {1, 1, 1};
    CHECK(g.more(2, sure) && !g.more(3, sure));   // without a level for it there is no fourth draft, however sure the first three are
    CHECK(DraftGate::parse("0.8,0.7,0.6,0.5,0.4,0", g));
    CHECK(g.compute == (DraftGate::Levels{0.8, 0.7, 0.6}) && g.verify == (DraftGate::Levels{0.5, 0.4, 0}) && g.more(3, sure));
    const DraftGate before = g;
    for (const char* bad : {"", "2", "on", "0.9", "0.9,0.8", "0.9,0.8,0.7", "0.9,0.8,0.7,0.6,0.5", "0.9,0.8,0.7,0.6,0.5,0.4,0.3", "0.9,0.8,0.7,1.1", "0.9,0.8,0.7,-0.1", "0.9,,0.7,0.6", "0.9,0.8,0.7,0.6,",
                            "0.9, 0.8,0.7,0.6", "0,0,0,0", "nan,0.8,0.7,0.6"}) {
        const bool taken = DraftGate::parse(bad, g);
        if (taken) std::printf("       '%s' was taken\n", bad);
        CHECK(!taken && g.compute == before.compute && g.verify == before.verify);   // refused, and nothing changed
    }
}

// The confidence gate (DraftGate): exact law of the output of a round, by enumeration of every draft path. p and q are random conditional distributions on a 3-token vocabulary, different after
// every prefix. A round computes and verifies as many drafts as the gate says, positions after the round are drawn from p. The law must equal plain sampling. Negative control: the same
// code with a rule that looks at the drawn token itself (keep draft 2 when q_2(x_2) is large) must differ.
MAAVO_TEST(samp_gate_is_exact_and_a_peeking_gate_is_not) {
    constexpr int V = 3, K = maavo::sampling::kMaxDrafts, L = K + 1, kChains = 81;
    static_assert(K == 4);   // V^K chains
    std::mt19937_64 g(99);
    std::uniform_real_distribution<double> ud(0.0, 1.0);
    double worst = 0, worst_peek = 1e9;
    long kept[K + 1] = {};
    for (int trial = 0; trial < 60; ++trial) {
        // conditional distributions, indexed by the prefix as a base-V number with a leading 1
        std::map<int, std::vector<double>> P, Q;
        auto fill = [&](std::map<int, std::vector<double>>& M, int key) -> const std::vector<double>& {
            auto it = M.find(key);
            if (it != M.end()) return it->second;
            std::vector<double> w(V);
            double sum = 0;
            for (double& x : w) { x = std::exp(3.0 * ud(g)) - (ud(g) < 0.2 ? 1.0 : 0.0); if (x < 1e-3) x = 0; sum += x; }
            for (double& x : w) x /= sum;
            return M[key] = w;
        };
        auto p_of = [&](int key) -> const std::vector<double>& { return fill(P, key); };
        auto q_of = [&](int key) -> const std::vector<double>& { return fill(Q, key); };
        const double first = 0.25 + 0.4 * ud(g), second = 0.1 + 0.3 * ud(g);
        DraftGate gate;
        for (int j = 0; j < K - 1; ++j) {   // of draft j + 2
            gate.compute[j] = j ? gate.compute[j - 1] * (0.4 + 0.4 * ud(g)) : first;
            gate.verify[j] = j ? gate.verify[j - 1] * (0.3 + 0.6 * ud(g)) : second;
        }
        for (int peek = 0; peek < 2; ++peek) {
            std::map<int, double> out;
            std::function<void(int, int, double)> plain = [&](int key, int len, double mass) {
                if (mass == 0) return;
                if (len == L) { out[key] += mass; return; }
                for (int t = 0; t < V; ++t) plain(key * V + t, len + 1, mass * p_of(key)[static_cast<std::size_t>(t)]);
            };
            for (int c = 0; c < kChains; ++c) {
                int x[K];
                for (int j = K - 1, r = c; j >= 0; --j, r /= V) x[j] = r % V;
                int key[K + 1] = {1};
                double mass = 1, qm[K];
                for (int j = 0; j < K; ++j) {
                    const std::vector<double>& q = q_of(key[j]);
                    qm[j] = *std::max_element(q.begin(), q.end());
                    mass *= q[static_cast<std::size_t>(x[j])];
                    key[j + 1] = key[j] * V + x[j];
                }
                if (mass == 0) continue;
                int n = 1;
                while (n < K && gate.more(n, qm)) ++n;
                int k = gate.keep(n, qm);
                if (peek) k = q_of(key[1])[static_cast<std::size_t>(x[1])] > 0.3 ? K : 1;
                else ++kept[k];
                int j = 0;
                for (; j < k; ++j) {
                    const std::vector<double>&p = p_of(key[j]), &q = q_of(key[j]);
                    const std::size_t t = static_cast<std::size_t>(x[j]);
                    const double a = std::min(1.0, p[t] / q[t]);
                    double R = 0;
                    for (int i = 0; i < V; ++i) R += std::max(0.0, p[static_cast<std::size_t>(i)] - q[static_cast<std::size_t>(i)]);
                    if (a < 1)
                        for (int i = 0; i < V; ++i) plain(key[j] * V + i, j + 1, mass * (1 - a) * std::max(0.0, p[static_cast<std::size_t>(i)] - q[static_cast<std::size_t>(i)]) / R);
                    mass *= a;
                }
                plain(key[k], k, mass);   // the bonus token and everything after it
            }
            double d = 0;
            std::map<int, double> ref;
            std::swap(ref, out);
            plain(1, 0, 1.0);   // plain sampling
            for (const auto& kv : out) d = std::max(d, std::fabs(kv.second - (ref.count(kv.first) ? ref[kv.first] : 0.0)));
            if (peek) worst_peek = std::min(worst_peek, d);
            else worst = std::max(worst, d);
        }
    }
    std::printf("gate: max |law - plain| %.3g over 60 random models (paths that keep 1 / 2 / 3 / 4 drafts: %ld / %ld / %ld / %ld); peeking rule: smallest deviation %.3g\n", worst, kept[1], kept[2], kept[3], kept[4], worst_peek);
    CHECK(worst < 1e-14);
    CHECK(kept[1] > 0 && kept[2] > 0 && kept[3] > 0 && kept[4] > 0);
    CHECK(worst_peek > 1e-3);
}
