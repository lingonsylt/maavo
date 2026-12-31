#include "core/sampling.h"

#include <algorithm>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <limits>

namespace maavo::sampling {

std::string Params::validate() const {
    if (!std::isfinite(temperature) || temperature < 0.f) return "temperature must be a finite number >= 0";
    if (!std::isfinite(top_p) || top_p < 0.f || top_p > 1.f) return "top_p must be in [0, 1]";
    if (!std::isfinite(min_p) || min_p < 0.f || min_p > 1.f) return "min_p must be in [0, 1]";
    if (!std::isfinite(repeat_penalty) || repeat_penalty <= 0.f) return "repeat penalty must be a finite number > 0";
    if (!std::isfinite(presence_penalty) || !std::isfinite(frequency_penalty)) return "presence / frequency penalty must be finite";
    if (penalty_last_n < -1) return "penalty_last_n must be >= -1";
    return {};
}

bool DraftGate::parse(const std::string& s, DraftGate& out) {
    if (s == "0") { out = {}; return true; }
    if (s == "1") { out = kUsualGate; return true; }
    std::array<double, 2 * (kMaxDrafts - 1)> x{};
    std::size_t n = 0, at = 0;
    for (;; ++at) {
        const std::size_t end = std::min(s.find(',', at), s.size());
        if (n == x.size()) return false;
        const auto r = std::from_chars(s.data() + at, s.data() + end, x[n]);
        if (r.ec != std::errc() || r.ptr != s.data() + end || !(x[n] >= 0 && x[n] <= 1)) return false;
        ++n;
        at = end;
        if (at == s.size()) break;
    }
    if (n != x.size() && n != x.size() - 2) return false;
    DraftGate g;
    std::copy_n(x.begin(), n / 2, g.compute.begin());
    std::copy_n(x.begin() + static_cast<std::ptrdiff_t>(n / 2), n / 2, g.verify.begin());
    if (n < x.size()) g.compute.back() = 2;   // more than any probability
    if (!g.on()) return false;
    out = g;
    return true;
}

std::string DraftGate::describe() const {
    if (!on()) return "off";
    std::string s = "computes draft 2/3/4 at";
    const auto add = [&s](const Levels& l) {
        for (std::size_t i = 0; i < l.size(); ++i) {
            char b[16];
            std::snprintf(b, sizeof b, "%g", l[i]);
            s += (i ? "/" : " ") + (l[i] > 1 ? std::string("never") : std::string(b));
        }
    };
    add(compute);
    s += ", verifies it at";
    add(verify);
    return s;
}

void build_entries(const std::int32_t* hist, int end, int last_n, int n_limit, std::vector<Entry>& out) {
    out.clear();
    if (last_n == 0 || end <= 0) return;
    const int start = last_n < 0 ? 0 : std::max(0, end - last_n);
    // Long histories can contain many repeats. Count directly and enumerate
    // occupied bits in token order. Bound scratch space for sparse windows.
    if (n_limit <= 0) return;
    if (end - start >= 4096 && n_limit <= 16LL * (end - start)) {
        const auto size = static_cast<std::size_t>(n_limit);
        std::vector<std::int32_t> counts(size);
        std::vector<std::uint64_t> seen((size + 63) / 64);
        for (int i = start; i < end; ++i) {
            const auto t = hist[i];
            if (t < 0 || t >= n_limit) continue;
            ++counts[t];
            seen[t / 64] |= std::uint64_t{1} << (t % 64);
        }
        for (std::size_t word = 0; word < seen.size(); ++word) {
            for (auto bits = seen[word]; bits; bits &= bits - 1) {
                const auto t = word * 64 + std::countr_zero(bits);
                out.push_back({static_cast<std::int32_t>(t), counts[t]});
            }
        }
        return;
    }
    std::vector<std::int32_t> t;
    t.reserve(static_cast<std::size_t>(end - start));
    for (int i = start; i < end; ++i)
        if (hist[i] >= 0 && hist[i] < n_limit) t.push_back(hist[i]);
    std::sort(t.begin(), t.end());
    for (std::size_t i = 0; i < t.size();) {
        std::size_t j = i;
        while (j < t.size() && t[j] == t[i]) ++j;
        out.push_back({t[i], static_cast<std::int32_t>(j - i)});
        i = j;
    }
}

std::uint64_t Dist::weight(int t) const {
    if (greedy) return t == zarg ? 1 : 0;
    if (fkey(z[t]) < kappa) return 0;
    const float dd = z[t] - zmax;
    const float a = dd * invT;
    if (min_p > 0.f && expf(tlast ? dd : a) < min_p) return 0;
    return weight_of(expf(a));
}

int Dist::sample(std::uint64_t R) const {
    if (greedy) return zarg;
    const std::uint64_t r = mulhi64(R, W);
    std::uint64_t cum = 0;
    for (int t = 0; t < n; ++t) {
        cum += weight(t);
        if (cum > r) return t;
    }
    return zarg;   // unreachable: r < W
}

Dist process(const float* z, int n, const Params& p, const Entry* ent, int n_ent) {
    Dist d;
    d.n = n;
    d.z.assign(z, z + n);
    if (p.has_penalties()) {
        for (int i = 0; i < n_ent; ++i) {
            float v = d.z[static_cast<std::size_t>(ent[i].idx)];
            if (p.repeat_penalty != 1.f) v = v <= 0.f ? v * p.repeat_penalty : v / p.repeat_penalty;
            v -= static_cast<float>(ent[i].count) * p.frequency_penalty + static_cast<float>(ent[i].count > 0) * p.presence_penalty;
            d.z[static_cast<std::size_t>(ent[i].idx)] = v;
        }
    }
    d.zmax = d.z[0];
    d.zarg = 0;
    for (int t = 1; t < n; ++t)
        if (d.z[t] > d.zmax) { d.zmax = d.z[t]; d.zarg = t; }
    d.greedy = p.greedy();
    if (d.greedy) { d.W = 1; return d; }
    d.invT = 1.0f / p.temperature;
    d.min_p = std::min(std::max(p.min_p, 0.f), 1.f);
    d.tlast = p.temperature_last;
    std::vector<std::uint32_t> key(static_cast<std::size_t>(n));
    std::vector<std::uint64_t> wfm(static_cast<std::size_t>(n));
    for (int t = 0; t < n; ++t) {
        key[static_cast<std::size_t>(t)] = fkey(d.z[static_cast<std::size_t>(t)]);
        const float dd = d.z[static_cast<std::size_t>(t)] - d.zmax;
        wfm[static_cast<std::size_t>(t)] = weight_of(expf(d.tlast ? dd : dd * d.invT));
    }
    std::uint32_t kappa = 0;
    if (p.top_k > 0 && p.top_k < n) {
        std::vector<std::uint32_t> ks(key);
        std::nth_element(ks.begin(), ks.begin() + (p.top_k - 1), ks.end(), std::greater<std::uint32_t>());
        kappa = ks[static_cast<std::size_t>(p.top_k - 1)];
    }
    if (p.top_p < 1.f) {
        std::vector<std::pair<std::uint32_t, std::uint64_t>> s;   // (key, mass) of the survivors of top_k
        std::uint64_t wf = 0;
        for (int t = 0; t < n; ++t)
            if (key[static_cast<std::size_t>(t)] >= kappa) { s.emplace_back(key[static_cast<std::size_t>(t)], wfm[static_cast<std::size_t>(t)]); wf += wfm[static_cast<std::size_t>(t)]; }
        std::sort(s.begin(), s.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        double tg = std::ceil(static_cast<double>(std::max(p.top_p, 0.f)) * static_cast<double>(wf));
        std::uint64_t target = tg < 1.0 ? 1 : (tg >= static_cast<double>(wf) ? wf : static_cast<std::uint64_t>(tg));
        std::uint64_t cum = 0;
        std::uint32_t kp = kappa;
        for (std::size_t i = 0; i < s.size();) {
            std::size_t j = i;
            while (j < s.size() && s[j].first == s[i].first) cum += s[j++].second;
            if (cum >= target) { kp = s[i].first; break; }
            i = j;
        }
        kappa = std::max(kappa, kp);
    }
    d.kappa = kappa;
    std::uint64_t W = 0;
    for (int t = 0; t < n; ++t) W += d.weight(t);
    d.W = W;
    return d;
}

bool accept_test(std::uint64_t wp_x, std::uint64_t Wp, std::uint64_t wq_x, std::uint64_t Wq, double u) {
    return u * static_cast<double>(wq_x) * static_cast<double>(Wp) < static_cast<double>(wp_x) * static_cast<double>(Wq);
}

std::uint64_t residual_weight(std::uint64_t wp, std::uint64_t Wp, std::uint64_t wq, std::uint64_t Wq) {
    const double P = static_cast<double>(wp) / static_cast<double>(Wp);
    const double Q = wq ? static_cast<double>(wq) / static_cast<double>(Wq) : 0.0;
    const double dlt = P - Q;
    return dlt > 0.0 ? static_cast<std::uint64_t>(dlt * kResidualScale) : 0;
}

RoundResult verify_round(const std::vector<Dist>& P, const std::vector<Dist>& Q, const std::vector<std::int32_t>& draft_tokens, const std::vector<int>& draft_rows,
                         const std::int32_t* inv_map, std::uint64_t seed, std::uint64_t index0) {
    const int k = static_cast<int>(draft_tokens.size());
    int m = 0;
    for (; m < k; ++m) {
        const std::uint64_t wp = P[static_cast<std::size_t>(m)].weight(draft_tokens[static_cast<std::size_t>(m)]);
        const std::uint64_t wq = Q[static_cast<std::size_t>(m)].weight(draft_rows[static_cast<std::size_t>(m)]);
        const double u = unit_double(rng64(seed, index0 + static_cast<std::uint64_t>(m), 2));
        if (!accept_test(wp, P[static_cast<std::size_t>(m)].W, wq, Q[static_cast<std::size_t>(m)].W, u)) break;
    }
    RoundResult r{m, 0, false};
    if (m == k) {
        r.token = P[static_cast<std::size_t>(k)].sample(rng64(seed, index0 + static_cast<std::uint64_t>(k), 0));
        return r;
    }
    const Dist& p = P[static_cast<std::size_t>(m)];
    const Dist& q = Q[static_cast<std::size_t>(m)];
    std::vector<std::uint64_t> rw(static_cast<std::size_t>(p.n));
    std::uint64_t R = 0;
    for (int t = 0; t < p.n; ++t) {
        const int row = inv_map ? inv_map[t] : t;
        rw[static_cast<std::size_t>(t)] = residual_weight(p.weight(t), p.W, row >= 0 ? q.weight(row) : 0, q.W);
        R += rw[static_cast<std::size_t>(t)];
    }
    const std::uint64_t Rn = rng64(seed, index0 + static_cast<std::uint64_t>(m), 3);
    if (R == 0) {
        r.residual_empty = true;
        r.token = p.sample(Rn);
        return r;
    }
    const std::uint64_t pick = mulhi64(Rn, R);
    std::uint64_t cum = 0;
    for (int t = 0; t < p.n; ++t) {
        cum += rw[static_cast<std::size_t>(t)];
        if (cum > pick) { r.token = t; return r; }
    }
    r.token = p.zarg;
    return r;
}

} // namespace maavo::sampling
