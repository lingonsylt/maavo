// CPU tests of the copied drafts (src/core/copy_draft.h) against a naive search.
#include <algorithm>
#include <cstdio>
#include <random>

#include "core/copy_draft.h"
#include "test_framework.h"

namespace {
using Ids = std::vector<std::int32_t>;

// The latest earlier occurrence of the last m tokens, by definition.
Ids naive(const Ids& s, int m, int want, std::int32_t n_vocab) {
    const int n = static_cast<int>(s.size());
    for (int src = n - 1; src >= m; --src) {
        if (!std::equal(s.begin() + (src - m), s.begin() + src, s.end() - m)) continue;
        Ids x = s;
        for (int k = 0; k < want; ++k) {
            const std::int32_t t = x[static_cast<std::size_t>(src + k)];
            if (t < 0 || t >= n_vocab) break;
            x.push_back(t);
        }
        return Ids(x.begin() + n, x.end());
    }
    return {};
}
Ids ask(maavo::CopyFinder& f, const Ids& s, int want) {
    Ids out(static_cast<std::size_t>(want), -7);
    out.resize(static_cast<std::size_t>(f.find(s, want, out.data())));
    return out;
}
} // namespace

MAAVO_TEST(copy_finder_equals_naive_search) {
    std::mt19937 g(5);
    int asked = 0, found = 0, bad = 0, resumed_bad = 0;
    for (const int m : {1, 2, 4, 9})
        for (const int alphabet : {2, 5, 50})
            for (int rep = 0; rep < 6; ++rep) {
                maavo::CopyFinder f(m, 40);   // alphabet 50: tokens 40..49 are outside the vocabulary
                Ids s;
                while (s.size() < 600) {
                    // new tokens, or a copy of an earlier stretch; one or several tokens between two calls, as rounds commit them
                    const int len = 1 + static_cast<int>(g() % 5);
                    if (s.size() > 30 && g() % 3) { const std::size_t at = g() % (s.size() - 20); for (int i = 0; i < 12 + len; ++i) s.push_back(s[at + static_cast<std::size_t>(i)]); }
                    else for (int i = 0; i < len; ++i) s.push_back(static_cast<std::int32_t>(g() % static_cast<unsigned>(alphabet)) - (alphabet == 50 && g() % 40 == 0 ? 50 : 0));
                    const int want = 1 + static_cast<int>(g() % 7);
                    const Ids a = ask(f, s, want);
                    ++asked;
                    found += !a.empty();
                    bad += a != naive(s, m, want, 40);
                    if (g() % 16 == 0) { maavo::CopyFinder fresh(m, 40); resumed_bad += ask(fresh, s, want) != a; }
                }
            }
    std::printf("copied drafts: %d calls, %d with a proposal, %d differ from the naive search, %d differ after a resume\n", asked, found, bad, resumed_bad);
    CHECK(found > asked / 4 && found < asked);
    CHECK(bad == 0);
    CHECK(resumed_bad == 0);
}

MAAVO_TEST(copy_finder_repeats_a_pattern) {
    maavo::CopyFinder f(4, 100);
    const Ids s = {9, 1, 2, 3, 1, 2, 3, 1, 2, 3};
    CHECK(ask(f, s, 7) == Ids({1, 2, 3, 1, 2, 3, 1}));
}

MAAVO_TEST(copy_finder_short_sequences) {
    maavo::CopyFinder f(3, 100);
    Ids s;
    CHECK(ask(f, s, 3).empty());
    for (int i = 0; i < 3; ++i) { s.push_back(7); CHECK(ask(f, s, 3).empty()); }
    s.push_back(7);
    CHECK(ask(f, s, 3) == Ids({7, 7, 7}));
}
