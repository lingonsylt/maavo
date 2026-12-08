#include <cmath>
#include <vector>

#include "core/stats.h"
#include "test_framework.h"

MAAVO_TEST(stats_median_basics) {
    CHECK(std::isnan(maavo::median({})));
    CHECK(maavo::median({5.0}) == 5.0);
    CHECK(maavo::median({3.0, 1.0, 2.0}) == 2.0);
    CHECK(maavo::median({4.0, 1.0, 3.0, 2.0}) == 2.5);
    CHECK(maavo::median({-1.0, 1.0}) == 0.0);
    // Input must not be required to be sorted.
    std::vector<double> unsorted = {9.0, 7.0, 8.0};
    CHECK(maavo::median(unsorted) == 8.0);
}

MAAVO_TEST(stats_percentile_linear_interpolation) {
    CHECK(std::isnan(maavo::percentile({}, 50.0)));
    CHECK(maavo::percentile({10.0}, 99.0) == 10.0);
    // numpy "linear" convention: rank = p/100 * (n - 1).
    const std::vector<double> v10 = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    CHECK(maavo::percentile(v10, 50.0) == 5.5);
    CHECK(maavo::percentile(v10, 0.0) == 1.0);
    CHECK(maavo::percentile(v10, 100.0) == 10.0);
    const std::vector<double> v4 = {1, 2, 3, 4};
    // rank = 0.9 * 3 = 2.7 -> 3 + 0.7 * (4 - 3)
    CHECK(std::fabs(maavo::percentile(v4, 90.0) - 3.7) < 1e-12);
    // Out-of-range p clamps.
    CHECK(maavo::percentile(v4, -5.0) == 1.0);
    CHECK(maavo::percentile(v4, 150.0) == 4.0);
}

MAAVO_TEST(stats_mean_and_min_max) {
    CHECK(std::isnan(maavo::mean({})));
    CHECK(maavo::mean({2.0, 4.0, 9.0}) == 5.0);
    double lo = 0.0, hi = 0.0;
    maavo::min_max({}, lo, hi);
    CHECK(std::isnan(lo) && std::isnan(hi));
    maavo::min_max({3.0, -1.0, 4.0, 1.0}, lo, hi);
    CHECK(lo == -1.0);
    CHECK(hi == 4.0);
    maavo::min_max({7.0}, lo, hi);
    CHECK(lo == 7.0 && hi == 7.0);
}