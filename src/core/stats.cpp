#include "core/stats.h"

#include <algorithm>
#include <cmath>

namespace maavo {

double median(std::vector<double> values) {
    if (values.empty()) return std::nan("");
    std::sort(values.begin(), values.end());
    const size_t n = values.size();
    if (n % 2 == 1) return values[n / 2];
    const double a = values[n / 2 - 1];
    const double b = values[n / 2];
    return 0.5 * (a + b);
}

double percentile(std::vector<double> values, double p) {
    if (values.empty()) return std::nan("");
    if (p <= 0.0) p = 0.0;
    if (p >= 100.0) p = 100.0;
    std::sort(values.begin(), values.end());
    const size_t n = values.size();
    if (n == 1) return values[0];
    const double rank = (p / 100.0) * static_cast<double>(n - 1);
    const size_t lo = static_cast<size_t>(std::floor(rank));
    const size_t hi = static_cast<size_t>(std::ceil(rank));
    if (lo == hi) return values[lo];
    const double frac = rank - static_cast<double>(lo);
    return values[lo] + frac * (values[hi] - values[lo]);
}

double mean(const std::vector<double>& values) {
    if (values.empty()) return std::nan("");
    double sum = 0.0;
    for (double v : values) sum += v;
    return sum / static_cast<double>(values.size());
}

void min_max(const std::vector<double>& values, double& out_min, double& out_max) {
    if (values.empty()) {
        out_min = std::nan("");
        out_max = std::nan("");
        return;
    }
    out_min = *std::min_element(values.begin(), values.end());
    out_max = *std::max_element(values.begin(), values.end());
}

} // namespace maavo