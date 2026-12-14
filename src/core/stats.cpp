#include "core/stats.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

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

Summary summarize(const std::vector<double>& values) {
    Summary s;
    s.n = values.size();
    if (values.empty()) {
        const double nan = std::nan("");
        s.min = s.median = s.p90 = s.p99 = s.max = s.mean = nan;
        return s;
    }
    min_max(values, s.min, s.max);
    s.median = percentile(values, 50.0);
    s.p90 = percentile(values, 90.0);
    s.p99 = percentile(values, 99.0);
    s.mean = mean(values);
    return s;
}

std::string format_summary(const Summary& s, const char* unit, int decimals) {
    if (s.n == 0) return "n=0 (no samples)";
    char buf[320];
    std::snprintf(buf, sizeof(buf),
                  "n=%zu min=%.*f p50=%.*f p90=%.*f p99=%.*f max=%.*f mean=%.*f %s",
                  s.n, decimals, s.min, decimals, s.median, decimals, s.p90,
                  decimals, s.p99, decimals, s.max, decimals, s.mean,
                  unit ? unit : "");
    return std::string(buf);
}

} // namespace maavo