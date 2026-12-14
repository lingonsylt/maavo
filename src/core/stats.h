#pragma once
// Statistics helpers for measurements: median, percentile, mean.
// Shared, platform-independent code. Pure functions, unit-tested here.
#include <cstddef>
#include <string>
#include <vector>

namespace maavo {

// Median of a non-empty vector; empty input returns NaN.
double median(std::vector<double> values);

// Percentile with linear interpolation between ranks (same convention as
// numpy's default). Empty input returns NaN; n == 1 returns the single value.
double percentile(std::vector<double> values, double p);

// Arithmetic mean; empty input returns NaN.
double mean(const std::vector<double>& values);

// Minimum and maximum; empty input returns NaN for both.
void min_max(const std::vector<double>& values, double& out_min, double& out_max);

// One shared summary of a sample set (task 0.2d): n, min, median (p50), p90,
// p99, max, mean. Every doctor measurement reports through this helper.
// Empty input gives n == 0 and NaN for every statistic.
struct Summary {
    std::size_t n = 0;
    double min = 0.0;
    double median = 0.0;
    double p90 = 0.0;
    double p99 = 0.0;
    double max = 0.0;
    double mean = 0.0;
};
Summary summarize(const std::vector<double>& values);

// "n=20 min=1.2 p50=1.3 p90=1.4 p99=1.5 max=1.6 mean=1.3 <unit>"; "n=0" for
// an empty summary. `decimals` applies to every statistic.
std::string format_summary(const Summary& s, const char* unit, int decimals);

} // namespace maavo