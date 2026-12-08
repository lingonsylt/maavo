#pragma once
// Statistics helpers for measurements: median, percentile, mean.
// Shared, platform-independent code. Pure functions, unit-tested here.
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

} // namespace maavo