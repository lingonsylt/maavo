#pragma once
#include <chrono>

namespace maavo {

// Milliseconds on a clock that never goes back: for durations
inline double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

} // namespace maavo
