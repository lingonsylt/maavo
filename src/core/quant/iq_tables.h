#pragma once
// IQ-type lookup tables (ported from ggml, MIT; see iq_tables.cpp for the notice).
#include <cstdint>

namespace maavo::quant {
extern const std::uint8_t  kmask_iq2xs[8];
extern const std::uint8_t  ksigns_iq2xs[128];
extern const std::uint64_t iq2xxs_grid[256];
extern const std::uint64_t iq2xs_grid[512];
extern const std::uint64_t iq2s_grid[1024];
extern const std::uint32_t iq3xxs_grid[256];
extern const std::uint32_t iq3s_grid[512];
extern const std::int8_t   kvalues_iq4nl[16];
} // namespace maavo::quant
