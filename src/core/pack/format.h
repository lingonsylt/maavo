#pragma once
// maavo pack, format v0 constants (docs/spec/engine_architecture.md section 4).
#include <cstdint>

namespace maavo::pack {

constexpr char kMagic[8] = {'M', 'A', 'A', 'V', 'O', 'P', 'K', '\0'};
constexpr std::uint32_t kFormatVersion = 0;
constexpr std::uint64_t kPrefixBytes = 16;      // magic(8) + version(4) + header_bytes(4)
constexpr std::uint64_t kRegionAlign = 4096;    // every region, every expert unit
constexpr std::uint64_t kTensorAlign = 256;     // dense tensors and expert-unit parts
constexpr std::uint64_t kKvArrayAlign = 64;     // arrays inside the kv-data region
// KV arrays with more elements than this go to a data region instead of the JSON.
constexpr std::uint64_t kInlineArrayMax = 256;

constexpr std::uint64_t align_up(std::uint64_t v, std::uint64_t a) { return (v + a - 1) / a * a; }

} // namespace maavo::pack
