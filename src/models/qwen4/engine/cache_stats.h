#pragma once
#include <cstdint>

namespace maavo::engine {

// What the expert cache (expert_cache.h) has counted
struct ExpertCacheStats {
    std::uint64_t passes = 0;                             // kernel launches that read experts
    std::uint64_t records = 0;                            // (layer, token) routing records
    std::uint64_t selections = 0, hits = 0, misses = 0;   // 8 per record
    std::uint64_t trunk_records = 0, trunk_selections = 0, trunk_hits = 0, trunk_misses = 0;   // the same without the MTP block
    std::uint64_t union_hits = 0, union_misses = 0;       // distinct (pass, layer, expert) triples
    std::uint64_t zero_copy_bytes = 0;                    // expert bytes the kernels read over PCIe: distinct missing experts x expert bytes
    std::uint64_t vram_expert_bytes = 0;                  // expert bytes they read from cells
    std::uint64_t landed = 0;                             // experts the kernels left in a cell
    std::uint64_t refills = 0, refill_bytes = 0;          // refill copies
    std::uint64_t evictions = 0, moved = 0, table_writes = 0;   // moved: out of rows that something else needed
    std::uint64_t rejected = 0, dropped = 0;              // missed experts without a copy: score too low; no free cell or too many copies at once
    std::vector<std::uint64_t> layer_sel, layer_miss;     // per layer
    std::uint64_t seed_bytes = 0;
    double seed_ms = 0;
    std::uint64_t audit_runs = 0, audit_bad = 0;          // table audits and table pointers that differed from the policy's view
    std::uint64_t device_bad_ptr = 0;                     // table pointers the kernels found outside the allowed ranges
};

} // namespace maavo::engine
