#pragma once
// Pack verification: re-reads every tensor from the pack and from the GGUF
// and compares every byte, plus the table, padding and KV checks below.
#include <cstdint>
#include <string>
#include <vector>

#include "core/gguf/gguf.h"
#include "core/pack/reader.h"

namespace maavo::pack {

struct VerifyReport {
    std::uint64_t tensors_compared = 0;     // copied tensors, byte for byte
    std::uint64_t expert_parts_compared = 0;  // (layer, expert, gate/up/down) slices, byte for byte
    std::uint64_t bytes_compared = 0;       // payload bytes memcmp'd (pack vs GGUF)
    std::uint64_t padding_bytes_checked = 0;  // gap bytes proven zero
    std::uint64_t kvs_compared = 0;
    std::uint64_t kv_region_bytes_compared = 0;
    bool engram_checked = false;
    bool engram_bytes_compared = false;     // head/tail window compared (not the whole table)
    std::uint64_t engram_bytes = 0;         // size of the referenced table (not copied)
    std::vector<std::string> notes;
};

struct VerifyOptions {
    bool progress = false;  // progress lines on stderr
};

// true: all checks passed. false: `error` names the first failure.
bool verify_pack(const PackFile& pack, const gguf::GgufFile& gguf,
                 const VerifyOptions& opt, VerifyReport& report, std::string& error);

} // namespace maavo::pack
