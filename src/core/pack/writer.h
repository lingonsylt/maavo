#pragma once
// Pack v0 writer: sequential, large writes. The output is written to
// "<out>.tmp" and renamed on success, so a crashed run never leaves a
// plausible-looking partial pack under the final name.
#include <string>

#include "core/pack/layout.h"

namespace maavo::pack {

struct WriteOptions {
    bool progress = false;           // progress lines on stderr
    bool check_disk_space = true;    // refuse when the target filesystem is too small
    std::uint64_t disk_margin = std::uint64_t{1} << 30;  // free space kept beyond the pack
};

// `plan` must have been through finish_header(). On success the file exists
// with exactly plan.file_bytes() bytes.
bool write_pack(const PackPlan& plan, const std::string& out_path,
                const WriteOptions& opt, std::string& error);

} // namespace maavo::pack
