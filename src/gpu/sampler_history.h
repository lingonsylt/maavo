#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

#include "core/sampling.h"

namespace maavo::engine {

// Row j sees the committed history followed by drafts [0,j). Appending a
// draft can only move the left edge of the penalty window forward. Keep
// the initial suffix intact and let build_entries slide the window per row.
inline void prepare_penalty_history(std::vector<std::int32_t>& out, const sampling::Params& p,
                                    const std::int32_t* hist, int n_hist, int extra) {
    out.clear();
    if (!p.has_penalties()) return;
    const int keep = p.penalty_last_n < 0 ? n_hist : std::min(n_hist, p.penalty_last_n);
    // The verifier reuses this vector as the committed history grows.
    const auto needed = static_cast<std::size_t>(keep) + extra;
    if (out.capacity() < needed) out.reserve(std::max(needed, out.capacity() * 2));
    if (keep > 0) out.insert(out.end(), hist + (n_hist - keep), hist + n_hist);
}

} // namespace maavo::engine
