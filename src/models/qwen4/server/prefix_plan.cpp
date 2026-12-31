#include "models/qwen4/server/prefix_plan.h"

#include <algorithm>

namespace maavo::server {

PrefixPlan plan_prefix(const std::vector<std::int32_t>& fed, int rollback_floor, const std::vector<std::int32_t>& prompt) {
    PrefixPlan plan;
    if (fed.empty() || prompt.size() < 2) return plan;
    std::size_t common = 0;
    const std::size_t lim = std::min(fed.size(), prompt.size() - 1);   // keep >= 1 prompt token to evaluate
    while (common < lim && fed[common] == prompt[common]) ++common;
    if (common == 0) return plan;
    const int keep = static_cast<int>(common);
    if (common == fed.size()) {
        plan.action = PrefixPlan::Action::Continue;
        plan.keep = keep;
    } else if (rollback_floor >= 0 && keep >= rollback_floor) {
        plan.action = PrefixPlan::Action::Rollback;
        plan.keep = keep;
    }
    return plan;
}

} // namespace maavo::server
