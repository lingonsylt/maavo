#pragma once

#include <cstddef>
#include <stdexcept>
#include <vector>

namespace maavo::server::scheduler_detail {

// Intrusive so even a failed finalization can retire a caller without allocating.
// Only the scheduler touches the list. Publish under the callers' wait mutex
// after all of the current step's candidate lists have gone out of scope.
template<class Job>
class Completions {
    Job* head_ = nullptr;
public:
    bool empty() const noexcept { return !head_; }
    void retire(Job& j) noexcept {
        j.next_done = head_;
        head_ = &j;
    }
    void publish() noexcept {
        while (head_) {
            Job* j = head_;
            head_ = j->next_done;
            j->done = true;
        }
    }
};

inline bool reserve_pages(int& available, int needed) {
    if (needed > available) return false;
    available -= needed;
    return true;
}

inline std::vector<const float*> catchup_rows(const std::vector<std::vector<float>>& log, int start, int past, int end) {
    if (start < 0 || past < start || end < past || static_cast<std::size_t>(end - start) != log.size())
        throw std::runtime_error("concurrent scheduler: incomplete MTP hidden log");
    std::vector<const float*> rows;
    rows.reserve(static_cast<std::size_t>(end - past));
    for (int p = past; p < end; ++p) rows.push_back(log[static_cast<std::size_t>(p - start)].data());
    return rows;
}

} // namespace maavo::server::scheduler_detail
