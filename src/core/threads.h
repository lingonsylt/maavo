#pragma once
#include <cstddef>
#include <exception>
#include <thread>
#include <vector>

namespace maavo {

// Runs f(0) .. f(n - 1), each on a thread of its own, and waits for all of them. An exception of one of them comes out here.
template <class F>
void on_threads(int n, const F& f) {
    std::vector<std::exception_ptr> failed(static_cast<std::size_t>(n));
    {
        std::vector<std::jthread> threads;
        for (int t = 0; t < n; ++t)
            threads.emplace_back([&, t] {
                try { f(t); } catch (...) { failed[static_cast<std::size_t>(t)] = std::current_exception(); }
            });
    }
    for (const std::exception_ptr& e : failed) if (e) std::rethrow_exception(e);
}

} // namespace maavo
