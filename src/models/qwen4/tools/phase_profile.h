#pragma once
// Phase profile of the decode kernels for the command-line tools (EngineOptions::prof): the time of every phase and, from the timeline of the workgroups, how evenly its work is spread.
#include <algorithm>
#include <cstdio>
#include <map>
#include <utility>
#include <vector>

#include "models/qwen4/engine/engine.h"
#include "models/qwen4/kernels/decode_params.h"

namespace maavo::tools {

class PhaseProfile {
public:
    // One launch: (phase, us) in order and, unless empty, [phase][workgroup][2]: end of its own work, barrier seen open
    void add(const std::vector<std::pair<int, double>>& phases, const std::vector<double>& timeline = {}, int wgs = 0) {
        ++launches_;
        std::vector<double> own(static_cast<std::size_t>(wgs));
        for (std::size_t i = 0; i < phases.size(); ++i) {
            Phase& p = phases_[phases[i].first];
            p.us += phases[i].second;
            ++p.n;
            if (wgs < 1 || (i + 1) * 2 * static_cast<std::size_t>(wgs) > timeline.size()) continue;
            double end = 0, last = 0, open = 0;
            for (int w = 0; w < wgs; ++w) {
                const double* t = &timeline[(i * static_cast<std::size_t>(wgs) + static_cast<std::size_t>(w)) * 2];
                own[static_cast<std::size_t>(w)] = t[0] - (i ? t[1 - 2 * wgs] : 0.0);
                end += t[0] / wgs;
                last = w ? std::max(last, t[0]) : t[0];
                open += t[1] / wgs;
            }
            p.by.resize(own.size());
            for (std::size_t w = 0; w < own.size(); ++w) p.by[w] += own[w];
            std::sort(own.begin(), own.end());
            p.first += own.front();
            p.median += own[own.size() / 2];
            p.slowest += own.back();
            p.lag += last - end;
            p.barrier += open - last;
            ++p.timed;
        }
    }
    void add(const engine::EngineStats& st) { add(st.phase_us_last_eval, st.wg_timeline_us, st.workers); }

    long launches() const { return launches_; }
    double total_us() const {   // per launch
        double s = 0;
        for (const auto& [phase, p] : phases_) s += p.us;
        return launches_ ? s / static_cast<double>(launches_) : 0;
    }
    double us(int phase) const {   // per launch
        const auto it = phases_.find(phase);
        return it == phases_.end() ? 0 : it->second.us / static_cast<double>(launches_);
    }
    std::vector<int> phases() const {   // largest first
        std::vector<std::pair<double, int>> order;
        for (const auto& [phase, p] : phases_) order.push_back({p.us, phase});
        std::sort(order.rbegin(), order.rend());
        std::vector<int> r;
        for (const auto& o : order) r.push_back(o.second);
        return r;
    }
    void print() const {
        bool timed = false;
        for (const auto& [phase, p] : phases_) timed |= p.timed > 0;
        std::printf("  %-32s %9s %7s %8s", "phase", "us/launch", "count", "us each");
        if (timed) std::printf("   own work of a workgroup, us each: least, median, most; last - mean arrival; barrier");
        std::printf("\n");
        for (const int phase : phases()) {
            const Phase& p = phases_.at(phase);
            std::printf("  %-32s %9.1f %7.2f %8.2f", maavo_pk::phase_name(phase), us(phase), static_cast<double>(p.n) / static_cast<double>(launches_), p.us / static_cast<double>(p.n));
            if (p.timed) {
                const double n = static_cast<double>(p.timed);
                std::printf("   %7.2f %7.2f %7.2f  %7.2f  %6.2f", p.first / n, p.median / n, p.slowest / n, p.lag / n, p.barrier / n);
            }
            std::printf("\n");
            if (p.timed) {   // the own work of every workgroup
                std::printf("  BY %-32s", maavo_pk::phase_name(phase));
                for (const double us : p.by) std::printf(" %.2f", us / static_cast<double>(p.timed));
                std::printf("\n");
            }
        }
        std::printf("  %-32s %9.1f\n", "sum", total_us());
    }

private:
    struct Phase { double us = 0, first = 0, median = 0, slowest = 0, lag = 0, barrier = 0; long n = 0, timed = 0; std::vector<double> by; };
    std::map<int, Phase> phases_;
    long launches_ = 0;
};

} // namespace maavo::tools
