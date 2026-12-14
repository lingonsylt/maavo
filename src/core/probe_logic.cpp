#include "core/probe_logic.h"

#include <algorithm>

namespace maavo {

std::vector<std::size_t> pin_probe_steps() {
    std::vector<std::size_t> s;
    for (std::size_t b = kMiB; b <= kGiB; b *= 2) s.push_back(b);
    for (std::size_t g = 2; g <= 20; ++g) s.push_back(g * kGiB);
    return s;
}

bool pin_probe_would_breach_floor(std::size_t next_bytes, long long avail,
                                  long long floor_bytes) {
    if (avail < 0) return true;
    return avail - (long long)next_bytes < floor_bytes;
}

PinProbeResult run_pin_probe(
    const std::vector<std::size_t>& steps,
    const std::function<long long()>& mem_available,
    const std::function<bool(std::size_t, std::string&, double&)>& attempt,
    long long floor_bytes) {
    PinProbeResult r;
    r.stop_reason = "reached the last step (20 GiB)";
    for (std::size_t bytes : steps) {
        const long long avail = mem_available();
        if (avail < 0) {
            r.stop_reason = "stopped: MemAvailable could not be read";
            return r;
        }
        if (pin_probe_would_breach_floor(bytes, avail, floor_bytes)) {
            r.stop_reason = "stopped before the step that would leave less than "
                            + std::to_string(floor_bytes / (long long)kMiB)
                            + " MiB MemAvailable (next step " + std::to_string(bytes / kMiB)
                            + " MiB, MemAvailable " + std::to_string(avail / (long long)kMiB)
                            + " MiB)";
            return r;
        }
        PinStep st;
        st.bytes = bytes;
        st.attempted = true;
        st.ok = attempt(bytes, st.error, st.ms);
        r.steps.push_back(st);
        if (st.ok) {
            r.max_ok_bytes = std::max(r.max_ok_bytes, bytes);
        } else {
            r.first_failed_bytes = bytes;
            r.stop_reason = "first failure at " + std::to_string(bytes / kMiB) + " MiB: "
                            + (st.error.empty() ? std::string("no error text") : st.error);
            return r;
        }
    }
    return r;
}

std::vector<std::size_t> transfer_sizes() {
    return {4 * 1024, 64 * 1024, kExpertBytes, 16 * kMiB, 256 * kMiB};
}

double gbps_from_us(std::size_t bytes, double us) {
    if (!(us > 0.0)) return 0.0;
    return (double)bytes / (us * 1e-6) / 1e9;
}

std::size_t ram_bw_buffer_bytes(long long avail, std::size_t max_threads) {
    if (avail <= 0 || max_threads == 0) return 0;
    const std::size_t unit = 4096 * max_threads;
    const std::size_t quarter = (std::size_t)(avail / 4);
    if (quarter >= kGiB) return (kGiB + unit - 1) / unit * unit; // never below 1 GiB
    return quarter / unit * unit;
}

std::vector<std::size_t> ram_bw_thread_counts(std::size_t logical_cpus,
                                              std::vector<std::size_t>* skipped) {
    std::vector<std::size_t> out;
    for (std::size_t t : {1, 2, 4, 6, 12}) {
        if (t <= logical_cpus) out.push_back(t);
        else if (skipped) skipped->push_back(t);
    }
    return out;
}

double gbps_from_seconds(double bytes, double seconds) {
    if (!(seconds > 0.0)) return 0.0;
    return bytes / seconds / 1e9;
}

} // namespace maavo
