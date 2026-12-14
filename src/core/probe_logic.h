#pragma once
// Pure planning and decision logic for the doctor's memory probes (task 0.2c
// and 0.2d): pinned-memory stepping and stop rules, host<->GPU transfer
// sweeps, RAM-bandwidth sizing. No OS or HIP calls here, so every rule is
// unit-tested; the doctor wires them to the real calls.
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace maavo {

constexpr std::size_t kMiB = 1024ull * 1024ull;
constexpr std::size_t kGiB = 1024ull * kMiB;

// ---------- pinned-memory probes ----------
// 1 MiB, doubling to 1 GiB, then +1 GiB steps up to and including 20 GiB.
std::vector<std::size_t> pin_probe_steps();
// Stop before MemAvailable would drop below the floor (3 GiB) if `next_bytes`
// were pinned. A negative or unknown availability also stops (reported).
constexpr long long kPinProbeFloorBytes = 3ll * (long long)kGiB;
bool pin_probe_would_breach_floor(std::size_t next_bytes, long long mem_available_bytes,
                                  long long floor_bytes = kPinProbeFloorBytes);

struct PinStep {
    std::size_t bytes = 0;
    bool attempted = false;
    bool ok = false;
    std::string error;       // empty on success
    double ms = 0.0;         // time taken to pin (only when attempted)
};
struct PinProbeResult {
    std::vector<PinStep> steps;          // attempted steps, in order
    std::size_t max_ok_bytes = 0;        // largest successful step
    std::string stop_reason;             // why the loop ended
    std::size_t first_failed_bytes = 0;  // 0 when no step failed
};
// attempt(bytes, error, ms): acquire, time, release in one call; returns
// success. mem_available() returns MemAvailable in bytes, or -1 if unknown.
PinProbeResult run_pin_probe(
    const std::vector<std::size_t>& steps,
    const std::function<long long()>& mem_available,
    const std::function<bool(std::size_t, std::string&, double&)>& attempt,
    long long floor_bytes = kPinProbeFloorBytes);

// ---------- host <-> GPU transfer sweep ----------
constexpr std::size_t kExpertBytes = 1782579; // the expert size used by the plan
std::vector<std::size_t> transfer_sizes();    // 4 KiB, 64 KiB, expert, 16 MiB, 256 MiB
constexpr int kTransferRuns = 20;
constexpr int kTransferWarmups = 3;
// Decimal GB/s of `bytes` moved in `microseconds`; 0 if the time is not positive.
double gbps_from_us(std::size_t bytes, double microseconds);

// ---------- RAM bandwidth ----------
// Per-array buffer: 1 GiB, or a quarter of MemAvailable if that is smaller;
// rounded down to a multiple of 4096 * max_threads so every thread's slice is
// whole pages. 0 when MemAvailable is unknown or too small to run.
std::size_t ram_bw_buffer_bytes(long long mem_available_bytes, std::size_t max_threads);
// Thread counts 1, 2, 4, 6, 12 kept only up to the logical CPU count.
std::vector<std::size_t> ram_bw_thread_counts(std::size_t logical_cpus,
                                              std::vector<std::size_t>* skipped = nullptr);
constexpr int kRamBwMinRuns = 5;
// Decimal GB/s.
double gbps_from_seconds(double bytes, double seconds);

} // namespace maavo
