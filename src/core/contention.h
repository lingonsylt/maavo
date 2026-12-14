#pragma once
// Contention detection for doctor: config parsing, process snapshots and the
// pure verdict logic. Shared, platform-independent code (no OS headers here);
// the platform layer supplies process lists and CPU/GPU samples.
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace maavo {

// One process as captured by the platform layer.
struct ProcessSnapshot {
    long pid = -1;
    std::string name;
    unsigned long long user_ticks = 0;   // cumulative CPU time
    unsigned long long system_ticks = 0;
    unsigned long long resident_bytes = 0;
};

// ---------- doctor configuration (config/doctor.json) ----------
struct DoctorConfig {
    bool ok = false;
    std::string error;
    long sample_window_ms = 0;
    double vram_used_by_other_mb = 0.0;
    double gpu_utilization_percent = 0.0;
    double cpu_load_percent = 0.0;
    std::vector<std::string> llm_server_patterns;
    long default_scratch_size_mb = 0;
    long max_scratch_size_mb = 0;
    // Optional "hip.candidate_paths": per-OS ("linux" / "windows") library
    // paths tried after the default names. Missing section = empty lists.
    std::map<std::string, std::vector<std::string>> hip_candidate_paths;
};

// Parses the whole config/doctor.json document. Missing sections or keys are
// an error (no silent defaults): the caller turns that into an "unknown"
// measurement-quality verdict.
bool parse_doctor_config(const std::string& text, DoctorConfig& out);

// ---------- contention samples (filled by the platform/measure layer) ----------
struct GpuContentionSample {
    std::string label;            // "card1 (0000:03:00.0)"; "" for a lone legacy sample
    bool is_primary = false;
    bool probe_failed = false;
    std::string probe_error;      // reason when probe_failed
    bool have_vram_used = false;
    long long vram_used_bytes = -1;
    bool have_util_percent = false;
    double util_percent = -1.0;
    std::vector<std::string> gpu_processes; // names of processes holding the GPU, if reportable
};

struct CpuContentionSample {
    bool probe_failed = false;
    std::string probe_error;
    bool have_busy_percent = false;
    double busy_percent = -1.0;
};

enum class VerdictKind { Clean, Contaminated, Unknown };

inline const char* verdict_kind_name(VerdictKind k) {
    switch (k) {
        case VerdictKind::Clean: return "clean";
        case VerdictKind::Contaminated: return "contaminated";
        case VerdictKind::Unknown: return "unknown";
    }
    return "unknown";
}

struct ContentionResult {
    VerdictKind verdict = VerdictKind::Unknown;
    std::vector<std::string> reasons;          // contamination reasons
    std::vector<std::string> unknowns;         // probe failures (verdict unknown)
    std::vector<ProcessSnapshot> top_by_cpu;   // top 5 by CPU ticks over the window
    std::vector<ProcessSnapshot> top_by_rss;   // top 5 by resident memory
    std::vector<ProcessSnapshot> llm_matches;  // processes matching LLM-server patterns
};

// Pure helpers, unit-tested here:
// Top-n process lists, sorted descending, truncated to n.
std::vector<ProcessSnapshot> top_processes(
    const std::vector<ProcessSnapshot>& processes, std::size_t n);

// Merge two snapshots (start/end of the sampling window) into per-process
// CPU-tick deltas. Processes present only at one end contribute their raw
// ticks (start) or raw ticks (end) so short-lived processes still show up.
std::vector<ProcessSnapshot> process_tick_deltas(
    const std::vector<ProcessSnapshot>& before,
    const std::vector<ProcessSnapshot>& after);

// Case-insensitive substring match of a process name against any pattern.
bool name_matches_llm_patterns(const std::string& name,
                               const std::vector<std::string>& patterns);

// The verdict. Rules:
//  - any probe failure -> Unknown (reasons listed in unknowns)
//  - otherwise, threshold breaches or LLM-server processes -> Contaminated
//  - otherwise -> Clean
// RAM availability is reported but carries no threshold (none is defined in
// the config); it appears in the quality block either way.
// Every GPU is evaluated against the same thresholds (task 0.2c): VRAM in use
// and utilization on ANY card contaminate the run, and the reason names the
// card (primary marked). The single-GPU overload is kept for old callers.
ContentionResult evaluate_contention(const DoctorConfig& config,
                                     const std::vector<GpuContentionSample>& gpus,
                                     const CpuContentionSample& cpu,
                                     long long ram_available_bytes,
                                     const std::vector<ProcessSnapshot>& processes_delta);
ContentionResult evaluate_contention(const DoctorConfig& config,
                                     const GpuContentionSample& gpu,
                                     const CpuContentionSample& cpu,
                                     long long ram_available_bytes,
                                     const std::vector<ProcessSnapshot>& processes_delta);

} // namespace maavo