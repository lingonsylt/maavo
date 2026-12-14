#include "core/contention.h"

#include <algorithm>
#include <cctype>

#include "core/json.h"

namespace maavo {

namespace {

std::string lower_copy(const std::string& s) {
    std::string out = s;
    for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

bool get_number(const mj::Value& obj, const char* key, double& out) {
    const mj::Value* v = obj.find(key);
    if (!v || !v->is_number()) return false;
    out = v->as_number();
    return true;
}

bool get_number(const mj::Value& obj, const char* key, long& out) {
    double d = 0.0;
    if (!get_number(obj, key, d)) return false;
    long as_long = static_cast<long>(d);
    if (static_cast<double>(as_long) != d) return false;
    out = as_long;
    return true;
}

} // namespace

bool parse_doctor_config(const std::string& text, DoctorConfig& out) {
    out = DoctorConfig();
    mj::Value root;
    std::string error;
    if (!mj::parse(text, root, error)) {
        out.error = "config parse error: " + error;
        return false;
    }
    if (!root.is_object()) {
        out.error = "config root is not an object";
        return false;
    }
    const mj::Value* contention = root.find("contention");
    if (!contention || !contention->is_object()) {
        out.error = "config: missing 'contention' section";
        return false;
    }
    if (!get_number(*contention, "sample_window_ms", out.sample_window_ms)
        || out.sample_window_ms <= 0) {
        out.error = "config: contention.sample_window_ms missing or invalid";
        return false;
    }
    const mj::Value* thresholds = contention->find("thresholds");
    if (!thresholds || !thresholds->is_object()) {
        out.error = "config: missing contention.thresholds";
        return false;
    }
    if (!get_number(*thresholds, "vram_used_by_other_mb", out.vram_used_by_other_mb)) {
        out.error = "config: thresholds.vram_used_by_other_mb missing";
        return false;
    }
    if (!get_number(*thresholds, "gpu_utilization_percent", out.gpu_utilization_percent)) {
        out.error = "config: thresholds.gpu_utilization_percent missing";
        return false;
    }
    if (!get_number(*thresholds, "cpu_load_percent", out.cpu_load_percent)) {
        out.error = "config: thresholds.cpu_load_percent missing";
        return false;
    }
    const mj::Value* patterns = contention->find("llm_server_patterns");
    if (!patterns || !patterns->is_array() || patterns->items().empty()) {
        out.error = "config: contention.llm_server_patterns missing or empty";
        return false;
    }
    for (const mj::Value& p : patterns->items()) {
        if (!p.is_string() || p.as_string().empty()) {
            out.error = "config: llm_server_patterns must contain non-empty strings";
            return false;
        }
        out.llm_server_patterns.push_back(p.as_string());
    }
    const mj::Value* io = root.find("io");
    if (!io || !io->is_object()) {
        out.error = "config: missing 'io' section";
        return false;
    }
    if (!get_number(*io, "default_scratch_size_mb", out.default_scratch_size_mb)
        || out.default_scratch_size_mb <= 0) {
        out.error = "config: io.default_scratch_size_mb missing or invalid";
        return false;
    }
    if (!get_number(*io, "max_scratch_size_mb", out.max_scratch_size_mb)
        || out.max_scratch_size_mb <= 0) {
        out.error = "config: io.max_scratch_size_mb missing or invalid";
        return false;
    }
    if (out.default_scratch_size_mb > out.max_scratch_size_mb) {
        out.error = "config: default_scratch_size_mb exceeds max_scratch_size_mb";
        return false;
    }
    // Optional: hip.candidate_paths.{linux,windows}
    if (const mj::Value* hip = root.find("hip"); hip && hip->is_object()) {
        if (const mj::Value* cp = hip->find("candidate_paths"); cp && cp->is_object()) {
            for (const auto& kv : cp->members()) {
                if (!kv.second.is_array()) {
                    out.error = "config: hip.candidate_paths." + kv.first + " must be an array";
                    return false;
                }
                out.hip_candidate_paths[kv.first]; // key present even when the list is empty
                for (const mj::Value& p : kv.second.items()) {
                    if (!p.is_string() || p.as_string().empty()) {
                        out.error = "config: hip.candidate_paths." + kv.first
                                    + " must contain non-empty strings";
                        return false;
                    }
                    out.hip_candidate_paths[kv.first].push_back(p.as_string());
                }
            }
        }
    }
    out.ok = true;
    return true;
}

std::vector<ProcessSnapshot> top_processes(
    const std::vector<ProcessSnapshot>& processes, std::size_t n) {
    std::vector<ProcessSnapshot> sorted = processes;
    std::stable_sort(sorted.begin(), sorted.end(),
                     [](const ProcessSnapshot& a, const ProcessSnapshot& b) {
                         unsigned long long ta = a.user_ticks + a.system_ticks;
                         unsigned long long tb = b.user_ticks + b.system_ticks;
                         if (ta != tb) return ta > tb;
                         return a.pid < b.pid;
                     });
    if (sorted.size() > n) sorted.resize(n);
    return sorted;
}

std::vector<ProcessSnapshot> process_tick_deltas(
    const std::vector<ProcessSnapshot>& before,
    const std::vector<ProcessSnapshot>& after) {
    std::vector<ProcessSnapshot> out;
    out.reserve(after.size());
    for (const ProcessSnapshot& a : after) {
        ProcessSnapshot d = a;
        for (const ProcessSnapshot& b : before) {
            if (b.pid == a.pid) {
                d.user_ticks = a.user_ticks >= b.user_ticks ? a.user_ticks - b.user_ticks : 0;
                d.system_ticks =
                    a.system_ticks >= b.system_ticks ? a.system_ticks - b.system_ticks : 0;
                break;
            }
        }
        out.push_back(std::move(d));
    }
    return out;
}

bool name_matches_llm_patterns(const std::string& name,
                               const std::vector<std::string>& patterns) {
    const std::string low = lower_copy(name);
    for (const std::string& p : patterns) {
        if (p.empty()) continue;
        if (low.find(lower_copy(p)) != std::string::npos) return true;
    }
    return false;
}

ContentionResult evaluate_contention(const DoctorConfig& config,
                                     const GpuContentionSample& gpu,
                                     const CpuContentionSample& cpu,
                                     long long ram_available_bytes,
                                     const std::vector<ProcessSnapshot>& processes_delta) {
    return evaluate_contention(config, std::vector<GpuContentionSample>{gpu}, cpu,
                               ram_available_bytes, processes_delta);
}

ContentionResult evaluate_contention(const DoctorConfig& config,
                                     const std::vector<GpuContentionSample>& gpus,
                                     const CpuContentionSample& cpu,
                                     long long ram_available_bytes,
                                     const std::vector<ProcessSnapshot>& processes_delta) {
    (void)ram_available_bytes; // reported by the caller; no threshold defined
    ContentionResult result;
    result.top_by_cpu = top_processes(processes_delta, 5);
    std::vector<ProcessSnapshot> by_rss = processes_delta;
    std::stable_sort(by_rss.begin(), by_rss.end(),
                     [](const ProcessSnapshot& a, const ProcessSnapshot& b) {
                         if (a.resident_bytes != b.resident_bytes)
                             return a.resident_bytes > b.resident_bytes;
                         return a.pid < b.pid;
                     });
    if (by_rss.size() > 5) by_rss.resize(5);
    result.top_by_rss = std::move(by_rss);

    for (const ProcessSnapshot& p : processes_delta) {
        if (name_matches_llm_patterns(p.name, config.llm_server_patterns))
            result.llm_matches.push_back(p);
    }

    // Probe failures make the run's quality unknown.
    for (const GpuContentionSample& gpu : gpus) {
        const std::string who = gpu.label.empty() ? std::string("GPU")
            : "GPU " + gpu.label + (gpu.is_primary ? " (primary)" : "");
        if (gpu.probe_failed)
            result.unknowns.push_back(who + " contention probe failed: " + gpu.probe_error);
        if (gpu.have_vram_used) {
            double used_mb = static_cast<double>(gpu.vram_used_bytes) / (1024.0 * 1024.0);
            if (used_mb > config.vram_used_by_other_mb) {
                result.reasons.push_back(who + " VRAM in use: " + std::to_string((long long)used_mb)
                                         + " MiB exceeds threshold "
                                         + std::to_string((long long)config.vram_used_by_other_mb)
                                         + " MiB");
            }
        }
        if (gpu.have_util_percent && gpu.util_percent > config.gpu_utilization_percent) {
            result.reasons.push_back(who + " utilization " + std::to_string(gpu.util_percent)
                                     + "% exceeds threshold "
                                     + std::to_string(config.gpu_utilization_percent) + "%");
        }
        if (!gpu.gpu_processes.empty()) {
            result.reasons.push_back("processes holding " + (gpu.label.empty() ? std::string("the GPU") : who) + ": " + gpu.gpu_processes[0]);
            for (std::size_t i = 1; i < gpu.gpu_processes.size(); ++i)
                result.reasons.back() += ", " + gpu.gpu_processes[i];
        }
    }
    if (cpu.probe_failed)
        result.unknowns.push_back("CPU contention probe failed: " + cpu.probe_error);

    if (cpu.have_busy_percent && cpu.busy_percent > config.cpu_load_percent) {
        result.reasons.push_back("CPU load " + std::to_string(cpu.busy_percent)
                                 + "% exceeds threshold "
                                 + std::to_string(config.cpu_load_percent) + "%");
    }
    if (!result.llm_matches.empty()) {
        result.reasons.push_back("LLM-server-like processes present: " + result.llm_matches[0].name);
        for (std::size_t i = 1; i < result.llm_matches.size(); ++i)
            result.reasons.back() += ", " + result.llm_matches[i].name;
    }

    if (!result.unknowns.empty()) {
        result.verdict = VerdictKind::Unknown;
        for (const std::string& u : result.unknowns) result.reasons.push_back(u);
    } else if (!result.reasons.empty()) {
        result.verdict = VerdictKind::Contaminated;
    } else {
        result.verdict = VerdictKind::Clean;
    }
    return result;
}

} // namespace maavo