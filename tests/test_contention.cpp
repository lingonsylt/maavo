// Unit tests for the contention logic: config parsing, process-snapshot
// helpers and the verdict rules. Pure, platform-independent code.
#include <string>
#include <vector>

#include "core/contention.h"
#include "test_framework.h"

using namespace maavo;

namespace {

const char* kValidConfig = R"({
  "contention": {
    "sample_window_ms": 10000,
    "thresholds": {
      "vram_used_by_other_mb": 500,
      "gpu_utilization_percent": 5,
      "cpu_load_percent": 10
    },
    "llm_server_patterns": ["llama", "ollama"]
  },
  "io": {
    "default_scratch_size_mb": 4096,
    "max_scratch_size_mb": 4096
  }
})";

DoctorConfig require_config(const std::string& text) {
    DoctorConfig cfg;
    if (!parse_doctor_config(text, cfg))
        throw mft::CheckFailure(std::string("config failed to parse: ") + cfg.error);
    return cfg;
}

bool contains(const std::vector<std::string>& v, const std::string& needle) {
    for (const std::string& s : v)
        if (s.find(needle) != std::string::npos) return true;
    return false;
}

GpuContentionSample clean_gpu() {
    GpuContentionSample g;
    g.probe_failed = false;
    g.have_vram_used = true;
    g.vram_used_bytes = 0;
    g.have_util_percent = true;
    g.util_percent = 0.0;
    return g;
}

CpuContentionSample clean_cpu() {
    CpuContentionSample c;
    c.probe_failed = false;
    c.have_busy_percent = true;
    c.busy_percent = 0.0;
    return c;
}

ProcessSnapshot proc(long pid, const char* name, unsigned long long u,
                     unsigned long long s, unsigned long long rss) {
    ProcessSnapshot p;
    p.pid = pid;
    p.name = name;
    p.user_ticks = u;
    p.system_ticks = s;
    p.resident_bytes = rss;
    return p;
}

} // namespace

MAAVO_TEST(config_valid) {
    DoctorConfig cfg = require_config(kValidConfig);
    CHECK(cfg.ok);
    CHECK_EQ(cfg.sample_window_ms, 10000);
    CHECK_EQ(cfg.vram_used_by_other_mb, 500.0);
    CHECK_EQ(cfg.gpu_utilization_percent, 5.0);
    CHECK_EQ(cfg.cpu_load_percent, 10.0);
    CHECK_EQ(cfg.llm_server_patterns.size(), (std::size_t)2);
    CHECK_EQ(cfg.llm_server_patterns[0], std::string("llama"));
    CHECK_EQ(cfg.llm_server_patterns[1], std::string("ollama"));
    CHECK_EQ(cfg.default_scratch_size_mb, 4096);
    CHECK_EQ(cfg.max_scratch_size_mb, 4096);
}

MAAVO_TEST(config_malformed) {
    DoctorConfig cfg;
    CHECK(!parse_doctor_config("{not json", cfg));
    CHECK(cfg.error.find("parse error") != std::string::npos);
    CHECK(!cfg.ok);
}

MAAVO_TEST(config_missing_contention) {
    DoctorConfig cfg;
    CHECK(!parse_doctor_config("{}", cfg));
    CHECK(cfg.error.find("contention") != std::string::npos);
}

MAAVO_TEST(config_empty_patterns) {
    DoctorConfig cfg;
    const char* text = R"({
      "contention": {
        "sample_window_ms": 10000,
        "thresholds": {
          "vram_used_by_other_mb": 500,
          "gpu_utilization_percent": 5,
          "cpu_load_percent": 10
        },
        "llm_server_patterns": []
      },
      "io": { "default_scratch_size_mb": 1, "max_scratch_size_mb": 1 }
    })";
    CHECK(!parse_doctor_config(text, cfg));
    CHECK(cfg.error.find("empty") != std::string::npos);
}

MAAVO_TEST(config_default_exceeds_max) {
    DoctorConfig cfg;
    const char* text = R"({
      "contention": {
        "sample_window_ms": 10000,
        "thresholds": {
          "vram_used_by_other_mb": 500,
          "gpu_utilization_percent": 5,
          "cpu_load_percent": 10
        },
        "llm_server_patterns": ["llama"]
      },
      "io": { "default_scratch_size_mb": 8192, "max_scratch_size_mb": 4096 }
    })";
    CHECK(!parse_doctor_config(text, cfg));
    CHECK(cfg.error.find("exceeds") != std::string::npos);
}

MAAVO_TEST(config_bad_window) {
    DoctorConfig cfg;
    const char* text = R"({
      "contention": {
        "sample_window_ms": 0,
        "thresholds": {
          "vram_used_by_other_mb": 500,
          "gpu_utilization_percent": 5,
          "cpu_load_percent": 10
        },
        "llm_server_patterns": ["llama"]
      },
      "io": { "default_scratch_size_mb": 1, "max_scratch_size_mb": 1 }
    })";
    CHECK(!parse_doctor_config(text, cfg));
    CHECK(cfg.error.find("sample_window_ms") != std::string::npos);
}
MAAVO_TEST(evaluate_clean) {
    DoctorConfig cfg = require_config(kValidConfig);
    ContentionResult r = evaluate_contention(cfg, clean_gpu(), clean_cpu(),
                                             8LL * 1024 * 1024 * 1024, {});
    CHECK(r.verdict == VerdictKind::Clean);
    CHECK_EQ(r.reasons.size(), (std::size_t)0);
    CHECK_EQ(r.unknowns.size(), (std::size_t)0);
    CHECK_EQ(r.llm_matches.size(), (std::size_t)0);
    CHECK_EQ(r.top_by_cpu.size(), (std::size_t)0);
    CHECK_EQ(r.top_by_rss.size(), (std::size_t)0);
}

MAAVO_TEST(evaluate_vram_contaminated) {
    DoctorConfig cfg = require_config(kValidConfig);
    GpuContentionSample g = clean_gpu();
    g.have_vram_used = true;
    g.vram_used_bytes = 600LL * 1024 * 1024;
    ContentionResult r = evaluate_contention(cfg, g, clean_cpu(), 0, {});
    CHECK(r.verdict == VerdictKind::Contaminated);
    CHECK(contains(r.reasons, "600 MiB exceeds threshold 500 MiB"));
}

MAAVO_TEST(evaluate_util_boundary) {
    DoctorConfig cfg = require_config(kValidConfig);
    GpuContentionSample g = clean_gpu();
    g.have_util_percent = true;
    g.util_percent = 5.0; // exactly at threshold: not contaminated
    ContentionResult r =
        evaluate_contention(cfg, g, clean_cpu(), 0, {});
    CHECK(r.verdict == VerdictKind::Clean);

    g.util_percent = 5.1;
    r = evaluate_contention(cfg, g, clean_cpu(), 0, {});
    CHECK(r.verdict == VerdictKind::Contaminated);
    CHECK(contains(r.reasons, "GPU utilization"));
}

MAAVO_TEST(evaluate_cpu_contaminated) {
    DoctorConfig cfg = require_config(kValidConfig);
    CpuContentionSample c = clean_cpu();
    c.have_busy_percent = true;
    c.busy_percent = 25.0;
    ContentionResult r = evaluate_contention(cfg, clean_gpu(), c, 0, {});
    CHECK(r.verdict == VerdictKind::Contaminated);
    CHECK(contains(r.reasons, "CPU load"));
}

MAAVO_TEST(evaluate_llm_process) {
    DoctorConfig cfg = require_config(kValidConfig);
    std::vector<ProcessSnapshot> ps = {proc(4242, "Ollama.exe", 10, 5, 1024)};
    ContentionResult r =
        evaluate_contention(cfg, clean_gpu(), clean_cpu(), 0, ps);
    CHECK(r.verdict == VerdictKind::Contaminated);
    CHECK(contains(r.reasons, "LLM-server-like processes present: Ollama.exe"));
    CHECK_EQ(r.llm_matches.size(), (std::size_t)1);
    CHECK_EQ(r.top_by_cpu.size(), (std::size_t)1);
}

MAAVO_TEST(evaluate_gpu_processes) {
    DoctorConfig cfg = require_config(kValidConfig);
    GpuContentionSample g = clean_gpu();
    g.gpu_processes = {"some_app.exe"};
    ContentionResult r = evaluate_contention(cfg, g, clean_cpu(), 0, {});
    CHECK(r.verdict == VerdictKind::Contaminated);
    CHECK(contains(r.reasons, "processes holding the GPU: some_app.exe"));
}

MAAVO_TEST(evaluate_unknown_gpu_probe) {
    DoctorConfig cfg = require_config(kValidConfig);
    GpuContentionSample g = clean_gpu();
    g.probe_failed = true;
    g.probe_error = "rocm-smi not found";
    g.have_vram_used = false;
    g.have_util_percent = false;
    ContentionResult r = evaluate_contention(cfg, g, clean_cpu(), 0, {});
    CHECK(r.verdict == VerdictKind::Unknown);
    CHECK(contains(r.unknowns, "GPU contention probe failed: rocm-smi not found"));
    CHECK(contains(r.reasons, "GPU contention probe failed: rocm-smi not found"));
}

MAAVO_TEST(evaluate_unknown_beats_contaminated) {
    DoctorConfig cfg = require_config(kValidConfig);
    CpuContentionSample c = clean_cpu();
    c.probe_failed = true;
    c.probe_error = "proc stat unreadable";
    std::vector<ProcessSnapshot> ps = {proc(7, "llama-server", 1, 1, 1)};
    ContentionResult r = evaluate_contention(cfg, clean_gpu(), c, 0, ps);
    CHECK(r.verdict == VerdictKind::Unknown);
    CHECK(contains(r.unknowns, "CPU contention probe failed: proc stat unreadable"));
    CHECK(contains(r.reasons, "LLM-server-like processes present: llama-server"));
}

MAAVO_TEST(top_processes_sorts_and_truncates) {
    std::vector<ProcessSnapshot> ps = {
        proc(1, "a", 10, 0, 0),
        proc(2, "b", 50, 0, 0),
        proc(3, "c", 50, 0, 0), // tie with b: pid ascending -> b first
        proc(4, "d", 90, 0, 0),
        proc(5, "e", 5, 0, 0),
        proc(6, "f", 40, 0, 0),
        proc(7, "g", 20, 0, 0),
    };
    std::vector<ProcessSnapshot> top = top_processes(ps, 5);
    CHECK_EQ(top.size(), (std::size_t)5);
    CHECK_EQ(top[0].pid, 4L); // 90
    CHECK_EQ(top[1].pid, 2L); // 50, tie broken by pid
    CHECK_EQ(top[2].pid, 3L); // 50
    CHECK_EQ(top[3].pid, 6L); // 40
    CHECK_EQ(top[4].pid, 7L); // 20
    std::vector<ProcessSnapshot> all = top_processes(ps, 100);
    CHECK_EQ(all.size(), (std::size_t)7);
}

MAAVO_TEST(process_tick_deltas) {
    std::vector<ProcessSnapshot> before = {
        proc(1, "a", 100, 50, 0),
        proc(2, "b", 200, 50, 0),
    };
    std::vector<ProcessSnapshot> after = {
        proc(1, "a", 300, 80, 0),
        proc(2, "b", 100, 50, 0), // user ticks went backwards -> delta 0
        proc(3, "new", 10, 5, 0), // only at end: raw ticks
    };
    std::vector<ProcessSnapshot> d = process_tick_deltas(before, after);
    CHECK_EQ(d.size(), (std::size_t)3); // before-only pids dropped
    CHECK_EQ(d[0].user_ticks, 200ULL);
    CHECK_EQ(d[0].system_ticks, 30ULL);
    CHECK_EQ(d[1].user_ticks, 0ULL);
    CHECK_EQ(d[1].system_ticks, 0ULL);
    CHECK_EQ(d[2].user_ticks, 10ULL);
    CHECK_EQ(d[2].system_ticks, 5ULL);
}

MAAVO_TEST(name_matches_llm_patterns) {
    std::vector<std::string> patterns = {"llama", "ollama"};
    CHECK(name_matches_llm_patterns("Ollama.exe", patterns));
    CHECK(name_matches_llm_patterns("llama-server", patterns));
    CHECK(!name_matches_llm_patterns("notepad.exe", patterns));
    CHECK(!name_matches_llm_patterns("anything", {}));
    CHECK(!name_matches_llm_patterns("x", {""})); // empty patterns skipped
    CHECK(name_matches_llm_patterns("MY-OLLAMA-THING", {"ollama"}));
}
// ---------------------------------------------------------------------------
// Multi-GPU contention (task 0.2c): every GPU is evaluated, reasons name it.
// ---------------------------------------------------------------------------
MAAVO_TEST(evaluate_every_gpu_not_just_the_first) {
    DoctorConfig cfg = require_config(kValidConfig);
    GpuContentionSample igpu = clean_gpu();
    igpu.label = "card0 0000:0f:00.0";
    GpuContentionSample dgpu = clean_gpu();
    dgpu.label = "card1 0000:03:00.0";
    dgpu.is_primary = true;
    // The server is on the dGPU (primary): 16 GiB in use and busy.
    dgpu.vram_used_bytes = 16996143104ll;
    dgpu.util_percent = 81.0;
    ContentionResult r = evaluate_contention(cfg, std::vector<GpuContentionSample>{igpu, dgpu},
                                             clean_cpu(), 0, {});
    CHECK(r.verdict == VerdictKind::Contaminated);
    CHECK(contains(r.reasons, "GPU card1 0000:03:00.0 (primary) VRAM in use"));
    CHECK(contains(r.reasons, "GPU card1 0000:03:00.0 (primary) utilization"));
    CHECK(!contains(r.reasons, "card0"));

    // Contention on a non-primary card also contaminates, and says which card.
    igpu.vram_used_bytes = 900ll * 1024 * 1024;
    dgpu.vram_used_bytes = 0;
    dgpu.util_percent = 0.0;
    r = evaluate_contention(cfg, std::vector<GpuContentionSample>{igpu, dgpu}, clean_cpu(), 0, {});
    CHECK(r.verdict == VerdictKind::Contaminated);
    CHECK(contains(r.reasons, "GPU card0 0000:0f:00.0 VRAM in use"));

    // Everything idle on every GPU: clean. A failed probe on any GPU: unknown.
    igpu.vram_used_bytes = 0;
    r = evaluate_contention(cfg, std::vector<GpuContentionSample>{igpu, dgpu}, clean_cpu(), 0, {});
    CHECK(r.verdict == VerdictKind::Clean);
    igpu.probe_failed = true;
    igpu.probe_error = "no files";
    r = evaluate_contention(cfg, std::vector<GpuContentionSample>{igpu, dgpu}, clean_cpu(), 0, {});
    CHECK(r.verdict == VerdictKind::Unknown);
    CHECK(contains(r.unknowns, "card0"));
}

MAAVO_TEST(config_hip_candidate_paths_optional) {
    DoctorConfig base = require_config(kValidConfig);
    CHECK(base.hip_candidate_paths.empty());
    const std::string with_hip = std::string(kValidConfig).substr(0, std::string(kValidConfig).rfind('}'))
        + R"(, "hip": {"candidate_paths": {"linux": ["~/a/libamdhip64.so"], "windows": []}}})";
    DoctorConfig c = require_config(with_hip);
    CHECK_EQ(c.hip_candidate_paths.at("linux").size(), (std::size_t)1);
    CHECK_EQ(c.hip_candidate_paths.at("linux")[0], std::string("~/a/libamdhip64.so"));
    CHECK(c.hip_candidate_paths.at("windows").empty());
}
