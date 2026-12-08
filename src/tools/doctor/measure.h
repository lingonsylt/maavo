#pragma once
// Shared types for the doctor tool: options, raw-capture sink, contention
// bundle and the profile builder entry point.
#include <string>
#include <vector>

#include "core/contention.h"
#include "core/json.h"

namespace maavo::doctor {

struct Options {
    std::string json_path;      // empty -> auto-named file in ./doctor_out
    std::string scratch_dir;    // empty -> OS temp dir
    long scratch_size_mb = 0;   // 0 -> config default (capped by config max)
    bool skip_io = false;
    bool quiet = false;
    bool require_clean = false;
    bool dry_run = false;
    std::string save_raw_dir;   // empty -> <directory of json>/raw
};

// Saves raw text of every command/file doctor parses, for later parser
// validation against real captures. Real mode only (dry run saves nothing).
struct RawSink {
    bool enabled = false;
    std::string dir;
    std::vector<std::string> saved; // file names written
    bool save(const std::string& name, const std::string& text);
};

// Contention check result plus the raw samples it was computed from.
struct ContentionBundle {
    ContentionResult result;
    GpuContentionSample gpu;
    CpuContentionSample cpu;
    long long ram_available_bytes = -1; // -1 = unknown
    std::vector<ProcessSnapshot> processes_delta;
    std::string config_path;            // where the config was found (or "")
    std::string config_error;           // why config loading failed (or "")
};

// Runs the mandatory contention check: process snapshots around the
// configured sampling window, CPU busy percent, GPU sample, RAM available.
ContentionBundle run_contention_check(const DoctorConfig& config);

// Serialises the quality block for the top of the JSON document.
mj::Value quality_to_json(const ContentionBundle& bundle);

// Builds the whole machine-profile document (all sections). When
// bundle.result.verdict is Unknown/Contaminated the run still completes.
// Dry runs fill measured fields with "not measured: dry run".
mj::Value build_profile(const Options& opts,
                        const DoctorConfig& config,
                        const ContentionBundle& quality,
                        std::string& profile_id_out,
                        std::vector<std::string>& target_tags_out);

} // namespace maavo::doctor