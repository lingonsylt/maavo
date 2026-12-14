#pragma once
// Shared types for the doctor tool: options, raw-capture sink, contention
// bundle and the profile builder entry point.
#include <string>
#include <vector>

#include "core/contention.h"
#include "core/gpu_info.h"
#include "core/json.h"

namespace maavo::doctor {

struct Options {
    std::string json_path;      // empty -> auto-named file in ./doctor_out
    std::string scratch_dir;    // required for the I/O test (unless --skip-io / --dry-run)
    std::string gpu_selector;   // --gpu: "cardN" or PCI BDF; empty -> largest VRAM
    std::string hip_lib;        // --hip-lib: explicit HIP runtime path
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
    GpuContentionSample gpu;                    // the primary GPU's sample
    std::vector<GpuContentionSample> gpus;      // one per GPU, primary included
    std::vector<std::string> gpu_ids;           // "card1 0000:03:00.0", parallel to gpus
    std::vector<std::string> gpu_busy_summaries; // format_summary of the busy samples
    std::string gpu_selection_how;
    CpuContentionSample cpu;
    long long ram_available_bytes = -1; // -1 = unknown
    std::vector<ProcessSnapshot> processes_delta;
    std::string config_path;            // where the config was found (or "")
    std::string config_error;           // why config loading failed (or "")
};

// Runs the mandatory contention check: process snapshots around the
// configured sampling window, CPU busy percent, GPU sample, RAM available.
ContentionBundle run_contention_check(const DoctorConfig& config, const Options& opts);

// Validates --gpu against the cards found on this machine (fast, read-only).
bool validate_gpu_selector(const Options& opts, std::string& error);
// Checks --scratch-dir against the filesystem policy (RAM-backed and network
// filesystems are refused). On refusal `message` says why. Returns true when
// the directory may be used or when the platform has no policy.
bool check_scratch_dir(const Options& opts, std::string& message);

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