// Doctor tool entry point: flag parsing, config lookup, the mandatory
// contention check, profile build and output. Every OS access goes through
// the platform layer; shared code here contains no OS ifdefs.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "core/contention.h"
#include "core/json.h"
#include "platform/platform.h"
#include "platform/platform_ext.h"
#include "tools/doctor/measure.h"
#include "tools/doctor/report.h"

using namespace maavo;

namespace {

void print_usage() {
    std::fputs(
"Usage: doctor [options]\n"
"  --json <path>          write the JSON profile here (default: doctor_out/<auto-named>)\n"
"  --scratch-dir <path>   directory for the I/O test file; REQUIRED unless --skip-io or\n"
"                         --dry-run. Must be on the NVMe drive: tmpfs/ramfs and network\n"
"                         filesystems are refused.\n"
"  --gpu <cardN|BDF>      profile this GPU (default: the amdgpu card with the most VRAM)\n"
"  --hip-lib <path>       HIP runtime library to load (default search: MAAVO_HIP_LIB,\n"
"                         libamdhip64.so, then the paths in config/doctor.json)\n"
"  --scratch-size-mb <n>  I/O test file size in MiB (hard cap 4096)\n"
"  --skip-io              skip the NVMe I/O measurement\n"
"  --quiet                suppress progress output\n"
"  --require-clean        abort before measuring unless the machine is idle\n"
"  --dry-run              cheap read-only probes + contention check only\n"
"  --save-raw <dir>       save raw captures here (default: <json dir>/raw)\n"
"  --help                 show this help\n", stdout);
}

std::string dir_of(const std::string& path) {
    std::string::size_type slash = path.find_last_of("/\\");
    return slash == std::string::npos ? std::string(".") : path.substr(0, slash);
}

// Looks for config/doctor.json next to the working directory and the
// executable. No silent defaults: a missing or malformed config is reported.
bool find_config(std::string& text_out, std::string& path_out) {
    std::vector<std::string> candidates;
    candidates.push_back("config/doctor.json");
    candidates.push_back("../config/doctor.json");
    std::string exe = platform::exe_dir();
    if (!exe.empty()) {
        candidates.push_back(exe + "/config/doctor.json");
        candidates.push_back(exe + "/../config/doctor.json");
    }
    for (const std::string& c : candidates) {
        platform::TextRead r = platform::read_file_text(c);
        if (r.ok) {
            text_out = r.text;
            path_out = c;
            return true;
        }
    }
    return false;
}

} // namespace

int main(int argc, char** argv) {
    doctor::Options opts;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need_value = [&](const char* what) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "doctor: %s requires a value\n", what);
                std::exit(1);
            }
            return argv[++i];
        };
        if (a == "--help") { print_usage(); return 0; }
        else if (a == "--json") opts.json_path = need_value("--json");
        else if (a == "--scratch-dir") opts.scratch_dir = need_value("--scratch-dir");
        else if (a == "--scratch-size-mb") {
            char* end = nullptr;
            long v = std::strtol(need_value("--scratch-size-mb"), &end, 10);
            if (end == nullptr || *end != '\0' || v <= 0) {
                std::fprintf(stderr, "doctor: --scratch-size-mb must be a positive integer\n");
                return 1;
            }
            opts.scratch_size_mb = v;
        }
        else if (a == "--gpu") opts.gpu_selector = need_value("--gpu");
        else if (a == "--hip-lib") opts.hip_lib = need_value("--hip-lib");
        else if (a == "--skip-io") opts.skip_io = true;
        else if (a == "--quiet") opts.quiet = true;
        else if (a == "--require-clean") opts.require_clean = true;
        else if (a == "--dry-run") opts.dry_run = true;
        else if (a == "--save-raw") opts.save_raw_dir = need_value("--save-raw");
        else {
            std::fprintf(stderr, "doctor: unknown option '%s'\n", a.c_str());
            print_usage();
            return 1;
        }
    }
    // Argument validation that must fail fast, before the 10 s contention window.
    if (!opts.dry_run && !opts.skip_io) {
        if (opts.scratch_dir.empty() && platform::fs_policy_supported()) {
            std::fprintf(stderr,
                "doctor: --scratch-dir is required for the I/O test: pass a directory on the NVMe\n"
                "drive (not tmpfs, which would measure RAM), or pass --skip-io.\n");
            return 1;
        }
        std::string why;
        if (!doctor::check_scratch_dir(opts, why)) {
            std::fprintf(stderr, "doctor: %s\n", why.c_str());
            return 1;
        }
    }
    {
        std::string why;
        if (!doctor::validate_gpu_selector(opts, why)) {
            std::fprintf(stderr, "doctor: %s\n", why.c_str());
            return 1;
        }
    }
    // Config: thresholds and LLM patterns live in config/doctor.json.
    DoctorConfig config;
    std::string config_text, config_path;
    bool have_config = find_config(config_text, config_path);
    if (have_config) parse_doctor_config(config_text, config);

    if (!opts.quiet)
        std::printf("doctor: sampling for contention (window %lld ms)...\n",
                    config.ok ? (long long)config.sample_window_ms : 10000LL);
    doctor::ContentionBundle bundle = doctor::run_contention_check(config, opts);
    bundle.config_path = have_config ? config_path : std::string();
    if (!have_config) {
        bundle.config_error = "config/doctor.json not found "
                              "(looked in config/, ../config/, next to the executable)";
        config.ok = false;
    } else if (!config.ok) {
        bundle.config_error = config.error;
    }
    if (!config.ok) {
        // Without a config there are no trustworthy thresholds: the quality
        // of this run is unknown, whatever the samples show.
        bundle.result.verdict = VerdictKind::Unknown;
        bundle.result.reasons.clear();
        bundle.result.unknowns.push_back(bundle.config_error);
    }

    const std::string verdict = verdict_kind_name(bundle.result.verdict);
    if (!opts.quiet) {
        std::printf("doctor: measurement quality = %s\n", verdict.c_str());
        for (const std::string& r : bundle.result.reasons)
            std::printf("  reason: %s\n", r.c_str());
        for (const std::string& u : bundle.result.unknowns)
            std::printf("  unknown: %s\n", u.c_str());
        if (!bundle.gpu_selection_how.empty())
            std::printf("doctor: primary GPU: %s\n", bundle.gpu_selection_how.c_str());
    }

    if (opts.require_clean && bundle.result.verdict != VerdictKind::Clean) {
        std::fprintf(stderr,
            "doctor: --require-clean: aborting, measurement quality is '%s'.\n"
            "Stop other GPU/CPU workload (LLM servers especially) and rerun.\n",
            verdict.c_str());
        return 2;
    }

    // Resolve the raw-capture directory before building (build uses it).
    if (opts.save_raw_dir.empty() && !opts.dry_run) {
        opts.save_raw_dir = opts.json_path.empty()
            ? std::string("doctor_out/raw")
            : dir_of(opts.json_path) + "/raw";
    }

    if (!opts.quiet) std::printf("doctor: capturing machine profile...\n");
    std::string profile_id;
    std::vector<std::string> target_tags;
    mj::Value profile = doctor::build_profile(opts, config, bundle,
                                              profile_id, target_tags);

    // Output paths: explicit --json, or doctor_out/<auto-named file>.
    std::string out_name;
    if (const mj::Value* v = profile.find("output_file_name"); v && v->is_string())
        out_name = v->as_string();
    if (out_name.empty()) out_name = "doctor_" + profile_id + ".json";
    std::string json_path = opts.json_path.empty() ? ("doctor_out/" + out_name)
                                                   : opts.json_path;
    if (!platform::make_directories(dir_of(json_path))) {
        std::fprintf(stderr, "doctor: cannot create output directory for %s\n",
                     json_path.c_str());
        return 1;
    }

    std::string json_text = profile.dump(2);
    {
        FILE* f = std::fopen(json_path.c_str(), "wb");
        if (!f) {
            std::fprintf(stderr, "doctor: cannot write %s\n", json_path.c_str());
            return 1;
        }
        std::fwrite(json_text.data(), 1, json_text.size(), f);
        std::fclose(f);
    }

    std::string summary_path = dir_of(json_path) + "/"
        + out_name.substr(0, out_name.size() - 5) + ".txt";
    std::string summary = doctor::render_summary(profile);
    bool summary_written = false;
    {
        FILE* f = std::fopen(summary_path.c_str(), "wb");
        if (f) {
            std::fwrite(summary.data(), 1, summary.size(), f);
            std::fclose(f);
            summary_written = true;
        } else {
            std::fprintf(stderr, "doctor: cannot write %s\n", summary_path.c_str());
        }
    }

    // In dry run no raw captures are taken, but if the caller asked for a
    // raw directory it still exists (with a note), so wrappers can rely on
    // every RESULT_ line pointing at something real.
    if (opts.dry_run && !opts.save_raw_dir.empty()
        && platform::make_directories(opts.save_raw_dir)) {
        std::string note_path = opts.save_raw_dir + "/dry_run_note.txt";
        FILE* f = std::fopen(note_path.c_str(), "wb");
        if (f) {
            const char* note = "dry run: raw captures are disabled; nothing was "
                               "measured or captured in this run.\n";
            std::fwrite(note, 1, std::strlen(note), f);
            std::fclose(f);
        } else {
            std::fprintf(stderr, "doctor: cannot write %s\n", note_path.c_str());
        }
    }

    if (!opts.quiet) {
        std::printf("doctor: profile id %s, target tags:", profile_id.c_str());
        for (const std::string& t : target_tags) std::printf(" %s", t.c_str());
        std::printf("\n");
        if (const mj::Value* r = profile.find("target_tag_reason");
            r && r->is_string())
            std::printf("doctor: target tag reason: %s\n", r->as_string().c_str());
    }
    // Machine-readable result lines for the run wrappers: absolute paths,
    // printed only once the file (or directory) actually exists.
    auto abs_path = [](const std::string& p) {
        return std::filesystem::absolute(std::filesystem::path(p))
            .lexically_normal().string();
    };
    std::printf("RESULT_JSON=%s\n", abs_path(json_path).c_str());
    if (summary_written)
        std::printf("RESULT_SUMMARY=%s\n", abs_path(summary_path).c_str());
    if (!opts.save_raw_dir.empty() && platform::path_exists(opts.save_raw_dir))
        std::printf("RESULT_RAW=%s\n", abs_path(opts.save_raw_dir).c_str());
    return 0;
}