// Doctor measurement implementation. Everything OS-facing goes through the
// platform layer; every parsed capture is saved to the raw sink in real mode.
// Numbers are never fabricated: anything not measured is "not measured",
// anything unobtainable is "unavailable: <reason>".
#include "tools/doctor/measure.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

#include "core/cpu_features.h"
#include "core/fields.h"
#include "core/gpu_info.h"
#include "core/hip_runtime.h"
#include "core/io_policy.h"
#include "core/parsers.h"
#include "core/probe_logic.h"
#include "core/profile_id.h"
#include "core/stats.h"
#include "platform/platform.h"
#include "platform/platform_ext.h"

namespace maavo::doctor {

namespace {

mj::Value field_to_json(const Field& f) {
    return f.to_json();
}

Field not_measured_field(const std::string& what) {
    return Field::not_measured("doctor", "not measured: dry run (" + what + ")");
}

std::string trim_copy(const std::string& s) {
    size_t b = 0, e = s.size();
    while (b < e && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) ++b;
    while (e > b && (s[e-1] == ' ' || s[e-1] == '\t' || s[e-1] == '\r' || s[e-1] == '\n')) --e;
    return s.substr(b, e - b);
}

// Bytes -> "N MiB" / "N GiB" style string without rounding away precision:
// one decimal place, clearly labelled as an approximation of the raw bytes
// (the raw byte count is stored alongside wherever it matters).
std::string human_bytes(long long bytes) {
    char buf[64];
    if (bytes < 0) return "unknown";
    if (bytes >= 1024LL * 1024 * 1024)
        std::snprintf(buf, sizeof(buf), "%.1f GiB", (double)bytes / (1024.0*1024*1024));
    else if (bytes >= 1024 * 1024)
        std::snprintf(buf, sizeof(buf), "%.1f MiB", (double)bytes / (1024.0*1024));
    else
        std::snprintf(buf, sizeof(buf), "%lld bytes", bytes);
    return std::string(buf);
}

std::string human_watts(double watts) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.1f W", watts);
    return std::string(buf);
}

std::string fmt(const char* f, double v) {
    char buf[96];
    std::snprintf(buf, sizeof(buf), f, v);
    return buf;
}

// Shared statistics object (task 0.2d): n, min, p50, p90, p99, max, mean.
void set_stats(mj::Value& o, const std::string& prefix, const Summary& s) {
    o.set(prefix + "n", mj::Value::integer((long long)s.n));
    if (s.n == 0) return;
    o.set(prefix + "min", mj::Value::number(s.min));
    o.set(prefix + "p50", mj::Value::number(s.median));
    o.set(prefix + "p90", mj::Value::number(s.p90));
    o.set(prefix + "p99", mj::Value::number(s.p99));
    o.set(prefix + "max", mj::Value::number(s.max));
    o.set(prefix + "mean", mj::Value::number(s.mean));
}

std::string pcie_text(const std::string& speed, long width) {
    return speed + " x" + std::to_string(width);
}

std::string lower_ascii(std::string s) {
    for (char& c : s)
        if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
    return s;
}

mj::Value hop_to_json(const PciHop& h, bool is_slot) {
    mj::Value e = mj::Value::object();
    e.set("bdf", mj::Value::string(h.bdf));
    e.set("role", mj::Value::string(h.role + (is_slot ? "; its link is the upstream slot link" : "")));
    e.set("current_speed", mj::Value::string(h.cur_speed.empty() ? "unavailable" : h.cur_speed));
    e.set("current_width", mj::Value::string(h.cur_width > 0 ? "x" + std::to_string(h.cur_width) : "unavailable"));
    e.set("max_speed", mj::Value::string(h.max_speed.empty() ? "unavailable" : h.max_speed));
    e.set("max_width", mj::Value::string(h.max_width > 0 ? "x" + std::to_string(h.max_width) : "unavailable"));
    if (!h.note.empty()) e.set("note", mj::Value::string(h.note));
    return e;
}

} // namespace

bool RawSink::save(const std::string& name, const std::string& text) {
    if (!enabled) return false;
    if (!platform::make_directories(dir)) return false;
    std::string path = dir + "/" + name;
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    std::fwrite(text.data(), 1, text.size(), f);
    std::fclose(f);
    saved.push_back(name);
    return true;
}

// ---------------------------------------------------------------------------
// Scratch-directory policy (task 0.2c, bug 3).
// ---------------------------------------------------------------------------
namespace {

struct ScratchInspection {
    bool inspected = false;           // fs_info succeeded
    std::string error;
    platform::FsInfo fi;
    std::vector<MountEntry> mounts;
    bool have_mounts = false;
    std::string mounts_error;
    const MountEntry* mount = nullptr; // points into `mounts`
    FsDecision decision;
};

void inspect_scratch(const std::string& dir, ScratchInspection& out) {
    out.fi = platform::fs_info(dir);
    if (!out.fi.ok) {
        out.error = out.fi.error;
        return;
    }
    out.inspected = true;
    std::string text, err;
    if (platform::system_fs().read("/proc/self/mountinfo", text, err)) {
        out.mounts = parse_mountinfo(text);
        out.have_mounts = true;
        out.mount = find_mount_for_path(out.mounts, out.fi.real_path);
    } else {
        out.mounts_error = "/proc/self/mountinfo unreadable: " + err;
    }
    out.decision = decide_scratch_fs(out.fi.fs_type, out.mount ? out.mount->fstype : "");
}

} // namespace

bool check_scratch_dir(const Options& opts, std::string& message) {
    if (opts.scratch_dir.empty() || !platform::fs_policy_supported()) return true;
    ScratchInspection si;
    inspect_scratch(opts.scratch_dir, si);
    if (!si.inspected) {
        message = "cannot inspect --scratch-dir '" + opts.scratch_dir + "': " + si.error;
        return false;
    }
    if (!si.decision.allowed) {
        message = "--scratch-dir '" + opts.scratch_dir + "' is on " + si.decision.fs_name
                  + ": " + si.decision.reason;
        return false;
    }
    return true;
}

bool validate_gpu_selector(const Options& opts, std::string& error) {
    if (opts.gpu_selector.empty()) return true;
    GpuInventory inv = discover_gpus(platform::system_fs());
    if (!inv.ok) {
        error = "--gpu was given but no amdgpu card could be enumerated: " + inv.error;
        return false;
    }
    GpuSelection sel = select_primary_gpu(inv.cards, opts.gpu_selector);
    if (!sel.ok) {
        error = sel.error;
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Contention check: every GPU is sampled once a second during the window.
// ---------------------------------------------------------------------------
ContentionBundle run_contention_check(const DoctorConfig& config, const Options& opts) {
    ContentionBundle bundle;

    // RAM available at start (reported; no threshold defined in config).
    platform::MemoryStatus mem = platform::memory_status();
    if (mem.ok) bundle.ram_available_bytes = (long long)mem.available_bytes;

    GpuInventory inv = discover_gpus(platform::system_fs());
    GpuSelection sel;
    if (inv.ok) sel = select_primary_gpu(inv.cards, opts.gpu_selector);
    std::vector<std::vector<double>> busy(inv.cards.size());
    std::vector<long long> vram_max(inv.cards.size(), -1);
    auto sample_gpus = [&]() {
        for (std::size_t i = 0; i < inv.cards.size(); ++i) {
            refresh_gpu_load(platform::system_fs(), inv.cards[i]);
            if (inv.cards[i].gpu_busy >= 0) busy[i].push_back((double)inv.cards[i].gpu_busy);
            vram_max[i] = std::max(vram_max[i], inv.cards[i].vram_used);
        }
    };

    // Process snapshots around the sampling window.
    platform::ProcessList before = platform::list_processes();
    platform::CpuTimesSample cpu1 = platform::cpu_times_sample();
    long window = config.ok ? config.sample_window_ms : 10000;
    {
        sample_gpus();
        const std::uint64_t t0 = platform::now_ns();
        while (true) {
            const long elapsed = (long)((platform::now_ns() - t0) / 1000000ull);
            if (elapsed >= window) break;
            platform::sleep_ms((int)std::min<long>(1000, window - elapsed));
            sample_gpus();
        }
    }
    platform::ProcessList after = platform::list_processes();
    platform::CpuTimesSample cpu2 = platform::cpu_times_sample();

    if (!before.ok || !after.ok) {
        bundle.result.verdict = VerdictKind::Unknown;
        bundle.result.unknowns.push_back(
            "process listing failed: " + std::string(!before.ok ? before.error : after.error));
    } else {
        bundle.processes_delta = process_tick_deltas(before.processes, after.processes);
    }

    // CPU busy over the window.
    if (!cpu1.ok || !cpu2.ok) {
        bundle.cpu.probe_failed = true;
        bundle.cpu.probe_error = !cpu1.ok ? cpu1.error : cpu2.error;
    } else {
        CpuTimeCounters a, b;
        a.ok = b.ok = true;
        a.user = cpu1.user; a.system = cpu1.system; a.idle = cpu1.idle;
        b.user = cpu2.user; b.system = cpu2.system; b.idle = cpu2.idle;
        double busy_pct = cpu_busy_percent(a, b);
        if (busy_pct != busy_pct) { // NaN
            bundle.cpu.probe_failed = true;
            bundle.cpu.probe_error = "CPU counters did not advance within the window";
        } else {
            bundle.cpu.have_busy_percent = true;
            bundle.cpu.busy_percent = busy_pct;
        }
    }

    // GPU samples: every card (peak VRAM in use, peak utilization).
    if (inv.ok && sel.ok) {
        bundle.gpu_selection_how = sel.how;
        for (std::size_t i = 0; i < inv.cards.size(); ++i) {
            const GpuCard& c = inv.cards[i];
            GpuContentionSample g;
            g.label = c.card + " " + c.bdf;
            g.is_primary = (i == sel.index);
            if (vram_max[i] >= 0) {
                g.have_vram_used = true;
                g.vram_used_bytes = vram_max[i];
            }
            const Summary bs = summarize(busy[i]);
            if (bs.n > 0) {
                g.have_util_percent = true;
                g.util_percent = bs.max;
            }
            if (!g.have_vram_used && !g.have_util_percent) {
                g.probe_failed = true;
                g.probe_error = "neither mem_info_vram_used nor gpu_busy_percent is exposed";
            }
            bundle.gpu_ids.push_back(g.label);
            bundle.gpu_busy_summaries.push_back(format_summary(bs, "%", 0));
            bundle.gpus.push_back(g);
            if (g.is_primary) bundle.gpu = g;
        }
    } else if (inv.ok && !sel.ok) {
        bundle.gpu.probe_failed = true;
        bundle.gpu.probe_error = "primary GPU selection failed: " + sel.error;
        bundle.gpus.push_back(bundle.gpu);
    } else {
        // No sysfs inventory (Windows, or no amdgpu card): the older
        // per-platform probe, labelled as such in the output.
        platform::GpuSysInfo gpu = platform::gpu_sys_info();
        if (!gpu.ok) {
            bundle.gpu.probe_failed = true;
            bundle.gpu.probe_error = gpu.error + " (sysfs inventory: " + inv.error + ")";
        } else {
            if (gpu.have_vram_used) {
                bundle.gpu.have_vram_used = true;
                bundle.gpu.vram_used_bytes = gpu.vram_used_bytes;
            }
            if (gpu.have_gpu_busy) {
                bundle.gpu.have_util_percent = true;
                bundle.gpu.util_percent = (double)gpu.gpu_busy_percent;
            }
        }
        bundle.gpus.push_back(bundle.gpu);
        bundle.gpu_ids.push_back("legacy single-GPU probe");
        bundle.gpu_busy_summaries.push_back("single sample");
    }

    bundle.result = evaluate_contention(
        config, bundle.gpus, bundle.cpu, bundle.ram_available_bytes,
        bundle.processes_delta);
    return bundle;
}

mj::Value quality_to_json(const ContentionBundle& bundle) {
    mj::Value q = mj::Value::object();
    q.set("verdict", mj::Value::string(verdict_kind_name(bundle.result.verdict)));
    mj::Value reasons = mj::Value::array();
    for (const std::string& r : bundle.result.reasons)
        reasons.push_back(mj::Value::string(r));
    q.set("reasons", reasons);
    mj::Value unknowns = mj::Value::array();
    for (const std::string& u : bundle.result.unknowns)
        unknowns.push_back(mj::Value::string(u));
    q.set("unknowns", unknowns);
    q.set("config_file", mj::Value::string(bundle.config_path));

    mj::Value gpu = mj::Value::object();
    gpu.set("vram_used", bundle.gpu.have_vram_used
        ? field_to_json(Field::ok(human_bytes(bundle.gpu.vram_used_bytes), "sysfs:mem_info_vram_used (peak over the window)"))
        : field_to_json(Field::unavailable("sysfs:mem_info_vram_used",
            bundle.gpu.probe_failed ? bundle.gpu.probe_error : "not exposed by this OS")));
    gpu.set("utilization", bundle.gpu.have_util_percent
        ? field_to_json(Field::ok(std::to_string((long long)bundle.gpu.util_percent) + "%",
                                  "sysfs:gpu_busy_percent (peak over the window)"))
        : field_to_json(Field::unavailable("sysfs:gpu_busy_percent",
            bundle.gpu.probe_failed ? bundle.gpu.probe_error : "not exposed by this OS")));
    mj::Value procs = mj::Value::array();
    for (const std::string& p : bundle.gpu.gpu_processes)
        procs.push_back(mj::Value::string(p));
    gpu.set("processes", procs);
    gpu.set("selection", mj::Value::string(bundle.gpu_selection_how));
    // Every GPU, primary included: thresholds were evaluated for each.
    mj::Value all = mj::Value::array();
    for (std::size_t i = 0; i < bundle.gpus.size(); ++i) {
        const GpuContentionSample& g = bundle.gpus[i];
        mj::Value e = mj::Value::object();
        e.set("gpu", mj::Value::string(i < bundle.gpu_ids.size() ? bundle.gpu_ids[i] : std::string("?")));
        e.set("primary", mj::Value::boolean(g.is_primary));
        e.set("vram_used_peak", mj::Value::string(g.have_vram_used
            ? human_bytes(g.vram_used_bytes) : std::string("unavailable")));
        e.set("busy_percent_samples", mj::Value::string(
            i < bundle.gpu_busy_summaries.size() ? bundle.gpu_busy_summaries[i] : std::string("?")));
        if (g.probe_failed) e.set("probe_error", mj::Value::string(g.probe_error));
        all.push_back(e);
    }
    gpu.set("all_gpus", all);
    q.set("gpu", gpu);

    mj::Value cpu = mj::Value::object();
    cpu.set("load_percent", bundle.cpu.have_busy_percent
        ? field_to_json(Field::ok(std::to_string(bundle.cpu.busy_percent) + "%",
                                  "API:cpu_times_sample over window"))
        : field_to_json(Field::unavailable("API:cpu_times_sample", bundle.cpu.probe_error)));
    mj::Value top_cpu = mj::Value::array();
    for (const ProcessSnapshot& p : bundle.result.top_by_cpu) {
        mj::Value e = mj::Value::object();
        e.set("pid", mj::Value::integer(p.pid));
        e.set("name", mj::Value::string(p.name));
        e.set("cpu_ticks_delta", mj::Value::integer(
            (long long)(p.user_ticks + p.system_ticks)));
        top_cpu.push_back(e);
    }
    cpu.set("top5_by_cpu", top_cpu);
    mj::Value top_rss = mj::Value::array();
    for (const ProcessSnapshot& p : bundle.result.top_by_rss) {
        mj::Value e = mj::Value::object();
        e.set("pid", mj::Value::integer(p.pid));
        e.set("name", mj::Value::string(p.name));
        e.set("resident_bytes", mj::Value::integer((long long)p.resident_bytes));
        top_rss.push_back(e);
    }
    cpu.set("top5_by_rss", top_rss);
    q.set("cpu", cpu);

    q.set("ram_available_at_start", bundle.ram_available_bytes >= 0
        ? field_to_json(Field::ok(human_bytes(bundle.ram_available_bytes), "API:memory_status"))
        : field_to_json(Field::unavailable("API:memory_status", "probe failed")));

    mj::Value llm = mj::Value::array();
    for (const ProcessSnapshot& p : bundle.result.llm_matches) {
        mj::Value e = mj::Value::object();
        e.set("pid", mj::Value::integer(p.pid));
        e.set("name", mj::Value::string(p.name));
        llm.push_back(e);
    }
    q.set("llm_server_processes", llm);
    return q;
}

namespace {

// ---------------------------------------------------------------------------
// Section context: HIP library, device inventory, primary GPU.
// ---------------------------------------------------------------------------
struct HipDevice {
    int index = -1;
    bool name_ok = false;
    std::string name;
    std::string name_err;
    bool cu_ok = false;
    long cu = 0;
    std::string cu_err;
    bool pci_ok = false;
    std::string bdf;                  // "0000:03:00.0"
    bool clock_ok = false;
    long clock_khz = 0;
};

struct SectionCtx {
    const Options* opts = nullptr;
    RawSink* raw = nullptr;
    HipFunctions hip;
    bool hip_loaded = false;
    std::string hip_error;            // why not loaded (full attempt list)
    HipLoadReport hip_report;
    std::string hip_version;          // decoded, "" if unavailable
    std::string hip_version_error;
    bool dry_run = false;

    GpuInventory inventory;
    GpuSelection selection;
    std::vector<HipDevice> hip_devices;
    std::string hip_devices_error;    // why enumeration failed ("" if it worked)
    int hip_work_device = -1;         // HIP index of the primary GPU, -1 unknown
    std::string hip_work_device_note; // how it was matched / why not

    const GpuCard* primary() const {
        return (inventory.ok && selection.ok) ? &inventory.cards[selection.index] : nullptr;
    }
};

std::string hip_err(const SectionCtx& ctx, int rc) {
    std::string s = hip_error_name(rc);
    if (ctx.hip.hipGetErrorString) {
        const char* t = ctx.hip.hipGetErrorString(rc);
        if (t && *t) s += std::string(" (") + t + ")";
    }
    return s;
}

Field hip_or_unavailable(const SectionCtx& ctx, const char* what) {
    if (!ctx.hip_loaded)
        return Field::unavailable("runtime:dlopen/LoadLibrary", ctx.hip_error);
    return Field::unavailable("runtime:hip", std::string(what) + ": HIP function unavailable");
}

// Loads the HIP runtime: --hip-lib, MAAVO_HIP_LIB, default names, then the
// config candidates. dlopen/dlsym only; no device call here.
void load_hip(SectionCtx& ctx, const DoctorConfig& config) {
    std::string home;
    if (const char* h = std::getenv("HOME")) home = h;
    std::string env_lib;
    if (const char* e = std::getenv("MAAVO_HIP_LIB")) env_lib = e;
    std::vector<std::string> cfg_paths;
    {
        platform::OsInfo osi = platform::os_info();
        auto it = config.hip_candidate_paths.find(lower_ascii(osi.ok ? osi.name : std::string()));
        if (it != config.hip_candidate_paths.end()) cfg_paths = it->second;
    }
    const std::vector<HipCandidate> cands = build_hip_candidates(
        ctx.opts->hip_lib, env_lib, platform::default_hip_library_names(), cfg_paths, home);
    HipLibraryOps ops;
    ops.open = [](const std::string& path, std::string& err) -> void* {
        platform::LibraryOpen lo = platform::open_library(path);
        err = lo.error;
        return lo.handle;
    };
    ops.symbol = [](void* lib, const char* name) -> void* {
        return platform::dynamic_symbol(lib, name);
    };
    ops.close = [](void* lib) { platform::close_library(lib); };
    ops.path_of = [](void* lib) { return platform::library_file_path(lib); };
    std::vector<std::string> missing;
    ctx.hip_loaded = hip_load_search(cands, ops, ctx.hip, ctx.hip_report, missing);
    if (!ctx.hip_loaded) {
        ctx.hip_error = "HIP runtime " + ctx.hip_report.summary();
        return;
    }
    if (ctx.hip.hipRuntimeGetVersion) {
        int ver = -1;
        int rc = ctx.hip.hipRuntimeGetVersion(&ver);
        if (rc == 0) ctx.hip_version = decode_hip_version(ver) + " (raw " + std::to_string(ver) + ")";
        else ctx.hip_version_error = std::string("hipRuntimeGetVersion failed: ") + hip_error_name(rc);
    } else {
        ctx.hip_version_error = "hipRuntimeGetVersion not exported by the loaded library";
    }
}

// Device enumeration with the permitted calls only (hipGetDeviceCount,
// hipDeviceGetName, hipDeviceGetAttribute). Runs in dry runs too.
void enumerate_hip_devices(SectionCtx& ctx) {
    if (!ctx.hip_loaded) {
        ctx.hip_devices_error = ctx.hip_error;
        return;
    }
    int count = -1;
    int rc = ctx.hip.hipGetDeviceCount(&count);
    if (rc != 0) {
        ctx.hip_devices_error = "hipGetDeviceCount failed: " + hip_err(ctx, rc);
        return;
    }
    if (count <= 0) {
        ctx.hip_devices_error = "hipGetDeviceCount returned 0 devices";
        return;
    }
    for (int i = 0; i < count; ++i) {
        HipDevice d;
        d.index = i;
        if (ctx.hip.hipDeviceGetName) {
            char buf[256] = {0};
            int r = ctx.hip.hipDeviceGetName(buf, (int)sizeof(buf), i);
            if (r == 0) { d.name_ok = true; d.name = buf; }
            else d.name_err = "hipDeviceGetName failed: " + hip_err(ctx, r);
        } else d.name_err = "hipDeviceGetName not exported";
        if (ctx.hip.hipDeviceGetAttribute) {
            int v = 0;
            int r = ctx.hip.hipDeviceGetAttribute(&v, hip::ATTR_MULTIPROCESSOR_COUNT, i);
            if (r == 0) { d.cu_ok = true; d.cu = v; }
            else d.cu_err = "hipDeviceGetAttribute(MULTIPROCESSOR_COUNT) failed: " + hip_err(ctx, r);
            int bus = 0, dev = 0, dom = 0, ck = 0;
            const bool b_ok = ctx.hip.hipDeviceGetAttribute(&bus, hip::ATTR_PCI_BUS_ID, i) == 0;
            const bool d_ok = ctx.hip.hipDeviceGetAttribute(&dev, hip::ATTR_PCI_DEVICE_ID, i) == 0;
            const bool m_ok = ctx.hip.hipDeviceGetAttribute(&dom, hip::ATTR_PCI_DOMAIN_ID, i) == 0;
            if (b_ok && d_ok) {
                d.pci_ok = true;
                char buf[32];
                std::snprintf(buf, sizeof(buf), "%04x:%02x:%02x.0", m_ok ? dom : 0, bus, dev);
                d.bdf = buf;
            }
            if (ctx.hip.hipDeviceGetAttribute(&ck, hip::ATTR_CLOCK_RATE_KHZ, i) == 0) {
                d.clock_ok = true;
                d.clock_khz = ck;
            }
        } else d.cu_err = "hipDeviceGetAttribute not exported";
        ctx.hip_devices.push_back(d);
    }
}

// Maps the primary DRM card to a HIP device by PCI location.
void match_hip_primary(SectionCtx& ctx) {
    const GpuCard* p = ctx.primary();
    if (!p) {
        ctx.hip_work_device_note = "no primary GPU from sysfs";
        return;
    }
    if (ctx.hip_devices.empty()) {
        ctx.hip_work_device_note = "no HIP devices: " + ctx.hip_devices_error;
        return;
    }
    const std::string want = p->bdf.size() >= 11 ? p->bdf.substr(0, 11) : p->bdf; // without function
    for (const HipDevice& d : ctx.hip_devices) {
        if (d.pci_ok && d.bdf.compare(0, 11, want) == 0) {
            ctx.hip_work_device = d.index;
            ctx.hip_work_device_note = "matched by PCI location " + d.bdf;
            return;
        }
    }
    ctx.hip_work_device_note = "no HIP device has PCI location " + want
                               + " (HIP PCI attributes unavailable or the card is hidden from HIP)";
}

mj::Value os_section(const SectionCtx& ctx) {
    mj::Value o = mj::Value::object();
    platform::OsInfo osi = platform::os_info();
    o.set("name", osi.ok ? Field::ok(osi.name, "API:os_info")
                         : Field::unavailable("API:os_info", osi.error));
    o.set("build_or_kernel", osi.ok ? Field::ok(osi.version, "API:os_info")
                                    : Field::unavailable("API:os_info", osi.error));
    o.set("pretty", osi.ok ? Field::ok(osi.pretty, "API:os_info")
                           : Field::unavailable("API:os_info", osi.error));

    platform::GpuDriverInfo drv = platform::gpu_driver_info();
    o.set("gpu_driver", drv.ok ? Field::ok(drv.driver_version, drv.source)
                               : Field::unavailable("driver registry/sysfs", drv.error));

    // HIP library: which one loaded and from where, or every path tried.
    if (ctx.hip_loaded) {
        std::string where = ctx.hip_report.resolved_path.empty()
            ? ctx.hip_report.used.path : ctx.hip_report.resolved_path;
        Field f = Field::ok(where, "runtime:dlopen (" + ctx.hip_report.used.origin + ")");
        f.detail = ctx.hip_report.summary();
        o.set("hip_library", f);
    } else {
        o.set("hip_library", Field::unavailable("runtime:dlopen/LoadLibrary", ctx.hip_error));
    }
    if (ctx.hip_loaded && !ctx.hip_version.empty()) {
        o.set("rocm_hip_version", Field::ok(ctx.hip_version, "runtime:hipRuntimeGetVersion"));
    } else if (ctx.hip_loaded) {
        o.set("rocm_hip_version", Field::unavailable("runtime:hipRuntimeGetVersion",
                                                     ctx.hip_version_error));
    } else {
        o.set("rocm_hip_version", hip_or_unavailable(ctx, "hipRuntimeGetVersion"));
    }

    o.set("compiler", Field::ok(platform::compiler_version_string(),
                                "compile-time:__builtin macros"));
    return o;
}

mj::Value cpu_section(const SectionCtx& ctx) {
    mj::Value o = mj::Value::object();

    // CPU model comes from the platform layer (lscpu//proc/cpuinfo on Linux,
    // registry on Windows); the raw capture rides along for the raw sink.
    platform::CpuModelInfo cmi = platform::cpu_model_info();
    if (ctx.raw && !cmi.raw_capture_name.empty())
        ctx.raw->save(cmi.raw_capture_name, cmi.raw_capture_text);
    Field model = cmi.ok
        ? Field::ok(cmi.model, cmi.source)
        : Field::unavailable("platform:cpu_model_info", cmi.error);
    o.set("model", model);

    platform::CoreTopology topo = platform::core_topology();
    o.set("logical_cores", topo.ok
        ? Field::ok(std::to_string(topo.logical_cpus), "API:core_topology")
        : Field::unavailable("API:core_topology", topo.error));
    o.set("physical_cores", topo.ok
        ? Field::ok(std::to_string(topo.physical_cores), "API:core_topology")
        : Field::unavailable("API:core_topology", topo.error));
    {
        Field pe = topo.ok
            ? Field::ok(topo.hybrid ? "hybrid detected" : "no hybrid asymmetry detected",
                        "API:core_topology")
            : Field::unavailable("API:core_topology", topo.error);
        if (topo.ok && !topo.detail.empty()) pe.detail = topo.detail;
        o.set("pe_topology", pe);
    }

    // ISA flags via CPUID (leaves 1 and 7, XCR0 for OS register-state support).
    mj::Value isa = mj::Value::object();
    platform::CpuidExt ci = platform::cpuid_extended();
    static const char* const kNames[] = {
        "avx", "f16c", "fma", "avx2", "avx512f", "avx512dq", "avx512bw", "avx512vl",
        "avx512ifma", "avx512vbmi", "avx512vbmi2", "avx512bitalg",
        "avx512vpopcntdq", "avx512_bf16", "avx512_vnni", "avx_vnni",
        "os_ymm_state", "os_zmm_state", "avx512_usable"};
    if (ci.ok) {
        const CpuFeatures f = decode_cpu_features(ci.words);
        const char* src = "API:cpuid";
        auto yn = [&](bool v) { return Field::ok(v ? "yes" : "no", src); };
        isa.set("avx", yn(f.avx));
        isa.set("f16c", yn(f.f16c));
        isa.set("fma", yn(f.fma));
        isa.set("avx2", yn(f.avx2));
        isa.set("avx512f", yn(f.avx512f));
        isa.set("avx512dq", yn(f.avx512dq));
        isa.set("avx512bw", yn(f.avx512bw));
        isa.set("avx512vl", yn(f.avx512vl));
        isa.set("avx512ifma", yn(f.avx512ifma));
        isa.set("avx512vbmi", yn(f.avx512vbmi));
        isa.set("avx512vbmi2", yn(f.avx512vbmi2));
        isa.set("avx512bitalg", yn(f.avx512bitalg));
        isa.set("avx512vpopcntdq", yn(f.avx512vpopcntdq));
        isa.set("avx512_bf16", yn(f.avx512bf16));
        isa.set("avx512_vnni", yn(f.avx512vnni));
        isa.set("avx_vnni", yn(f.avx_vnni));
        if (f.have_xcr0) {
            isa.set("os_ymm_state", yn(f.os_ymm_state));
            isa.set("os_zmm_state", yn(f.os_zmm_state));
            isa.set("avx512_usable", yn(f.avx512_usable()));
        } else {
            Field bad = Field::unavailable("API:xgetbv",
                "OSXSAVE is not set or XGETBV could not be read, so OS register-state support is unknown");
            isa.set("os_ymm_state", bad);
            isa.set("os_zmm_state", bad);
            isa.set("avx512_usable", bad);
        }
    } else {
        Field bad = Field::unavailable("API:cpuid", ci.error);
        for (const char* n : kNames) isa.set(n, bad);
    }
    o.set("isa_flags", isa);
    return o;
}

mj::Value ram_section(const SectionCtx& ctx) {
    mj::Value o = mj::Value::object();
    platform::MemoryStatus mem = platform::memory_status();
    o.set("total", mem.ok
        ? Field::ok(human_bytes((long long)mem.total_bytes), "API:memory_status")
        : Field::unavailable("API:memory_status", mem.error));
    o.set("available_now", mem.ok
        ? Field::ok(human_bytes((long long)mem.available_bytes), "API:memory_status")
        : Field::unavailable("API:memory_status", mem.error));

    // Module details come from the platform layer (CIM on Windows, dmidecode
    // on Linux); doctor parses the captured text with the pure parsers.
    platform::MemoryModuleCapture cap = platform::memory_module_capture();
    if (ctx.raw && !cap.raw_capture_name.empty())
        ctx.raw->save(cap.raw_capture_name, cap.raw_capture_text);
    Field modules = Field::unavailable("platform:memory_module_capture", cap.error);
    if (!cap.ok) {
        o.set("modules", modules);
        o.set("type", modules);
        o.set("speed", modules);
        o.set("channels", Field::unavailable(cap.source.empty() ? "platform" : cap.source,
            "channel count not exposed; module details unavailable"));
        return o;
    }

    long long total_bytes = 0;
    long module_count = 0;
    std::string speeds, types;
    if (cap.format == "cim_lines") {
        MemoryModuleInfo info = parse_memory_module_lines(cap.raw_capture_text);
        if (!info.ok || info.modules.empty()) {
            modules = Field::unavailable(cap.source,
                info.ok ? "no modules parsed from capture" : info.error);
            o.set("modules", modules);
            o.set("type", modules);
            o.set("speed", modules);
            o.set("channels", Field::unavailable(cap.source,
                "channel count not exposed; module details unavailable"));
            return o;
        }
        for (const MemoryModule& m : info.modules) {
            total_bytes += m.capacity_bytes;
            ++module_count;
            if (!speeds.empty()) speeds += ", ";
            speeds += std::to_string(m.speed_mts) + " MT/s";
            if (types.empty()) types = m.type_string;
            else if (types.find(m.type_string) == std::string::npos)
                types += ", " + m.type_string;
        }
    } else {
        DmidecodeMemory dm = parse_dmidecode_memory(cap.raw_capture_text);
        if (!dm.ok || dm.installed_modules.empty()) {
            modules = Field::unavailable(cap.source,
                dm.ok ? "no installed modules parsed from capture" : "capture unparseable");
            o.set("modules", modules);
            o.set("type", modules);
            o.set("speed", modules);
            o.set("channels", Field::unavailable(cap.source,
                "channel count not exposed; module details unavailable"));
            return o;
        }
        for (const DmidecodeModule& m : dm.installed_modules) {
            total_bytes += m.size_mb * 1024 * 1024;
            ++module_count;
            if (!speeds.empty()) speeds += ", ";
            speeds += (m.speed_mts > 0 ? std::to_string(m.speed_mts) + " MT/s"
                                       : "speed unknown");
            if (!m.type.empty()) {
                if (types.empty()) types = m.type;
                else if (types.find(m.type) == std::string::npos) types += ", " + m.type;
            }
        }
        if (types.empty()) types = "type unknown";
    }
    char buf[128];
    std::snprintf(buf, sizeof(buf), "%lld module(s), %s total", (long long)module_count,
                  human_bytes(total_bytes).c_str());
    o.set("modules", Field::ok(buf, cap.source));
    o.set("type", Field::ok(types, cap.source));
    o.set("speed", Field::ok(speeds, cap.source));
    o.set("channels", Field::unavailable(cap.source,
        "channel count not exposed by the OS; module count reported instead"));
    return o;
}
// ---------------------------------------------------------------------------
// RAM bandwidth (task 0.2d item 9).
// ---------------------------------------------------------------------------
enum class RamKernel { Read, Write, Copy };

const char* ram_kernel_name(RamKernel k) {
    switch (k) {
        case RamKernel::Read: return "read";
        case RamKernel::Write: return "write";
        case RamKernel::Copy: return "copy";
    }
    return "?";
}

// One pass over `bytes` split across `threads` workers; seconds, or -1.
double run_ram_kernel(RamKernel k, std::size_t threads, char* a, char* b, std::size_t bytes) {
    std::atomic<bool> go(false);
    std::vector<std::uint64_t> sinks(threads, 0);
    std::vector<std::thread> workers;
    const std::size_t slice = bytes / threads / 4096 * 4096;
    for (std::size_t t = 0; t < threads; ++t) {
        workers.emplace_back([&, t]() {
            while (!go.load(std::memory_order_acquire)) {}
            char* pa = a + t * slice;
            char* pb = b + t * slice;
            const std::size_t words = slice / 8;
            if (k == RamKernel::Read) {
                const std::uint64_t* p = reinterpret_cast<const std::uint64_t*>(pa);
                std::uint64_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                std::size_t i = 0;
                for (; i + 4 <= words; i += 4) {
                    s0 += p[i]; s1 += p[i + 1]; s2 += p[i + 2]; s3 += p[i + 3];
                }
                sinks[t] = s0 + s1 + s2 + s3;
            } else if (k == RamKernel::Write) {
                std::uint64_t* p = reinterpret_cast<std::uint64_t*>(pa);
                for (std::size_t i = 0; i < words; ++i) p[i] = (std::uint64_t)i * 0x9E3779B97F4A7C15ull + t;
            } else {
                std::memcpy(pb, pa, slice);
            }
        });
    }
    const std::uint64_t t0 = platform::now_ns();
    go.store(true, std::memory_order_release);
    for (auto& w : workers) w.join();
    const std::uint64_t t1 = platform::now_ns();
    std::uint64_t keep = 0;
    for (std::uint64_t s : sinks) keep ^= s;
    if (keep == 0x1234567890abcdefull) std::fputs("", stderr); // keeps the read loop alive
    return (double)(t1 - t0) / 1e9;
}

mj::Value bandwidth_section(const SectionCtx& ctx) {
    mj::Value o = mj::Value::object();
    if (ctx.dry_run) {
        o.set("single_threaded_copy", not_measured_field("RAM copy bandwidth"));
        o.set("multi_threaded_copy", not_measured_field("RAM copy bandwidth"));
        o.set("kernels", not_measured_field("RAM read/write/copy bandwidth sweep"));
        return o;
    }
    platform::MemoryStatus mem = platform::memory_status();
    if (!mem.ok) {
        Field bad = Field::unavailable("API:memory_status", mem.error);
        o.set("single_threaded_copy", bad);
        o.set("multi_threaded_copy", bad);
        return o;
    }
    std::vector<std::size_t> skipped;
    const std::size_t logical = std::thread::hardware_concurrency();
    const std::vector<std::size_t> threads = ram_bw_thread_counts(logical, &skipped);
    if (threads.empty()) {
        Field bad = Field::unavailable("std::thread::hardware_concurrency",
                                       "logical CPU count unknown or zero");
        o.set("single_threaded_copy", bad);
        o.set("multi_threaded_copy", bad);
        return o;
    }
    const std::size_t max_threads = threads.back();
    const std::size_t buf = ram_bw_buffer_bytes((long long)mem.available_bytes, max_threads);
    // The copy kernel needs two arrays: keep the 3 GiB floor like the pin probes.
    if (buf == 0 || (long long)mem.available_bytes - 2 * (long long)buf < kPinProbeFloorBytes) {
        Field bad = Field::unavailable("measurement:ram bandwidth",
            "MemAvailable " + human_bytes((long long)mem.available_bytes)
            + " is too small for two buffers while keeping 3 GiB free");
        o.set("single_threaded_copy", bad);
        o.set("multi_threaded_copy", bad);
        return o;
    }
    char* a = (char*)std::malloc(buf);
    char* b = (char*)std::malloc(buf);
    if (!a || !b) {
        std::free(a); std::free(b);
        Field bad = Field::unavailable("malloc", human_bytes((long long)buf) + " x2 allocation failed");
        o.set("single_threaded_copy", bad);
        o.set("multi_threaded_copy", bad);
        return o;
    }
    std::memset(a, 1, buf);   // first touch: fault every page in before timing
    std::memset(b, 2, buf);

    o.set("buffer_bytes_per_array", Field::ok(std::to_string(buf), "doctor:min(1 GiB, MemAvailable/4)"));
    if (!skipped.empty()) {
        std::string s;
        for (std::size_t t : skipped) s += (s.empty() ? "" : ", ") + std::to_string(t);
        o.set("skipped_thread_counts", Field::not_measured("doctor",
            "not measured: thread counts " + s + " exceed the " + std::to_string(logical)
            + " logical CPUs"));
    }
    const int runs = kRamBwMinRuns + 2;   // 1 warm-up + 7 timed passes
    mj::Value results = mj::Value::array();
    double copy_single = -1, copy_multi = -1;
    for (RamKernel k : {RamKernel::Read, RamKernel::Write, RamKernel::Copy}) {
        for (std::size_t t : threads) {
            run_ram_kernel(k, t, a, b, buf); // warm-up, discarded
            std::vector<double> gbps;
            for (int i = 0; i < runs - 1; ++i) {
                const double sec = run_ram_kernel(k, t, a, b, buf);
                const double moved = (double)(buf / t / 4096 * 4096 * t);
                const double g = gbps_from_seconds(moved, sec);
                if (g > 0) gbps.push_back(g);
            }
            const Summary s = summarize(gbps);
            mj::Value e = mj::Value::object();
            e.set("kernel", mj::Value::string(ram_kernel_name(k)));
            e.set("threads", mj::Value::integer((long long)t));
            e.set("unit", mj::Value::string(k == RamKernel::Copy
                ? "GB/s (1e9 bytes/s), bytes copied counted once; read+write traffic is 2x"
                : "GB/s (1e9 bytes/s)"));
            set_stats(e, "gbps_", s);
            results.push_back(e);
            if (k == RamKernel::Copy && s.n > 0) {
                if (t == 1) copy_single = s.median;
                if (t == threads.back()) copy_multi = s.median;
            }
        }
    }
    std::free(a);
    std::free(b);
    o.set("kernels", results);
    o.set("runs_per_point", mj::Value::integer(runs - 1));
    o.set("single_threaded_copy", copy_single > 0
        ? Field::ok(fmt("%.2f GB/s", copy_single) + " (p50, 1 thread, copy)", "measurement:memcpy")
        : Field::unavailable("measurement", "no valid single-thread copy run"));
    o.set("multi_threaded_copy", copy_multi > 0
        ? Field::ok(fmt("%.2f GB/s", copy_multi) + " (p50, " + std::to_string(threads.back())
                    + " threads, copy)", "measurement:memcpy")
        : Field::unavailable("measurement", "no valid multi-thread copy run"));
    return o;
}

// ---------------------------------------------------------------------------
// Pinned-memory probes (task 0.2d item 7).
// ---------------------------------------------------------------------------
mj::Value pin_steps_json(const PinProbeResult& r) {
    mj::Value arr = mj::Value::array();
    for (const PinStep& s : r.steps) {
        mj::Value e = mj::Value::object();
        e.set("bytes", mj::Value::integer((long long)s.bytes));
        e.set("size", mj::Value::string(human_bytes((long long)s.bytes)));
        e.set("ok", mj::Value::boolean(s.ok));
        e.set("error", mj::Value::string(s.error));
        e.set("pin_time_ms", mj::Value::number(s.ms));
        arr.push_back(e);
    }
    return arr;
}

Field pin_result_field(const PinProbeResult& r, const char* source) {
    char buf[128];
    std::snprintf(buf, sizeof(buf), "largest successful step %zu bytes (%s)", r.max_ok_bytes,
                  human_bytes((long long)r.max_ok_bytes).c_str());
    Field f = Field::ok(buf, source);
    f.detail = r.stop_reason + "; memory released after each step";
    return f;
}

mj::Value pinned_section(const SectionCtx& ctx) {
    mj::Value o = mj::Value::object();
    platform::MemlockLimit ml = platform::memlock_limit();
    {
        Field ml_field = ml.ok
            ? Field::ok(ml.bytes < 0 ? "unlimited" : human_bytes(ml.bytes),
                        "API:memlock_limit")
            : Field::unavailable("API:getrlimit/VirtualLock policy", ml.note);
        if (ml.ok && !ml.note.empty()) ml_field.detail = ml.note;
        o.set("memlock_limit", ml_field);
    }
    platform::RlimitMemlock rl = platform::memlock_rlimits();
    if (rl.ok) {
        o.set("memlock_limit_soft", Field::ok(
            rl.soft_unlimited ? "unlimited" : human_bytes(rl.soft) + " (" + std::to_string(rl.soft) + " bytes)",
            "API:getrlimit(RLIMIT_MEMLOCK) soft"));
        o.set("memlock_limit_hard", Field::ok(
            rl.hard_unlimited ? "unlimited" : human_bytes(rl.hard) + " (" + std::to_string(rl.hard) + " bytes)",
            "API:getrlimit(RLIMIT_MEMLOCK) hard"));
    } else {
        o.set("memlock_limit_soft", Field::unavailable("API:getrlimit", rl.note));
        o.set("memlock_limit_hard", Field::unavailable("API:getrlimit", rl.note));
    }

    if (ctx.dry_run) {
        o.set("os_locked_max", not_measured_field("OS memory-lock probe"));
        o.set("hip_pinned_max", not_measured_field("hipHostMalloc probe"));
        o.set("hip_host_register_max", not_measured_field("hipHostRegister probe"));
        return o;
    }

    const std::vector<std::size_t> steps = pin_probe_steps();
    auto avail = []() -> long long {
        platform::MemoryStatus m = platform::memory_status();
        return m.ok ? (long long)m.available_bytes : -1;
    };

    // OS-level locking: allocate, mlock/VirtualLock, time the lock call.
    {
        auto attempt = [](std::size_t bytes, std::string& err, double& ms) -> bool {
            void* p = std::malloc(bytes);
            if (!p) { err = "malloc failed"; return false; }
            const std::uint64_t t0 = platform::now_ns();
            platform::LockResult lr = platform::lock_memory(p, bytes);
            const std::uint64_t t1 = platform::now_ns();
            ms = (double)(t1 - t0) / 1e6;
            if (!lr.ok) { err = lr.error; std::free(p); return false; }
            platform::unlock_memory(p, bytes);
            std::free(p);
            return true;
        };
        PinProbeResult r = run_pin_probe(steps, avail, attempt);
        o.set("os_locked_max", pin_result_field(r, "measurement:mlock/VirtualLock probe"));
        o.set("os_locked_steps", pin_steps_json(r));
    }

    // HIP probes need the primary GPU selected as the current device.
    const bool hip_ready = ctx.hip_loaded && ctx.hip.hipHostMalloc && ctx.hip.hipHostFree
                           && ctx.hip.hipSetDevice && ctx.hip_work_device >= 0;
    if (!hip_ready) {
        std::string why = !ctx.hip_loaded ? ctx.hip_error
            : (ctx.hip_work_device < 0 ? "primary GPU not matched to a HIP device: " + ctx.hip_work_device_note
                                       : std::string("hipHostMalloc/hipSetDevice not exported"));
        o.set("hip_pinned_max", Field::unavailable("runtime:hipHostMalloc", why));
        o.set("hip_host_register_max", Field::unavailable("runtime:hipHostRegister", why));
        return o;
    }
    ctx.hip.hipSetDevice(ctx.hip_work_device);
    {
        auto attempt = [&ctx](std::size_t bytes, std::string& err, double& ms) -> bool {
            void* p = nullptr;
            const std::uint64_t t0 = platform::now_ns();
            int rc = ctx.hip.hipHostMalloc(&p, bytes, hip::HOST_MALLOC_DEFAULT);
            const std::uint64_t t1 = platform::now_ns();
            ms = (double)(t1 - t0) / 1e6;
            if (rc != 0 || !p) { err = "hipHostMalloc: " + hip_err(ctx, rc); return false; }
            ctx.hip.hipHostFree(p);
            return true;
        };
        PinProbeResult r = run_pin_probe(steps, avail, attempt);
        o.set("hip_pinned_max", pin_result_field(r, "measurement:hipHostMalloc probe"));
        o.set("hip_pinned_steps", pin_steps_json(r));
    }
    if (!ctx.hip.hipHostRegister || !ctx.hip.hipHostUnregister) {
        o.set("hip_host_register_max", Field::unavailable("runtime:hipHostRegister",
              "hipHostRegister/hipHostUnregister not exported by the loaded library"));
    } else {
        auto attempt = [&ctx](std::size_t bytes, std::string& err, double& ms) -> bool {
            void* p = std::malloc(bytes);
            if (!p) { err = "malloc failed"; return false; }
            const std::uint64_t t0 = platform::now_ns();
            int rc = ctx.hip.hipHostRegister(p, bytes, hip::HOST_REGISTER_DEFAULT);
            const std::uint64_t t1 = platform::now_ns();
            ms = (double)(t1 - t0) / 1e6;
            if (rc != 0) { err = "hipHostRegister: " + hip_err(ctx, rc); std::free(p); return false; }
            ctx.hip.hipHostUnregister(p);
            std::free(p);
            return true;
        };
        PinProbeResult r = run_pin_probe(steps, avail, attempt);
        o.set("hip_host_register_max", pin_result_field(r, "measurement:hipHostRegister probe"));
        o.set("hip_host_register_steps", pin_steps_json(r));
    }
    return o;
}

// ---------------------------------------------------------------------------
// GPU section
// ---------------------------------------------------------------------------
std::string pci_id_text(const GpuCard& c) {
    char buf[16];
    std::snprintf(buf, sizeof(buf), "%04x:%04x", c.vendor_id, c.device_id);
    return buf;
}

std::string kfd_src(const GpuCard& c, const char* file) {
    return "file:/sys/class/kfd/kfd/topology/nodes/" + std::to_string(c.kfd.index) + "/" + file;
}

mj::Value gpu_card_entry(const GpuCard& c, bool primary) {
    mj::Value e = mj::Value::object();
    e.set("card", mj::Value::string(c.card));
    e.set("bdf", mj::Value::string(c.bdf));
    e.set("pci_id", mj::Value::string(pci_id_text(c)));
    e.set("primary", mj::Value::boolean(primary));
    e.set("vram_total_bytes", mj::Value::integer(c.vram_total));
    e.set("vram_used_bytes", mj::Value::integer(c.vram_used));
    e.set("gpu_busy_percent", mj::Value::integer(c.gpu_busy));
    e.set("display_connected", mj::Value::boolean(c.display_connected));
    e.set("gfx_target", mj::Value::string(c.gfx_target().empty() ? "unknown" : c.gfx_target()));
    e.set("identity_source", mj::Value::string(c.gfx_from_kfd() ? "KFD topology"
        : (c.have_table_identity ? "estimated: PCI id table only" : "none")));
    e.set("compute_units", mj::Value::integer(c.have_kfd ? c.kfd.cu_count() : -1));
    return e;
}

mj::Value kfd_section(const GpuCard& c) {
    mj::Value o = mj::Value::object();
    if (!c.have_kfd) {
        o.set("node", Field::unavailable("sysfs:/sys/class/kfd/kfd/topology/nodes", c.kfd_error));
        return o;
    }
    const KfdNode& k = c.kfd;
    auto num = [&](const char* key, const char* unit) {
        return Field::ok(std::to_string(k.get(key, -1)) + unit, kfd_src(c, "properties"));
    };
    o.set("node", Field::ok(std::to_string(k.index) + " (location " + k.bdf() + ")",
                            kfd_src(c, "properties")));
    o.set("name_file", k.name.empty()
        ? Field::unavailable(kfd_src(c, "name"), k.name_error)
        : Field::ok(k.name, kfd_src(c, "name")));
    o.set("gfx_target_version", num("gfx_target_version", ""));
    o.set("simd_count", num("simd_count", ""));
    o.set("simd_per_cu", num("simd_per_cu", ""));
    o.set("array_count", num("array_count", ""));
    o.set("simd_arrays_per_engine", num("simd_arrays_per_engine", ""));
    o.set("cu_per_simd_array", num("cu_per_simd_array", ""));
    o.set("wave_front_size", num("wave_front_size", ""));
    o.set("max_waves_per_simd", num("max_waves_per_simd", ""));
    o.set("lds_size_kb", num("lds_size_in_kb", " KiB"));
    o.set("max_engine_clock_mhz", num("max_engine_clk_fcompute", " MHz"));
    o.set("num_sdma_engines", num("num_sdma_engines", ""));
    o.set("num_cp_queues", num("num_cp_queues", ""));
    o.set("drm_render_minor", num("drm_render_minor", ""));
    o.set("fw_version", num("fw_version", ""));
    o.set("sdma_fw_version", num("sdma_fw_version", ""));
    return o;
}

mj::Value hip_crosscheck_section(const SectionCtx& ctx, const GpuCard& c) {
    mj::Value o = mj::Value::object();
    if (!ctx.hip_loaded) {
        o.set("status", Field::unavailable("runtime:dlopen", ctx.hip_error));
        return o;
    }
    if (ctx.hip_devices.empty()) {
        o.set("status", Field::unavailable("runtime:hipGetDeviceCount", ctx.hip_devices_error));
        return o;
    }
    o.set("devices_found", Field::ok(std::to_string(ctx.hip_devices.size()),
                                     "runtime:hipGetDeviceCount"));
    for (const HipDevice& d : ctx.hip_devices) {
        mj::Value e = mj::Value::object();
        e.set("index", mj::Value::integer(d.index));
        e.set("name", mj::Value::string(d.name_ok ? d.name : "unavailable: " + d.name_err));
        e.set("compute_units", mj::Value::string(d.cu_ok ? std::to_string(d.cu) : "unavailable: " + d.cu_err));
        e.set("pci_location", mj::Value::string(d.pci_ok ? d.bdf : "unavailable"));
        e.set("clock_rate_mhz", mj::Value::string(d.clock_ok ? std::to_string(d.clock_khz / 1000) : "unavailable"));
        e.set("is_primary", mj::Value::boolean(d.index == ctx.hip_work_device));
        o.set("device_" + std::to_string(d.index), e);
    }
    o.set("primary_match", ctx.hip_work_device >= 0
        ? Field::ok("HIP device " + std::to_string(ctx.hip_work_device), "runtime:hipDeviceGetAttribute(PCI ids)")
        : Field::unavailable("runtime:hipDeviceGetAttribute", ctx.hip_work_device_note));
    if (ctx.hip_work_device >= 0 && c.have_kfd) {
        const HipDevice& d = ctx.hip_devices[(std::size_t)ctx.hip_work_device];
        std::string verdict;
        if (d.cu_ok && c.kfd.cu_count() > 0) {
            if (d.cu == c.kfd.cu_count())
                verdict = "HIP and KFD agree on " + std::to_string(d.cu) + " compute units";
            else if (d.cu * 2 == c.kfd.cu_count())
                verdict = "HIP multiProcessorCount " + std::to_string(d.cu) + " is half of the KFD CU count "
                          + std::to_string(c.kfd.cu_count())
                          + ": consistent with HIP counting RDNA workgroup processors (2 CUs each); "
                            "the CU count of record is the KFD one";
            else
                verdict = "DISAGREE: HIP reports " + std::to_string(d.cu) + ", KFD "
                          + std::to_string(c.kfd.cu_count()) + " CUs";
        } else verdict = "compute-unit counts not both available";
        o.set("cu_agreement", Field::ok(verdict, "doctor:comparison HIP vs KFD"));
    }
    return o;
}

// Older single-device path: used where no sysfs inventory exists (Windows).
mj::Value legacy_gpu_section(const SectionCtx& ctx, const std::string& why_no_inventory) {
    mj::Value o = mj::Value::object();
    platform::GpuSysInfo sys = platform::gpu_sys_info();
    bool sys_ok = sys.ok;
    o.set("inventory", Field::unavailable("sysfs:/sys/class/drm",
        why_no_inventory + "; using the older single-GPU probe"));

    o.set("display_driven", sys_ok && sys.have_display
        ? Field::ok(sys.display_attached ? "yes" : "no", "platform:gpu_sys_info")
        : Field::unavailable("platform:gpu_sys_info",
            sys_ok ? "status not exposed" : sys.error));

    mj::Value link = mj::Value::object();
    auto link_field = [&](bool have, const std::string& v, const char* what) -> Field {
        if (!have) return Field::unavailable("platform:gpu_sys_info",
            sys_ok ? std::string(what) + " not exposed" : sys.error);
        return Field::ok(v, "platform:gpu_sys_info");
    };
    link.set("current_speed", link_field(sys.have_link_cur_speed, sys.link_cur_speed, "link speed"));
    link.set("current_width", sys.have_link_cur_width
        ? Field::ok("x" + std::to_string(sys.link_cur_width), "platform:gpu_sys_info")
        : Field::unavailable("platform:gpu_sys_info",
            sys_ok ? "link width not exposed" : sys.error));
    link.set("max_speed", link_field(sys.have_link_max_speed, sys.link_max_speed, "max link speed"));
    link.set("max_width", sys.have_link_max_width
        ? Field::ok("x" + std::to_string(sys.link_max_width), "platform:gpu_sys_info")
        : Field::unavailable("platform:gpu_sys_info",
            sys_ok ? "max link width not exposed" : sys.error));
    o.set("pcie_link", link);

    if (ctx.dry_run) {
        o.set("name", not_measured_field("GPU name (HIP)"));
        o.set("gfx_target", not_measured_field("GPU gfx target (rocminfo)"));
        o.set("compute_units", not_measured_field("GPU compute units (HIP)"));
        o.set("vram_total", not_measured_field("VRAM total (HIP)"));
        o.set("vram_free", not_measured_field("VRAM free (HIP)"));
        o.set("vram_used", not_measured_field("VRAM used (sysfs)"));
        return o;
    }
    if (ctx.hip_work_device >= 0 && ctx.hip.hipSetDevice) ctx.hip.hipSetDevice(ctx.hip_work_device);
    if (!ctx.hip_loaded) {
        o.set("name", hip_or_unavailable(ctx, "hipDeviceGetName"));
        o.set("compute_units", hip_or_unavailable(ctx, "hipDeviceGetAttribute"));
        o.set("vram_total", hip_or_unavailable(ctx, "hipMemGetInfo"));
        o.set("vram_free", hip_or_unavailable(ctx, "hipMemGetInfo"));
    } else if (ctx.hip_devices.empty()) {
        Field bad = Field::unavailable("runtime:hipGetDeviceCount", ctx.hip_devices_error);
        o.set("name", bad);
        o.set("compute_units", bad);
        o.set("vram_total", bad);
        o.set("vram_free", bad);
    } else {
        const HipDevice& d = ctx.hip_devices[0];
        o.set("name", d.name_ok ? Field::ok(d.name, "runtime:hipDeviceGetName")
                                : Field::unavailable("runtime:hipDeviceGetName", d.name_err));
        o.set("compute_units", d.cu_ok
            ? Field::ok(std::to_string(d.cu), "runtime:hipDeviceGetAttribute(MULTIPROCESSOR_COUNT)")
            : Field::unavailable("runtime:hipDeviceGetAttribute", d.cu_err));
        std::size_t free_b = 0, total_b = 0;
        if (ctx.hip.hipMemGetInfo && ctx.hip.hipMemGetInfo(&free_b, &total_b) == 0) {
            o.set("vram_total", Field::ok(human_bytes((long long)total_b), "runtime:hipMemGetInfo"));
            o.set("vram_free", Field::ok(human_bytes((long long)free_b), "runtime:hipMemGetInfo"));
        } else {
            o.set("vram_total", hip_or_unavailable(ctx, "hipMemGetInfo"));
            o.set("vram_free", hip_or_unavailable(ctx, "hipMemGetInfo"));
        }
    }
    // gfx target: rocminfo; hipDeviceProp_t is intentionally never read.
    platform::CommandResult r = platform::run_command("rocminfo", {});
    if (ctx.raw) ctx.raw->save("rocminfo.txt", r.output);
    std::string gfx_err;
    RocmInfo info;
    if (r.ok) info = parse_rocminfo(r.output);
    if (r.ok && info.ok && !info.gpu_agents.empty()) {
        o.set("gfx_target", Field::ok(info.gpu_agents[0].gfx + (info.gpu_agents[0].marketing_name.empty()
            ? "" : " (" + info.gpu_agents[0].marketing_name + ")"), "command:rocminfo"));
    } else {
        o.set("gfx_target", Field::unavailable("command:rocminfo",
            (r.ok ? std::string("rocminfo reported no GPU agent") : "rocminfo unavailable: " + r.error)
            + "; hipDeviceProp_t intentionally not read"));
    }
    o.set("vram_used", sys_ok && sys.have_vram_used
        ? Field::ok(human_bytes(sys.vram_used_bytes), "platform:gpu_sys_info")
        : Field::unavailable("platform:gpu_sys_info", sys_ok ? "not exposed" : sys.error));
    return o;
}

mj::Value gpu_section(const SectionCtx& ctx) {
    const GpuCard* pc = ctx.primary();
    if (!pc) {
        return legacy_gpu_section(ctx, ctx.inventory.ok
            ? "primary GPU selection failed: " + ctx.selection.error : ctx.inventory.error);
    }
    const GpuCard& c = *pc;
    mj::Value o = mj::Value::object();

    // Which GPU, and why.
    o.set("primary_gpu", Field::ok(c.card + " (" + c.bdf + ", PCI " + pci_id_text(c) + ")",
                                   "sysfs:/sys/class/drm", ctx.selection.how));
    mj::Value all = mj::Value::array();
    for (std::size_t i = 0; i < ctx.inventory.cards.size(); ++i)
        all.push_back(gpu_card_entry(ctx.inventory.cards[i], i == ctx.selection.index));
    o.set("all_gpus", all);

    // Identity: KFD first ("ok"), the PCI-id table only as "estimated".
    const HipDevice* hd = (ctx.hip_work_device >= 0 && (std::size_t)ctx.hip_work_device < ctx.hip_devices.size())
        ? &ctx.hip_devices[(std::size_t)ctx.hip_work_device] : nullptr;
    if (hd && hd->name_ok)
        o.set("name", Field::ok(hd->name, "runtime:hipDeviceGetName"));
    else if (c.have_table_identity)
        o.set("name", Field::estimated(c.table_name, "table:PCI id " + pci_id_text(c),
              "identified from the PCI id only (no HIP name; the KFD 'name' file is an ASIC "
              "label, not a marketing name); 1002:747e is shared by the RX 7700 XT and RX 7800 XT"));
    else
        o.set("name", Field::unavailable("sysfs/KFD/HIP", "no HIP name and PCI id "
              + pci_id_text(c) + " is not in the table"));

    if (c.gfx_from_kfd())
        o.set("gfx_target", Field::ok(c.kfd.gfx_name(), kfd_src(c, "properties"),
              "gfx_target_version=" + std::to_string(c.kfd.get("gfx_target_version"))));
    else if (c.have_table_identity)
        o.set("gfx_target", Field::estimated(c.table_gfx, "table:PCI id " + pci_id_text(c),
              "KFD identity unavailable (" + c.kfd_error + "); gfx target inferred from the PCI id only"));
    else
        o.set("gfx_target", Field::unavailable("sysfs:KFD", c.kfd_error));

    if (c.have_kfd && c.kfd.cu_count() > 0)
        o.set("compute_units", Field::ok(std::to_string(c.kfd.cu_count()), kfd_src(c, "properties"),
              "simd_count " + std::to_string(c.kfd.get("simd_count")) + " / simd_per_cu "
              + std::to_string(c.kfd.get("simd_per_cu"))));
    else
        o.set("compute_units", Field::unavailable("sysfs:KFD",
              c.have_kfd ? "simd_count/simd_per_cu missing in the KFD properties" : c.kfd_error));
    o.set("kfd", kfd_section(c));
    o.set("hip_crosscheck", hip_crosscheck_section(ctx, c));

    // Memory.
    const std::string vsrc = "file:" + c.device_dir + "/";
    o.set("vram_total", c.vram_total >= 0
        ? Field::ok(human_bytes(c.vram_total), vsrc + "mem_info_vram_total", std::to_string(c.vram_total) + " bytes")
        : Field::unavailable(vsrc + "mem_info_vram_total", "not exposed"));
    o.set("vram_used", c.vram_used >= 0
        ? Field::ok(human_bytes(c.vram_used), vsrc + "mem_info_vram_used", std::to_string(c.vram_used) + " bytes at profile time")
        : Field::unavailable(vsrc + "mem_info_vram_used", "not exposed"));
    if (ctx.dry_run) {
        o.set("vram_free", not_measured_field("VRAM free (hipMemGetInfo)"));
    } else if (!ctx.hip_loaded || !ctx.hip.hipMemGetInfo || ctx.hip_work_device < 0) {
        o.set("vram_free", Field::unavailable("runtime:hipMemGetInfo",
              ctx.hip_loaded ? "primary GPU not matched to a HIP device: " + ctx.hip_work_device_note
                             : ctx.hip_error));
    } else {
        std::size_t free_b = 0, total_b = 0;
        int rc = ctx.hip.hipMemGetInfo(&free_b, &total_b);
        o.set("vram_free", rc == 0
            ? Field::ok(human_bytes((long long)free_b), "runtime:hipMemGetInfo",
                        "HIP total " + human_bytes((long long)total_b))
            : Field::unavailable("runtime:hipMemGetInfo", hip_err(ctx, rc)));
    }

    // Display.
    {
        std::string conn;
        for (const std::string& s : c.connected_connectors) conn += (conn.empty() ? "" : ", ") + s;
        o.set("display_driven", c.have_display_info
            ? Field::ok(c.display_connected ? "yes" : "no", "file:/sys/class/drm/" + c.card + "-*/status",
                        c.display_connected ? "connected: " + conn
                            : "no connector of this card reads 'connected' (a monitor that is asleep or off "
                              "can read disconnected; the 0.2 capture saw DP-1/DP-2 connected)")
            : Field::unavailable("file:/sys/class/drm/" + c.card + "-*/status", "no connector status files"));
    }

    // PCIe: the GPU's own link, the whole parent chain, and the slot link.
    mj::Value link = mj::Value::object();
    if (!c.chain.empty()) {
        const PciHop& self = c.chain.back();
        const std::string src = "file:" + c.resolved_path + "/current_link_*";
        auto lf = [&](bool have, const std::string& v, const char* what) {
            return have ? Field::ok(v, src) : Field::unavailable(src, std::string(what) + " not exposed");
        };
        link.set("current_speed", lf(!self.cur_speed.empty(), self.cur_speed, "current_link_speed"));
        link.set("current_width", lf(self.cur_width > 0, "x" + std::to_string(self.cur_width), "current_link_width"));
        link.set("max_speed", lf(!self.max_speed.empty(), self.max_speed, "max_link_speed"));
        link.set("max_width", lf(self.max_width > 0, "x" + std::to_string(self.max_width), "max_link_width"));
        link.set("note", Field::ok("this is the GPU device's own link to its immediate upstream port",
              "doctor", c.chain.size() > 2
                  ? "the GPU sits behind a PCIe switch, so this can be the switch-internal link, not the slot link"
                  : "no switch between the GPU and the root port"));
    } else {
        Field bad = Field::unavailable("sysfs:" + c.device_dir, "PCI path unresolved: " + (c.notes.empty() ? std::string("unknown") : c.notes.front()));
        for (const char* k : {"current_speed", "current_width", "max_speed", "max_width"}) link.set(k, bad);
    }
    o.set("pcie_link", link);
    mj::Value chain = mj::Value::array();
    for (std::size_t i = 0; i < c.chain.size(); ++i)
        chain.push_back(hop_to_json(c.chain[i], (int)i == c.slot_hop));
    o.set("pcie_chain", chain);
    if (c.slot_hop >= 0) {
        const PciHop& root = c.chain.front();
        const PciHop& h = c.chain[(std::size_t)c.slot_hop];
        Field f = h.have_cur
            ? Field::ok(pcie_text(h.cur_speed, h.cur_width)
                        + (h.have_max ? " (max " + pcie_text(h.max_speed, h.max_width) + ")" : std::string()),
                        "file:" + c.resolved_path)
            : Field::unavailable("file:" + c.resolved_path, "slot link speed/width not exposed on " + h.bdf);
        f.detail = "upstream slot link = link between root port " + root.bdf + " and " + h.bdf
                   + " (" + h.role + "); full chain: ";
        for (std::size_t i = 0; i < c.chain.size(); ++i)
            f.detail += (i ? " -> " : "") + describe_hop(c.chain[i]);
        o.set("pcie_upstream_slot_link", f);
    } else {
        o.set("pcie_upstream_slot_link", Field::unavailable("sysfs:" + c.device_dir,
              c.chain.empty() ? "PCI path unresolved" : "GPU sits directly on the root complex; no slot link"));
    }
    return o;
}

// ---------------------------------------------------------------------------
// Host <-> GPU transfers (task 0.2d item 8). Requires device allocation and copies.
// ---------------------------------------------------------------------------
struct XferResult {
    std::string mem, dir;
    std::size_t bytes = 0;
    bool ok = false;
    std::string error;
    Summary us, gbps;
};

mj::Value host_gpu_bandwidth_section(const SectionCtx& ctx) {
    mj::Value o = mj::Value::object();
    static const char* const kCompat[] = {"h2d_expert", "d2h_expert", "h2d_large", "d2h_large",
                                          "h2d_expert_latency", "d2h_expert_latency"};
    if (ctx.dry_run) {
        for (const char* k : kCompat) o.set(k, not_measured_field("host-to-GPU bandwidth (HIP)"));
        o.set("results", not_measured_field("host<->GPU size sweep"));
        o.set("runs_per_measurement", mj::Value::integer(0));
        return o;
    }
    auto unavailable_all = [&](const Field& bad) {
        for (const char* k : kCompat) o.set(k, bad);
        o.set("results", bad);
        o.set("runs_per_measurement", mj::Value::integer(0));
        return o;
    };
    const HipFunctions& h = ctx.hip;
    if (!ctx.hip_loaded || !h.hipMalloc || !h.hipFree || !h.hipHostMalloc || !h.hipHostFree
        || !h.hipMemcpyAsync || !h.hipStreamCreate || !h.hipStreamSynchronize
        || !h.hipStreamDestroy || !h.hipEventCreate || !h.hipEventRecord
        || !h.hipEventSynchronize || !h.hipEventElapsedTime || !h.hipEventDestroy
        || !h.hipSetDevice)
        return unavailable_all(hip_or_unavailable(ctx, "async copy path (hipMemcpyAsync/events)"));
    if (ctx.hip_work_device < 0)
        return unavailable_all(Field::unavailable("runtime:hipSetDevice",
            "primary GPU not matched to a HIP device: " + ctx.hip_work_device_note));
    h.hipSetDevice(ctx.hip_work_device);

    const std::vector<std::size_t> sizes = transfer_sizes();
    const std::size_t max_size = sizes.back();
    void* dev = nullptr;
    if (h.hipMalloc(&dev, max_size) != 0 || !dev)
        return unavailable_all(Field::unavailable("runtime:hipMalloc",
            "device allocation of " + std::to_string(max_size) + " bytes failed"));
    void* pinned = nullptr;
    const bool pinned_ok = h.hipHostMalloc(&pinned, max_size, hip::HOST_MALLOC_DEFAULT) == 0 && pinned;
    void* pageable = std::malloc(max_size);
    if (pinned_ok) std::memset(pinned, 3, max_size);
    if (pageable) std::memset(pageable, 5, max_size);
    void* stream = nullptr;
    void* e0 = nullptr;
    void* e1 = nullptr;
    const bool res_ok = h.hipStreamCreate(&stream) == 0 && stream
                        && h.hipEventCreate(&e0) == 0 && h.hipEventCreate(&e1) == 0;
    std::vector<XferResult> results;
    if (res_ok) {
        for (int mem = 0; mem < 2; ++mem) {
            void* host = mem == 0 ? pinned : pageable;
            for (int dir = 0; dir < 2; ++dir) {          // 0 = H2D, 1 = D2H
                for (std::size_t sz : sizes) {
                    XferResult r;
                    r.mem = mem == 0 ? "pinned" : "pageable";
                    r.dir = dir == 0 ? "h2d" : "d2h";
                    r.bytes = sz;
                    if (!host) {
                        r.error = std::string(r.mem) + " host buffer allocation failed";
                        results.push_back(r);
                        continue;
                    }
                    std::vector<double> us;
                    bool bad = false;
                    for (int i = 0; i < kTransferWarmups + kTransferRuns && !bad; ++i) {
                        int rc = h.hipEventRecord(e0, stream);
                        if (rc == 0)
                            rc = h.hipMemcpyAsync(dir == 0 ? dev : host, dir == 0 ? host : dev, sz,
                                                  dir == 0 ? hip::MEMCOPY_HOST_TO_DEVICE
                                                           : hip::MEMCOPY_DEVICE_TO_HOST, stream);
                        if (rc == 0) rc = h.hipEventRecord(e1, stream);
                        if (rc == 0) rc = h.hipEventSynchronize(e1);
                        float ms = 0;
                        if (rc == 0) rc = h.hipEventElapsedTime(&ms, e0, e1);
                        if (rc != 0) {
                            r.error = hip_err(ctx, rc);
                            bad = true;
                            break;
                        }
                        if (i >= kTransferWarmups) us.push_back((double)ms * 1000.0);
                    }
                    if (!bad) {
                        r.ok = true;
                        r.us = summarize(us);
                        std::vector<double> g;
                        for (double u : us) g.push_back(gbps_from_us(sz, u));
                        r.gbps = summarize(g);
                    }
                    results.push_back(r);
                }
            }
        }
    }
    if (e0) h.hipEventDestroy(e0);
    if (e1) h.hipEventDestroy(e1);
    if (stream) h.hipStreamDestroy(stream);
    if (pinned_ok) h.hipHostFree(pinned);
    std::free(pageable);
    h.hipFree(dev);
    if (!res_ok)
        return unavailable_all(Field::unavailable("runtime:hipStreamCreate/hipEventCreate",
                                                  "stream or event creation failed"));

    mj::Value arr = mj::Value::array();
    for (const XferResult& r : results) {
        mj::Value e = mj::Value::object();
        e.set("memory", mj::Value::string(r.mem));
        e.set("direction", mj::Value::string(r.dir));
        e.set("bytes", mj::Value::integer((long long)r.bytes));
        if (!r.ok) {
            e.set("error", mj::Value::string("unavailable: " + r.error));
        } else {
            set_stats(e, "time_us_", r.us);
            set_stats(e, "gbps_", r.gbps);   // decimal GB/s
        }
        arr.push_back(e);
    }
    o.set("results", arr);
    o.set("runs_per_measurement", mj::Value::integer(kTransferRuns));
    o.set("warmups_per_measurement", mj::Value::integer(kTransferWarmups));
    o.set("method", Field::ok("hipMemcpyAsync on a non-default stream, timed with hipEvents",
                              "doctor", "pinned = hipHostMalloc, pageable = malloc; GB/s = 1e9 bytes/s"));
    // Compatibility keys: pinned results.
    auto find = [&](const char* dir, std::size_t bytes) -> const XferResult* {
        for (const XferResult& r : results)
            if (r.mem == "pinned" && r.dir == dir && r.bytes == bytes) return &r;
        return nullptr;
    };
    auto bw = [&](const char* dir, std::size_t bytes) -> Field {
        const XferResult* r = find(dir, bytes);
        if (!r || !r->ok) return Field::unavailable("measurement:hipMemcpyAsync",
            r ? r->error : std::string("no result"));
        return Field::ok(fmt("%.2f GB/s", r->gbps.median) + " (p50 of " + std::to_string(r->gbps.n) + " runs, pinned)",
                         "measurement:hipMemcpyAsync " + std::to_string(bytes) + " bytes");
    };
    auto lat = [&](const char* dir) -> Field {
        const XferResult* r = find(dir, 4096);
        if (!r || !r->ok) return Field::unavailable("measurement:hipMemcpyAsync",
            r ? r->error : std::string("no result"));
        return Field::ok(fmt("%.1f us", r->us.median) + " (p50 of " + std::to_string(r->us.n) + " runs, 4 KiB, pinned)",
                         "measurement:hip events");
    };
    o.set("h2d_expert", bw("h2d", kExpertBytes));
    o.set("d2h_expert", bw("d2h", kExpertBytes));
    o.set("h2d_large", bw("h2d", 256 * kMiB));
    o.set("d2h_large", bw("d2h", 256 * kMiB));
    o.set("h2d_expert_latency", lat("h2d"));
    o.set("d2h_expert_latency", lat("d2h"));
    return o;
}

// ---------------------------------------------------------------------------
// NVMe section (task 0.2c bug 3, bug 5 and item 10)
// ---------------------------------------------------------------------------
// Deterministic, incompressible fill (splitmix64): every 8 bytes differ, so
// btrfs/zstd or a drive-side compressor cannot shrink the data.
void fill_random(void* buf, std::size_t bytes, std::uint64_t& state) {
    std::uint64_t* p = static_cast<std::uint64_t*>(buf);
    const std::size_t words = bytes / 8;
    for (std::size_t i = 0; i < words; ++i) {
        state += 0x9E3779B97F4A7C15ull;
        std::uint64_t z = state;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        p[i] = z ^ (z >> 31);
    }
}

// Deterministic PRNG for random I/O offsets (no OS randomness needed).
struct Lcg {
    unsigned long long state = 0x9E3779B97F4A7C15ull;
    unsigned long long next() {
        state = state * 6364136223846793005ull + 1442695040888963407ull;
        return state >> 17;
    }
};

void set_io_fields(mj::Value& o, const Field& f) {
    for (const char* k : {"sequential_read", "random_4k_p50", "random_4k_p99",
                          "random_expert_p50", "random_expert_p99",
                          "page_cache_bypassed", "plausibility"})
        o.set(k, f);
}

mj::Value nvme_section(const SectionCtx& ctx, const DoctorConfig& config) {
    mj::Value o = mj::Value::object();
    const bool policy = platform::fs_policy_supported();
    std::string target_dir = ctx.opts->scratch_dir;
    if (target_dir.empty() && !policy) target_dir = platform::temp_dir(); // Windows keeps the old default

    ScratchInspection si;
    StorageDevice dev;
    bool have_dev = false;
    std::string dev_note;
    if (policy) {
        if (!target_dir.empty()) {
            inspect_scratch(target_dir, si);
            if (si.inspected && si.mount) {
                dev = resolve_storage_device(platform::system_fs(), *si.mount);
                have_dev = dev.ok;
            } else if (si.inspected) {
                dev.error = "no mountinfo entry covers " + si.fi.real_path
                            + (si.mounts_error.empty() ? std::string() : " (" + si.mounts_error + ")");
            } else {
                dev.error = "scratch directory not inspectable: " + si.error;
            }
        } else {
            dev = resolve_first_nvme(platform::system_fs());
            have_dev = dev.ok;
            dev_note = "no --scratch-dir given: this is the first NVMe controller under /sys/class/nvme, "
                       "not a device verified to back a scratch directory";
        }
    }

    if (policy) {
        // Identity: model, link, chain (PCI device behind the NVMe controller).
        if (have_dev) {
            const std::string src = "file:" + dev.pci_path;
            o.set("model", dev.model.empty()
                ? Field::unavailable(src, "model file absent or empty")
                : Field::ok(dev.model, src, dev_note));
            const PciHop& ep = dev.chain.back();
            Field link = ep.have_cur
                ? Field::ok(pcie_text(ep.cur_speed, ep.cur_width)
                            + (ep.have_max ? " (max " + pcie_text(ep.max_speed, ep.max_width) + ")" : std::string()),
                            "file:" + dev.pci_path + "/current_link_*", "PCI device " + ep.bdf)
                : Field::unavailable("file:" + dev.pci_path, "link speed/width not exposed on " + ep.bdf);
            o.set("pcie_link_speed", link);
            mj::Value chain = mj::Value::array();
            for (const PciHop& h : dev.chain) chain.push_back(hop_to_json(h, false));
            o.set("pcie_chain", chain);
            o.set("backing_device", Field::ok(dev.source.empty() ? dev.block_name : dev.source,
                  "file:/proc/self/mountinfo", "disk " + dev.disk_name + ", PCI " + ep.bdf));
        } else {
            Field bad = Field::unavailable("sysfs:/sys/class/block", dev.error);
            o.set("model", bad);
            o.set("pcie_link_speed", bad);
            o.set("backing_device", bad);
        }
        // Filesystem and mount options.
        if (si.inspected) {
            std::string d = "mount point " + (si.mount ? si.mount->mount_point : std::string("unknown"))
                + "; mount options " + (si.mount ? si.mount->options : std::string("unknown"))
                + "; super options " + (si.mount ? si.mount->super_options : std::string("unknown"));
            if (!si.mounts_error.empty()) d += "; " + si.mounts_error;
            o.set("filesystem", Field::ok(si.decision.fs_name, "syscall:statfs + file:/proc/self/mountinfo", d));
            o.set("mount_options", si.mount
                ? Field::ok(si.mount->options + " | " + si.mount->super_options, "file:/proc/self/mountinfo")
                : Field::unavailable("file:/proc/self/mountinfo", "no mount entry covers the scratch path"));
            o.set("scratch_policy", si.decision.allowed
                ? Field::ok("allowed: " + si.decision.reason, "doctor:scratch policy")
                : Field::unavailable("doctor:scratch policy", si.decision.reason));
            if (!si.fi.path_existed)
                o.set("scratch_dir_note", Field::ok("does not exist yet; judged by existing ancestor "
                      + si.fi.checked_path, "doctor"));
        } else if (!target_dir.empty()) {
            o.set("filesystem", Field::unavailable("syscall:statfs", si.error));
        } else {
            o.set("filesystem", Field::not_measured("doctor", "not measured: no --scratch-dir given"));
        }
    } else {
        // Older per-platform identity probe (Windows).
        platform::StorageInfo st = platform::storage_info(target_dir);
        if (!st.raw_capture_name.empty() && ctx.raw)
            ctx.raw->save(st.raw_capture_name, st.raw_capture_text);
        o.set("model", st.ok ? Field::ok(st.model, st.source)
                             : Field::unavailable("platform:storage_info", st.error));
        o.set("pcie_link_speed", st.have_link_speed
            ? Field::ok(st.link_speed, st.source)
            : Field::unavailable(st.source.empty() ? "platform:storage_info" : st.source,
                  st.ok ? "PCIe link speed not exposed to user-mode probes" : st.error));
        o.set("filesystem", Field::unavailable("doctor", "scratch filesystem policy is not implemented on this platform"));
    }
    if (!target_dir.empty()) {
        // A directory that does not exist yet is measured on its existing ancestor.
        const bool use_anc = si.inspected && !si.fi.path_existed;
        platform::DiskFree df = platform::disk_free_bytes(use_anc ? si.fi.checked_path : target_dir);
        o.set("free_space", df.ok
            ? Field::ok(human_bytes((long long)df.bytes), "platform:disk_free_bytes",
                        use_anc ? "of the existing ancestor " + si.fi.checked_path : std::string())
            : Field::unavailable("platform:disk_free_bytes", df.error));
        o.set("target_path", Field::ok(target_dir, "doctor:--scratch-dir"));
    } else {
        o.set("free_space", Field::not_measured("doctor", "not measured: no --scratch-dir given"));
        o.set("target_path", Field::not_measured("doctor", "not measured: no --scratch-dir given"));
    }

    if (ctx.dry_run) {
        set_io_fields(o, not_measured_field("NVMe I/O"));
        o.set("test_file_mb", not_measured_field("NVMe test file"));
        return o;
    }
    if (ctx.opts->skip_io) {
        set_io_fields(o, Field::not_measured("doctor", "not measured: --skip-io"));
        o.set("test_file_mb", Field::not_measured("doctor", "not measured: --skip-io"));
        return o;
    }
    if (target_dir.empty()) {
        set_io_fields(o, Field::unavailable("doctor:configuration",
            "--scratch-dir is required for the I/O test (or pass --skip-io)"));
        return o;
    }
    if (policy && !si.inspected) {
        set_io_fields(o, Field::unavailable("measurement:direct I/O",
            "scratch directory not inspectable: " + si.error));
        return o;
    }
    if (policy && !si.decision.allowed) {
        set_io_fields(o, Field::unavailable("doctor:scratch policy",
            "scratch directory refused: " + si.decision.reason));
        return o;
    }

    long want_mb = ctx.opts->scratch_size_mb > 0 ? ctx.opts->scratch_size_mb
                                                 : config.default_scratch_size_mb;
    long cap_mb = 4096; // hard cap from the task specification
    if (config.ok && config.max_scratch_size_mb > 0 && config.max_scratch_size_mb < cap_mb)
        cap_mb = config.max_scratch_size_mb;
    if (want_mb <= 0) {
        set_io_fields(o, Field::unavailable("doctor:configuration",
            "no scratch size configured: pass --scratch-size-mb or fix config/doctor.json"));
        o.set("test_file_mb", Field::unavailable("doctor:configuration",
            "no scratch size configured"));
        return o;
    }
    long test_mb = want_mb < cap_mb ? want_mb : cap_mb;
    o.set("test_file_mb", Field::ok(std::to_string(test_mb), "doctor:scratch plan"));

    std::string err;
    std::string path = target_dir + "/maavo_doctor_io_test.bin";
    if (!platform::make_directories(target_dir)) {
        set_io_fields(o, Field::unavailable("measurement:direct I/O",
            "cannot create scratch directory: " + target_dir));
        return o;
    }
    // O_DIRECT or nothing: if the unbuffered open fails the measurement is
    // reported unavailable with the reason. There is no buffered fallback.
    platform::DirectIoFile wf;
    if (!platform::direct_open_write(path, wf, err)) {
        set_io_fields(o, Field::unavailable("measurement:direct I/O",
            "O_DIRECT/unbuffered open failed, no buffered fallback is used: " + err));
        return o;
    }
    const std::size_t fill_chunk = 1024 * 1024;
    void* wbuf = platform::aligned_alloc(fill_chunk);
    bool io_failed = false;
    if (!wbuf) {
        platform::direct_close(wf);
        std::string del_err;
        platform::delete_file(path, del_err);
        set_io_fields(o, Field::unavailable("measurement:aligned allocation",
            "aligned buffer for fill failed"));
        return o;
    }
    std::uint64_t rng_state = 0x243F6A8885A308D3ull;
    for (long i = 0; i < test_mb && !io_failed; ++i) {
        fill_random(wbuf, fill_chunk, rng_state);   // fresh incompressible data per chunk
        if (!platform::direct_write(wf, wbuf, fill_chunk, err)) {
            io_failed = true;
            set_io_fields(o, Field::unavailable("measurement:direct I/O",
                "writing test file failed at chunk " + std::to_string(i) + ": " + err));
        }
    }
    platform::direct_flush(wf, err);
    platform::direct_close(wf);
    platform::aligned_free(wbuf);
    if (io_failed) {
        std::string del_err;
        platform::delete_file(path, del_err);
        return o;
    }

    platform::DirectIoFile rf;
    if (!platform::direct_open_read(path, rf, err)) {
        std::string del_err;
        platform::delete_file(path, del_err);
        set_io_fields(o, Field::unavailable("measurement:direct I/O",
            "O_DIRECT/unbuffered open for reading failed, no buffered fallback is used: " + err));
        return o;
    }

    const std::size_t total = (std::size_t)test_mb * 1024 * 1024;
    const std::size_t align = platform::kDirectIoAlignment;

    // Sequential read: whole file in 4 MiB aligned chunks, 3 passes.
    bool have_seq = false;
    double seq_bps = 0.0;
    {
        const std::size_t seq_chunk = 4 * 1024 * 1024;
        void* rbuf = platform::aligned_alloc(seq_chunk);
        Field seq_field;
        if (!rbuf) {
            seq_field = Field::unavailable("measurement:aligned allocation",
                "aligned buffer for sequential read failed");
        } else {
            std::vector<double> mbps;
            bool ok = true;
            for (int pass = 0; pass < 3 && ok; ++pass) {
                const std::uint64_t t0 = platform::now_ns();
                std::size_t pos = 0;
                while (pos < total) {
                    std::size_t want = total - pos;
                    if (want > seq_chunk) want = seq_chunk;
                    want &= ~(align - 1);
                    std::size_t got = 0;
                    if (!platform::direct_seek(rf, pos, err)
                        || !platform::direct_read(rf, rbuf, want, got, err)
                        || got != want) { ok = false; break; }
                    pos += got;
                }
                const std::uint64_t t1 = platform::now_ns();
                if (ok) {
                    const double sec = (double)(t1 - t0) / 1e9;
                    if (sec > 0) mbps.push_back((double)pos / sec / 1e6);
                }
            }
            platform::aligned_free(rbuf);
            if (!ok) {
                seq_field = Field::unavailable("measurement:direct I/O",
                    "sequential read failed: " + err);
            } else if (mbps.empty()) {
                seq_field = Field::unavailable("measurement", "sequential read timing failed");
            } else {
                const Summary s = summarize(mbps);
                have_seq = true;
                seq_bps = s.median * 1e6;
                seq_field = Field::ok(format_summary(s, "MB/s (1e6 bytes/s)", 0)
                    + ", " + std::to_string(test_mb) + " MiB file, 4 MiB reads, queue depth 1",
                    "measurement:unbuffered sequential read");
            }
        }
        o.set("sequential_read", seq_field);
    }

    // Random reads: LCG offsets, QD1.
    bool have_p50 = false;
    double p50_4k = 0.0;
    auto random_reads = [&](std::size_t req_bytes, int runs, const char* label,
                            const char* key_p50, const char* key_p99, bool is_4k) {
        std::size_t bytes = req_bytes & ~(align - 1);
        if (bytes == 0 || total < bytes + align) {
            Field bad = Field::unavailable("measurement",
                std::string(label) + ": test file smaller than requested transfer");
            o.set(key_p50, bad);
            o.set(key_p99, bad);
            return;
        }
        void* rbuf = platform::aligned_alloc(bytes);
        if (!rbuf) {
            Field bad = Field::unavailable("measurement:aligned allocation",
                std::string(label) + ": aligned buffer failed");
            o.set(key_p50, bad);
            o.set(key_p99, bad);
            return;
        }
        std::size_t max_offset_blocks = (total - bytes) / align;
        Lcg rng;
        std::vector<double> us;
        bool ok = true;
        for (int i = 0; i < runs && ok; ++i) {
            std::size_t off = (std::size_t)(rng.next() % (max_offset_blocks + 1)) * align;
            std::uint64_t t0 = platform::now_ns();
            std::size_t got = 0;
            if (!platform::direct_seek(rf, off, err)
                || !platform::direct_read(rf, rbuf, bytes, got, err)
                || got != bytes) { ok = false; break; }
            std::uint64_t t1 = platform::now_ns();
            us.push_back((double)(t1 - t0) / 1000.0);
        }
        platform::aligned_free(rbuf);
        if (!ok || us.empty()) {
            Field bad = Field::unavailable("measurement:direct I/O",
                std::string(label) + " failed: " + (ok ? std::string("no valid runs") : err));
            o.set(key_p50, bad);
            o.set(key_p99, bad);
            return;
        }
        const Summary s = summarize(us);
        const std::string src = std::string("measurement:unbuffered random ") + label;
        const std::string tail = " (" + std::to_string(s.n) + " runs, " + std::to_string(bytes)
                                 + " bytes, QD1; all stats: " + format_summary(s, "us", 1) + ")";
        o.set(key_p50, Field::ok(fmt("%.1f us p50", s.median) + tail, src));
        o.set(key_p99, Field::ok(fmt("%.1f us p99", s.p99) + tail, src));
        if (is_4k) { have_p50 = true; p50_4k = s.median; }
    };
    random_reads(4096, 512, "4 KiB", "random_4k_p50", "random_4k_p99", true);
    // The expert size is not a multiple of 4 KiB; unbuffered I/O rounds the
    // transfer down to the alignment boundary (the byte count is in the value).
    random_reads(kExpertBytes, 64, "expert 1.7 MB", "random_expert_p50", "random_expert_p99", false);

    o.set("page_cache_bypassed", Field::ok(
        "yes: unbuffered I/O (O_DIRECT / FILE_FLAG_NO_BUFFERING), random incompressible data",
        "platform:direct I/O"));

    // Plausibility (item 10): link limit and latency floor.
    {
        double gts = 0.0;
        long width = 0;
        std::string link_note;
        if (have_dev && dev.chain.back().have_cur) {
            gts = dev.chain.back().cur_gts;
            width = dev.chain.back().cur_width;
        } else if (have_dev && dev.chain.back().have_max) {
            gts = dev.chain.back().max_gts;
            width = dev.chain.back().max_width;
            link_note = " (current link unreadable; the max link was used)";
        }
        const NvmePlausibility pl = assess_nvme_plausibility(have_seq, seq_bps, have_p50, p50_4k, gts, width);
        Field f = Field::ok(pl.summary() + link_note, "doctor:plausibility check");
        o.set("plausibility", f);
    }

    platform::direct_close(rf);   // close before deleting (Windows sharing rules)
    std::string del_err;
    if (!platform::delete_file(path, del_err))
        o.set("cleanup_warning", Field::estimated(
            "test file left behind: " + path, "platform:delete_file", del_err));
    return o;
}

// ---------------------------------------------------------------------------
// Power and clocks (task 0.2c bug 5)
// ---------------------------------------------------------------------------
std::string levels_text(const std::vector<DpmLevel>& lv) {
    std::string s;
    for (const DpmLevel& l : lv) {
        if (!s.empty()) s += ", ";
        s += l.index + ": " + std::to_string(l.mhz) + " MHz" + (l.active ? " *" : "");
    }
    return s;
}

std::string active_level_text(const std::vector<DpmLevel>& lv) {
    for (const DpmLevel& l : lv)
        if (l.active) return std::to_string(l.mhz) + " MHz";
    return std::string();
}

mj::Value power_clocks_section(const SectionCtx& ctx) {
    mj::Value o = mj::Value::object();
    const GpuCard* pc = ctx.primary();
    if (!pc) {
        // Older single-GPU probe (Windows or no amdgpu sysfs).
        platform::GpuSysInfo sys = platform::gpu_sys_info();
        std::string why = sys.ok ? "not exposed by the OS/driver" : sys.error;
        std::string src = "platform:gpu_sys_info";
        o.set("gpu_power_limit_w", sys.ok && sys.have_power_cap
            ? Field::ok(human_watts(sys.power_cap_watts), src) : Field::unavailable(src, why));
        o.set("gpu_core_clock", sys.ok && sys.have_sclk
            ? Field::ok(trim_copy(sys.sclk), src) : Field::unavailable(src, why));
        o.set("gpu_memory_clock", sys.ok && sys.have_mem_clock
            ? Field::ok(trim_copy(sys.mem_clock), src) : Field::unavailable(src, why));
        o.set("power_management_level", sys.ok && sys.have_power_management
            ? Field::ok(trim_copy(sys.power_management), src) : Field::unavailable(src, why));
        return o;
    }
    const GpuCard& c = *pc;
    const std::string dsrc = "file:" + c.device_dir + "/";
    const HwmonInfo& h = c.hwmon;
    const std::string hsrc = "file:" + h.dir + "/";
    const std::string hwhy = h.found ? "not exposed" : h.error;
    o.set("gpu", Field::ok(c.card + " (" + c.bdf + ")", "sysfs", "primary GPU: " + ctx.selection.how));
    o.set("gpu_power_limit_w", h.have_cap
        ? Field::ok(human_watts(h.cap_w), hsrc + "power1_cap") : Field::unavailable(hsrc + "power1_cap", hwhy));
    o.set("gpu_power_cap_max_w", h.have_cap_max
        ? Field::ok(human_watts(h.cap_max_w), hsrc + "power1_cap_max") : Field::unavailable(hsrc + "power1_cap_max", hwhy));
    o.set("gpu_power_cap_default_w", h.have_cap_default
        ? Field::ok(human_watts(h.cap_default_w), hsrc + "power1_cap_default") : Field::unavailable(hsrc + "power1_cap_default", hwhy));
    o.set("gpu_power_cap_min_w", h.have_cap_min
        ? Field::ok(human_watts(h.cap_min_w), hsrc + "power1_cap_min") : Field::unavailable(hsrc + "power1_cap_min", hwhy));
    if (h.have_power_avg)
        o.set("gpu_power_now_w", Field::ok(human_watts(h.power_avg_w), hsrc + "power1_average",
              "average socket power at profile time (a load figure, not a setting)"));
    else if (h.have_power_input)
        o.set("gpu_power_now_w", Field::ok(human_watts(h.power_input_w), hsrc + "power1_input"));
    else
        o.set("gpu_power_now_w", Field::unavailable(hsrc + "power1_average", hwhy));
    if (!h.temps.empty()) {
        std::string t;
        for (const HwmonTemp& x : h.temps)
            t += (t.empty() ? "" : ", ") + x.label + " " + fmt("%.0f", x.celsius) + " C";
        o.set("gpu_temperatures", Field::ok(t, hsrc + "temp*_input"));
    } else {
        o.set("gpu_temperatures", Field::unavailable(hsrc + "temp*_input", hwhy));
    }
    o.set("gpu_core_clock", c.have_sclk
        ? Field::ok(active_level_text(c.sclk_levels).empty() ? std::string("no active level marked")
                                                              : active_level_text(c.sclk_levels),
                    dsrc + "pp_dpm_sclk", "all levels: " + levels_text(c.sclk_levels))
        : Field::unavailable(dsrc + "pp_dpm_sclk", "not exposed or unparseable"));
    o.set("gpu_memory_clock", c.have_mclk
        ? Field::ok(active_level_text(c.mclk_levels).empty() ? std::string("no active level marked")
                                                              : active_level_text(c.mclk_levels),
                    dsrc + "pp_dpm_mclk", "all levels: " + levels_text(c.mclk_levels))
        : Field::unavailable(dsrc + "pp_dpm_mclk", "not exposed or unparseable"));
    if (h.have_sclk_hz)
        o.set("gpu_core_clock_hwmon", Field::ok(fmt("%.0f", h.sclk_hz / 1e6) + " MHz", hsrc + "freq1_input"));
    if (h.have_mclk_hz)
        o.set("gpu_memory_clock_hwmon", Field::ok(fmt("%.0f", h.mclk_hz / 1e6) + " MHz", hsrc + "freq2_input"));
    o.set("power_dpm_force_performance_level", c.force_perf_level.empty()
        ? Field::unavailable(dsrc + "power_dpm_force_performance_level", "not exposed")
        : Field::ok(c.force_perf_level, dsrc + "power_dpm_force_performance_level"));
    o.set("power_profile_active", c.power_profile_active.empty()
        ? Field::unavailable(dsrc + "pp_power_profile_mode", c.power_profile_error)
        : Field::ok(c.power_profile_active, dsrc + "pp_power_profile_mode"));
    o.set("power_management_level", c.power_dpm_state.empty()
        ? Field::unavailable(dsrc + "power_dpm_state", "not exposed")
        : Field::ok(c.power_dpm_state, dsrc + "power_dpm_state"));
    return o;
}

} // namespace

mj::Value build_profile(const Options& opts,
                        const DoctorConfig& config,
                        const ContentionBundle& quality,
                        std::string& profile_id_out,
                        std::vector<std::string>& target_tags_out) {
    // Raw sink: real mode only; the caller (main) normally resolves the dir.
    RawSink sink;
    sink.enabled = !opts.dry_run;
    sink.dir = opts.save_raw_dir;
    if (sink.enabled && sink.dir.empty()) {
        std::string::size_type slash = opts.json_path.find_last_of("/\\");
        sink.dir = opts.json_path.empty()
            ? std::string("doctor_out/raw")
            : (slash == std::string::npos ? std::string("raw")
                                          : opts.json_path.substr(0, slash) + "/raw");
    }

    SectionCtx ctx;
    ctx.opts = &opts;
    ctx.raw = sink.enabled ? &sink : nullptr;
    ctx.dry_run = opts.dry_run;
    load_hip(ctx, config);                       // dlopen/dlsym only
    ctx.inventory = discover_gpus(platform::system_fs());
    if (ctx.inventory.ok) ctx.selection = select_primary_gpu(ctx.inventory.cards, opts.gpu_selector);
    enumerate_hip_devices(ctx);                  // permitted calls only, dry run included
    if (ctx.inventory.ok) {
        match_hip_primary(ctx);
    } else if (!ctx.hip_devices.empty()) {
        ctx.hip_work_device = 0;                 // older single-GPU behaviour
        ctx.hip_work_device_note = "no sysfs inventory; HIP device 0 assumed";
    }

    mj::Value doc = mj::Value::object();
    doc.set("schema_version", mj::Value::string("1.0"));
    doc.set("tool", mj::Value::string("doctor"));
    long long epoch = platform::now_epoch_seconds();
    std::string utc = utc_timestamp_from_epoch(epoch);
    doc.set("generated_at_utc", mj::Value::string(utc));

    mj::Value os = os_section(ctx);
    mj::Value cpu = cpu_section(ctx);
    mj::Value ram = ram_section(ctx);
    mj::Value bw = bandwidth_section(ctx);
    mj::Value pinned = pinned_section(ctx);
    mj::Value gpu = gpu_section(ctx);
    mj::Value h2g = host_gpu_bandwidth_section(ctx);
    mj::Value nvme = nvme_section(ctx, config);
    mj::Value power = power_clocks_section(ctx);

    auto field_value = [](const mj::Value& section, const char* key) -> std::string {
        const mj::Value* f = section.find(key);
        if (!f || !f->is_object()) return std::string();
        const mj::Value* v = f->find("value");
        if (!v || !v->is_string()) return std::string();
        return v->as_string();
    };
    auto field_status = [](const mj::Value& section, const char* key) -> std::string {
        const mj::Value* f = section.find(key);
        if (!f || !f->is_object()) return std::string();
        const mj::Value* v = f->find("status");
        return (v && v->is_string()) ? v->as_string() : std::string();
    };
    auto field_detail = [](const mj::Value& section, const char* key) -> std::string {
        const mj::Value* f = section.find(key);
        if (!f || !f->is_object()) return std::string();
        const mj::Value* v = f->find("detail");
        return (v && v->is_string()) ? v->as_string() : std::string();
    };

    // Target detection: RX 7800 XT / gfx1101 (plan section 3). With a sysfs
    // inventory this is evaluated from the KFD identity of the primary GPU,
    // so it works in dry runs too (read-only).
    bool is_target = false;
    bool estimated_identity = false;
    std::string tag_reason;
    std::string gpu_desc;
    const GpuCard* primary = ctx.primary();
    if (primary) {
        std::string hip_name;
        if (ctx.hip_work_device >= 0 && (std::size_t)ctx.hip_work_device < ctx.hip_devices.size()
            && ctx.hip_devices[(std::size_t)ctx.hip_work_device].name_ok)
            hip_name = ctx.hip_devices[(std::size_t)ctx.hip_work_device].name;
        TargetMatch tm = evaluate_target(*primary, hip_name);
        is_target = tm.match;
        estimated_identity = tm.estimated;
        tag_reason = tm.reason;
        // Profile id input must not depend on whether HIP happened to load.
        gpu_desc = (primary->gfx_target().empty() ? std::string("unknown") : primary->gfx_target())
                   + "/" + pci_id_text(*primary) + "/"
                   + std::to_string(primary->have_kfd ? primary->kfd.cu_count() : -1) + "cu";
    } else {
        std::string gpu_name = field_value(gpu, "name");
        std::string gfx = field_value(gpu, "gfx_target");
        is_target = lower_ascii(gpu_name).find("7800 xt") != std::string::npos
            || lower_ascii(gpu_name).find("7800xt") != std::string::npos
            || gfx.find("gfx1101") != std::string::npos;
        bool name_ok = field_status(gpu, "name") == "ok";
        bool gfx_ok = field_status(gpu, "gfx_target") == "ok";
        if (is_target) {
            tag_reason = "match: GPU name '" + gpu_name + "', gfx target '" + gfx
                         + "' matches the RX 7800 XT / gfx1101 target";
        } else if (opts.dry_run) {
            tag_reason = "not evaluated in dry run: no sysfs GPU inventory (" + ctx.inventory.error
                         + "), and GPU name / gfx target are not measured in dry runs on this platform";
        } else if (!name_ok && !gfx_ok) {
            tag_reason = "no gfx1101 device found via HIP or sysfs: GPU name "
                         "unavailable (" + field_detail(gpu, "name") + "); gfx target "
                         "unavailable (" + field_detail(gpu, "gfx_target") + ")";
        } else {
            tag_reason = "no match: GPU name '" + (name_ok ? gpu_name : std::string("unavailable"))
                         + "', gfx target '" + (gfx_ok ? gfx : std::string("unavailable"))
                         + "' is not an RX 7800 XT / gfx1101";
        }
        gpu_desc = gpu_name.empty() ? std::string("unknown") : gpu_name;
    }
    const bool non_target = !is_target;
    target_tags_out.clear();
    target_tags_out.push_back(non_target ? "NONTARGET" : "TARGET");
    if (estimated_identity) target_tags_out.push_back("ESTIMATED_IDENTITY");

    std::string cpu_desc = field_value(cpu, "model");
    if (cpu_desc.empty()) cpu_desc = "unknown";
    std::string os_name = field_value(os, "name");
    std::string os_ver = field_value(os, "build_or_kernel");
    std::string os_desc = (os_name.empty() && os_ver.empty())
        ? std::string("unknown") : os_name + " " + os_ver;
    profile_id_out = build_profile_id(cpu_desc, gpu_desc, os_desc);

    doc.set("machine_profile_id", mj::Value::string(profile_id_out));
    doc.set("output_file_name", mj::Value::string(
        build_output_filename(profile_id_out, utc,
                              verdict_kind_name(quality.result.verdict),
                              non_target, ".json")));
    doc.set("non_target", mj::Value::boolean(non_target));
    doc.set("target_tag_reason", mj::Value::string(tag_reason));
    mj::Value tags = mj::Value::array();
    for (const std::string& t : target_tags_out) tags.push_back(mj::Value::string(t));
    doc.set("target_tags", tags);
    doc.set("measurement_quality", quality_to_json(quality));

    doc.set("os", os);
    doc.set("cpu", cpu);
    doc.set("ram", ram);
    doc.set("cpu_bandwidth", bw);
    doc.set("pinned_memory", pinned);
    doc.set("gpu", gpu);
    doc.set("host_gpu_bandwidth", h2g);
    doc.set("nvme", nvme);
    doc.set("power_clocks", power);

    mj::Value raw_list = mj::Value::array();
    for (const std::string& r : sink.saved) raw_list.push_back(mj::Value::string(r));
    doc.set("raw_captures", raw_list);
    return doc;
}

} // namespace maavo::doctor
