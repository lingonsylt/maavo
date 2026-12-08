// Doctor measurement implementation. Everything OS-facing goes through the
// platform layer; every parsed capture is saved to the raw sink in real mode.
// Numbers are never fabricated: anything not measured is "not measured",
// anything unobtainable is "unavailable: <reason>".
#include "tools/doctor/measure.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

#include "core/fields.h"
#include "core/hip_runtime.h"
#include "core/parsers.h"
#include "core/profile_id.h"
#include "core/stats.h"
#include "platform/platform.h"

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

ContentionBundle run_contention_check(const DoctorConfig& config) {
    ContentionBundle bundle;

    // RAM available at start (reported; no threshold defined in config).
    platform::MemoryStatus mem = platform::memory_status();
    if (mem.ok) bundle.ram_available_bytes = (long long)mem.available_bytes;

    // Process snapshots around the sampling window.
    platform::ProcessList before = platform::list_processes();
    platform::CpuTimesSample cpu1 = platform::cpu_times_sample();
    long window = config.ok ? config.sample_window_ms : 10000;
    platform::sleep_ms((int)window);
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
        // Map to the shared counters type so the pure parser helper applies.
        CpuTimeCounters a, b;
        a.ok = b.ok = true;
        a.user = cpu1.user; a.system = cpu1.system; a.idle = cpu1.idle;
        b.user = cpu2.user; b.system = cpu2.system; b.idle = cpu2.idle;
        double busy = cpu_busy_percent(a, b);
        if (busy != busy) { // NaN
            bundle.cpu.probe_failed = true;
            bundle.cpu.probe_error = "CPU counters did not advance within the window";
        } else {
            bundle.cpu.have_busy_percent = true;
            bundle.cpu.busy_percent = busy;
        }
    }

    // GPU sample (sysfs on Linux; unavailable with a reason on Windows).
    platform::GpuSysInfo gpu = platform::gpu_sys_info();
    if (!gpu.ok) {
        bundle.gpu.probe_failed = true;
        bundle.gpu.probe_error = gpu.error;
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

    bundle.result = evaluate_contention(
        config, bundle.gpu, bundle.cpu, bundle.ram_available_bytes,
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
        ? field_to_json(Field::ok(human_bytes(bundle.gpu.vram_used_bytes), "sysfs:mem_info_vram_used"))
        : field_to_json(Field::unavailable("sysfs:mem_info_vram_used",
            bundle.gpu.probe_failed ? bundle.gpu.probe_error : "not exposed by this OS")));
    gpu.set("utilization", bundle.gpu.have_util_percent
        ? field_to_json(Field::ok(std::to_string((long long)bundle.gpu.util_percent) + "%",
                                  "sysfs:gpu_busy_percent"))
        : field_to_json(Field::unavailable("sysfs:gpu_busy_percent",
            bundle.gpu.probe_failed ? bundle.gpu.probe_error : "not exposed by this OS")));
    mj::Value procs = mj::Value::array();
    for (const std::string& p : bundle.gpu.gpu_processes)
        procs.push_back(mj::Value::string(p));
    gpu.set("processes", procs);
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

// Context shared by all section builders.
struct SectionCtx {
    const Options* opts = nullptr;
    RawSink* raw = nullptr;
    HipFunctions hip;
    bool hip_loaded = false;
    std::string hip_error;
    bool dry_run = false;
};

Field hip_or_unavailable(const SectionCtx& ctx, const char* what) {
    if (!ctx.hip_loaded)
        return Field::unavailable("runtime:dlopen/LoadLibrary", ctx.hip_error);
    return Field::unavailable("runtime:hip", std::string(what) + ": HIP function unavailable");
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

    // ROCm/HIP runtime version: only via the loaded HIP runtime.
    if (ctx.hip_loaded && ctx.hip.hipRuntimeGetVersion) {
        int ver = -1;
        int rc = ctx.hip.hipRuntimeGetVersion(&ver);
        if (rc == 0) {
            o.set("rocm_hip_version", Field::ok(std::to_string(ver),
                  "runtime:hipRuntimeGetVersion"));
            o["rocm_hip_version"]["detail"] =
                mj::Value::string("raw hipRuntimeGetVersion integer; "
                                  "major.minor.patch decoding unverified offline");
        } else {
            o.set("rocm_hip_version", Field::unavailable("runtime:hipRuntimeGetVersion",
                  hip_error_name(rc)));
        }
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

    // ISA flags via CPUID.
    mj::Value isa = mj::Value::object();
    platform::CpuidResult ci = platform::cpuid_info();
    if (ci.ok) {
        CpuidWords words;
        words.leaf1_ecx = ci.leaf1_ecx;
        words.leaf7_0_ebx = ci.leaf7_0_ebx;
        words.leaf7_1_eax = ci.leaf7_1_eax;
        IsaFlags flags = cpu_flags_from_cpuid(words);
        auto bool_field = [&](bool v, const char* src) -> Field {
            return Field::ok(v ? "yes" : "no", src);
        };
        const char* src = "API:cpuid";
        isa.set("avx", bool_field(flags.avx, src));
        isa.set("f16c", bool_field(flags.f16c, src));
        isa.set("avx2", bool_field(flags.avx2, src));
        isa.set("avx512f", bool_field(flags.avx512f, src));
        isa.set("avx512_bf16", bool_field(flags.avx512_bf16, src));
        isa.set("avx512_vnni", bool_field(flags.avx512_vnni, src));
    } else {
        Field bad = Field::unavailable("API:cpuid", ci.error);
        isa.set("avx", bad);
        isa.set("f16c", bad);
        isa.set("avx2", bad);
        isa.set("avx512f", bad);
        isa.set("avx512_bf16", bad);
        isa.set("avx512_vnni", bad);
    }
    isa.set("avx_vnni", Field::unavailable("API:cpuid",
        "AVX-VNNI (VEX) CPUID bit position could not be verified offline"));
    o.set("isa_flags", isa);
    return o;
}

} // namespace

namespace {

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
mj::Value bandwidth_section(const SectionCtx& ctx) {
    mj::Value o = mj::Value::object();
    if (ctx.dry_run) {
        o.set("single_threaded_copy", not_measured_field("RAM copy bandwidth"));
        o.set("multi_threaded_copy", not_measured_field("RAM copy bandwidth"));
        return o;
    }
    const std::size_t size = 256ull * 1024 * 1024; // 256 MiB working set
    char* src = (char*)std::malloc(size);
    char* dst = (char*)std::malloc(size);
    if (!src || !dst) {
        Field bad = Field::unavailable("malloc", "256 MiB x2 allocation failed");
        o.set("single_threaded_copy", bad);
        o.set("multi_threaded_copy", bad);
        std::free(src); std::free(dst);
        return o;
    }
    std::memset(src, 1, size);
    std::memset(dst, 2, size);

    auto run_copy = [&](std::size_t bytes, std::size_t threads) -> double {
        // Returns seconds for one pass, or -1 on failure.
        if (threads <= 1) {
            std::uint64_t t0 = platform::now_ns();
            std::memcpy(dst, src, bytes);
            std::uint64_t t1 = platform::now_ns();
            return (double)(t1 - t0) / 1e9;
        }
        std::vector<std::thread> workers;
        std::uint64_t t0 = platform::now_ns();
        std::size_t chunk = bytes / threads;
        for (std::size_t i = 0; i < threads; ++i) {
            workers.emplace_back([src, dst, chunk, i]() {
                std::memcpy(dst + i * chunk, src + i * chunk, chunk);
            });
        }
        for (auto& w : workers) w.join();
        std::uint64_t t1 = platform::now_ns();
        return (double)(t1 - t0) / 1e9;
    };

    unsigned hw = std::thread::hardware_concurrency();
    unsigned multi_threads = hw >= 4 ? 4 : (hw >= 2 ? hw : 1);

    std::vector<double> single_times, multi_times;
    for (int i = 0; i < 3; ++i) {
        double s = run_copy(size, 1);
        if (s > 0) single_times.push_back(s);
        double m = run_copy(size, multi_threads);
        if (m > 0) multi_times.push_back(m);
    }
    auto to_field = [&](const std::vector<double>& times, unsigned threads,
                        const char* label) -> Field {
        if (times.empty())
            return Field::unavailable("measurement", std::string(label) + " timing failed every run");
        double med = median(times);
        double gibps = (double)size / med / (1024.0 * 1024 * 1024);
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%.2f GiB/s (median of %zu runs, %u thread(s))",
                      gibps, times.size(), threads);
        return Field::ok(buf, "measurement:memcpy " + std::to_string(size) + " bytes");
    };
    o.set("single_threaded_copy", to_field(single_times, 1, "single-threaded"));
    o.set("multi_threaded_copy", to_field(multi_times, multi_threads, "multi-threaded"));
    std::free(src);
    std::free(dst);
    return o;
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

    if (ctx.dry_run) {
        o.set("os_locked_max", not_measured_field("pinned memory probe"));
        o.set("hip_pinned_max", not_measured_field("HIP pinned allocation probe"));
        return o;
    }

    // OS-level locking probe: 256 MiB chunks, cap 20 GiB, stop before
    // available memory would drop below 3 GiB. Release everything after.
    const std::size_t chunk = 256ull * 1024 * 1024;
    const std::size_t cap = 20ull * 1024 * 1024 * 1024;
    const long long stop_floor = 3ll * 1024 * 1024 * 1024;
    std::vector<void*> locked;
    long long locked_bytes = 0;
    std::string stop_reason = "reached the 20 GiB probe cap";
    while ((std::size_t)locked_bytes + chunk <= cap) {
        platform::MemoryStatus mem = platform::memory_status();
        if (!mem.ok) {
            stop_reason = "memory probe unavailable: " + mem.error;
            break;
        }
        if ((long long)mem.available_bytes - (long long)chunk < stop_floor) {
            stop_reason = "stopped: available memory would drop below 3 GiB";
            break;
        }
        void* p = std::malloc(chunk);
        if (!p) {
            stop_reason = "malloc of the next chunk failed";
            break;
        }
        platform::LockResult lr = platform::lock_memory(p, chunk);
        if (!lr.ok) {
            std::free(p);
            stop_reason = "lock failed at " + human_bytes(locked_bytes + (long long)chunk)
                          + ": " + lr.error;
            break;
        }
        locked.push_back(p);
        locked_bytes += (long long)chunk;
    }
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%lld bytes (%s)", locked_bytes, stop_reason.c_str());
    {
        Field locked_field = Field::ok(buf, "measurement:VirtualLock/mlock probe");
        locked_field.detail = "released after probe";
        o.set("os_locked_max", locked_field);
    }
    for (void* p : locked) {
        platform::unlock_memory(p, chunk);
        std::free(p);
    }

    // HIP pinned allocation probe (only when the HIP runtime is present).
    if (!ctx.hip_loaded || !ctx.hip.hipHostMalloc || !ctx.hip.hipHostFree) {
        o.set("hip_pinned_max", hip_or_unavailable(ctx, "hipHostMalloc"));
        return o;
    }
    std::vector<void*> hip_locked;
    long long hip_bytes = 0;
    std::string hip_stop = "reached the 20 GiB probe cap";
    while ((std::size_t)hip_bytes + chunk <= cap) {
        platform::MemoryStatus mem = platform::memory_status();
        if (!mem.ok || (long long)mem.available_bytes - (long long)chunk < stop_floor) {
            hip_stop = "stopped: available memory would drop below 3 GiB or probe failed";
            break;
        }
        void* p = nullptr;
        int rc = ctx.hip.hipHostMalloc(&p, chunk, 0);
        if (rc != 0 || !p) {
            hip_stop = std::string("hipHostMalloc failed at ")
                       + human_bytes(hip_bytes + (long long)chunk) + ": "
                       + hip_error_name(rc);
            break;
        }
        hip_locked.push_back(p);
        hip_bytes += (long long)chunk;
    }
    std::snprintf(buf, sizeof(buf), "%lld bytes (%s)", hip_bytes, hip_stop.c_str());
    {
        Field hip_field = Field::ok(buf, "measurement:hipHostMalloc probe");
        hip_field.detail = "released after probe";
        o.set("hip_pinned_max", hip_field);
    }
    for (void* p : hip_locked) ctx.hip.hipHostFree(p);
    return o;
}

} // namespace

namespace {

// Runs rocminfo (Linux) and returns the first GPU agent's gfx + marketing name.
struct GfxTarget {
    bool ok = false;
    std::string error;
    std::string gfx;
    std::string marketing_name;
};
GfxTarget gfx_target_from_rocminfo(RawSink* raw) {
    GfxTarget out;
    platform::CommandResult r = platform::run_command("rocminfo", {});
    if (raw) raw->save("rocminfo.txt", r.output);
    if (!r.ok) {
        out.error = "rocminfo unavailable: " + r.error;
        return out;
    }
    RocmInfo info = parse_rocminfo(r.output);
    if (!info.ok || info.gpu_agents.empty()) {
        out.error = "rocminfo ran but reported no GPU agent";
        return out;
    }
    out.ok = true;
    out.gfx = info.gpu_agents[0].gfx;
    out.marketing_name = info.gpu_agents[0].marketing_name;
    return out;
}

mj::Value gpu_section(const SectionCtx& ctx) {
    mj::Value o = mj::Value::object();
    platform::GpuSysInfo sys = platform::gpu_sys_info();
    bool sys_ok = sys.ok;

    o.set("display_driven", sys_ok && sys.have_display
        ? Field::ok(sys.display_attached ? "yes" : "no", "file:/sys/class/drm/*/status")
        : Field::unavailable("file:/sys/class/drm/*/status",
            sys_ok ? "status file not exposed" : sys.error));

    mj::Value link = mj::Value::object();
    auto link_field = [&](bool have, const std::string& v, const char* what) -> Field {
        if (!have) return Field::unavailable("file:/sys/class/drm/*/device",
            sys_ok ? std::string(what) + " not exposed" : sys.error);
        return Field::ok(v, "file:/sys/class/drm/*/device");
    };
    link.set("current_speed", link_field(sys.have_link_cur_speed, sys.link_cur_speed, "link speed"));
    link.set("current_width", sys.have_link_cur_width
        ? Field::ok("x" + std::to_string(sys.link_cur_width), "file:/sys/class/drm/*/device")
        : Field::unavailable("file:/sys/class/drm/*/device",
            sys_ok ? "link width not exposed" : sys.error));
    link.set("max_speed", link_field(sys.have_link_max_speed, sys.link_max_speed, "max link speed"));
    link.set("max_width", sys.have_link_max_width
        ? Field::ok("x" + std::to_string(sys.link_max_width), "file:/sys/class/drm/*/device")
        : Field::unavailable("file:/sys/class/drm/*/device",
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

    // HIP runtime queries (device 0).
    if (!ctx.hip_loaded || !ctx.hip.hipGetDeviceCount) {
        o.set("name", hip_or_unavailable(ctx, "hipDeviceGetName"));
        o.set("compute_units", hip_or_unavailable(ctx, "hipDeviceGetAttribute"));
        o.set("vram_total", hip_or_unavailable(ctx, "hipMemGetInfo"));
        o.set("vram_free", hip_or_unavailable(ctx, "hipMemGetInfo"));
    } else {
        int count = -1;
        int rc = ctx.hip.hipGetDeviceCount(&count);
        if (rc != 0 || count <= 0) {
            std::string why = (rc != 0) ? hip_error_name(rc) : "no HIP devices";
            o.set("name", Field::unavailable("runtime:hipGetDeviceCount", why));
            o.set("compute_units", Field::unavailable("runtime:hipDeviceGetAttribute", why));
            o.set("vram_total", Field::unavailable("runtime:hipMemGetInfo", why));
            o.set("vram_free", Field::unavailable("runtime:hipMemGetInfo", why));
        } else {
            char name_buf[256] = {0};
            if (ctx.hip.hipDeviceGetName &&
                ctx.hip.hipDeviceGetName(name_buf, sizeof(name_buf), 0) == 0) {
                o.set("name", Field::ok(name_buf, "runtime:hipDeviceGetName"));
            } else {
                o.set("name", hip_or_unavailable(ctx, "hipDeviceGetName"));
            }
            int cu = 0;
            if (ctx.hip.hipDeviceGetAttribute) {
                int rc_attr = ctx.hip.hipDeviceGetAttribute(&cu, hip::MULTIPROCESSOR_COUNT, 0);
                if (rc_attr == 0)
                    o.set("compute_units", Field::ok(std::to_string(cu),
                          "runtime:hipDeviceGetAttribute(MULTIPROCESSOR_COUNT)"));
                else
                    o.set("compute_units", Field::unavailable(
                        "runtime:hipDeviceGetAttribute", hip_error_name(rc_attr)));
            } else {
                o.set("compute_units", hip_or_unavailable(ctx, "hipDeviceGetAttribute"));
            }
            std::size_t free_b = 0, total_b = 0;
            if (ctx.hip.hipMemGetInfo &&
                ctx.hip.hipMemGetInfo(&free_b, &total_b) == 0) {
                o.set("vram_total", Field::ok(human_bytes((long long)total_b),
                                              "runtime:hipMemGetInfo"));
                o.set("vram_free", Field::ok(human_bytes((long long)free_b),
                                             "runtime:hipMemGetInfo"));
            } else {
                o.set("vram_total", hip_or_unavailable(ctx, "hipMemGetInfo"));
                o.set("vram_free", hip_or_unavailable(ctx, "hipMemGetInfo"));
            }
        }
    }

    // gfx target: rocminfo on Linux; on Windows report unavailable (the task
    // forbids reading hipDeviceProp_t, whose layout changes between versions).
    GfxTarget gfx = gfx_target_from_rocminfo(ctx.raw);
    o.set("gfx_target", gfx.ok
        ? Field::ok(gfx.gfx + (gfx.marketing_name.empty() ? "" : " (" + gfx.marketing_name + ")"),
                    "command:rocminfo")
        : Field::unavailable("command:rocminfo", gfx.error
            + "; hipDeviceProp_t intentionally not read"));

    // VRAM used: sysfs when available.
    o.set("vram_used", sys_ok && sys.have_vram_used
        ? Field::ok(human_bytes(sys.vram_used_bytes), "file:mem_info_vram_used")
        : Field::unavailable("file:mem_info_vram_used",
            sys_ok ? "not exposed" : sys.error));
    return o;
}

mj::Value host_gpu_bandwidth_section(const SectionCtx& ctx) {
    mj::Value o = mj::Value::object();
    if (ctx.dry_run) {
        for (const char* k : {"h2d_expert", "d2h_expert", "h2d_large", "d2h_large",
                              "h2d_expert_latency", "d2h_expert_latency"})
            o.set(k, not_measured_field("host-to-GPU bandwidth (HIP)"));
        o.set("runs_per_measurement", mj::Value::integer(0));
        return o;
    }
    if (!ctx.hip_loaded || !ctx.hip.hipMalloc || !ctx.hip.hipFree
        || !ctx.hip.hipHostMalloc || !ctx.hip.hipHostFree || !ctx.hip.hipMemcpy) {
        Field bad = hip_or_unavailable(ctx, "hipMemcpy path");
        for (const char* k : {"h2d_expert", "d2h_expert", "h2d_large", "d2h_large",
                              "h2d_expert_latency", "d2h_expert_latency"})
            o.set(k, bad);
        o.set("runs_per_measurement", mj::Value::integer(0));
        return o;
    }

    const std::size_t expert = 1782272; // expert size, bytes (exact)
    const std::size_t large = 256ull * 1024 * 1024;
    const int runs = 20;

    void* dev = nullptr;
    if (ctx.hip.hipMalloc(&dev, large) != 0 || !dev) {
        Field bad = Field::unavailable("runtime:hipMalloc",
                                       "device allocation of " + std::to_string(large) + " bytes failed");
        for (const char* k : {"h2d_expert", "d2h_expert", "h2d_large", "h2d_expert_latency",
                              "d2h_expert_latency"})
            o.set(k, bad);
        o.set("runs_per_measurement", mj::Value::integer(0));
        return o;
    }
    void* host = nullptr;
    if (ctx.hip.hipHostMalloc(&host, large, 0) != 0 || !host) {
        ctx.hip.hipFree(dev);
        Field bad = Field::unavailable("runtime:hipHostMalloc",
                                       "pinned host allocation failed");
        for (const char* k : {"h2d_expert", "d2h_expert", "h2d_large", "h2d_expert_latency",
                              "d2h_expert_latency"})
            o.set(k, bad);
        o.set("runs_per_measurement", mj::Value::integer(0));
        return o;
    }
    std::memset(host, 3, large);

    auto throughput_field = [&](int kind, std::size_t bytes, const char* label) -> Field {
        std::vector<double> gibps;
        for (int i = 0; i < runs; ++i) {
            std::uint64_t t0 = platform::now_ns();
            int rc = ctx.hip.hipMemcpy(kind == 1 ? dev : host,
                                       kind == 1 ? host : dev,
                                       bytes,
                                       kind == 1 ? hip::MEMCOPY_HOST_TO_DEVICE
                                                 : hip::MEMCOPY_DEVICE_TO_HOST);
            std::uint64_t t1 = platform::now_ns();
            if (rc != 0) {
                return Field::unavailable("runtime:hipMemcpy",
                    std::string(label) + ": " + hip_error_name(rc));
            }
            double sec = (double)(t1 - t0) / 1e9;
            if (sec <= 0) continue;
            gibps.push_back((double)bytes / sec / (1024.0 * 1024 * 1024));
        }
        if (gibps.empty())
            return Field::unavailable("measurement", std::string(label) + ": no valid runs");
        double med = median(gibps);
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%.2f GiB/s (median of %zu runs)", med, gibps.size());
        return Field::ok(buf, "measurement:hipMemcpy " + std::to_string(bytes) + " bytes");
    };
    o.set("h2d_expert", throughput_field(1, expert, "H2D expert"));
    o.set("d2h_expert", throughput_field(2, expert, "D2H expert"));
    o.set("h2d_large", throughput_field(1, large, "H2D large"));
    o.set("d2h_large", throughput_field(2, large, "D2H large"));

    // Latency: 4 KiB copy timed with HIP events when available.
    auto latency_field = [&](int kind, const char* label) -> Field {
        if (!ctx.hip.hipEventCreate || !ctx.hip.hipEventRecord
            || !ctx.hip.hipEventSynchronize || !ctx.hip.hipEventElapsedTime
            || !ctx.hip.hipEventDestroy || !ctx.hip.hipMemcpyAsync
            || !ctx.hip.hipStreamCreate || !ctx.hip.hipStreamSynchronize
            || !ctx.hip.hipStreamDestroy) {
            return hip_or_unavailable(ctx, "HIP events for latency timing");
        }
        void* stream = nullptr;
        if (ctx.hip.hipStreamCreate(&stream) != 0 || !stream)
            return Field::unavailable("runtime:hipStreamCreate", "stream creation failed");
        void* ev_start = nullptr;
        void* ev_end = nullptr;
        if (ctx.hip.hipEventCreate(&ev_start) != 0 || ctx.hip.hipEventCreate(&ev_end) != 0) {
            ctx.hip.hipStreamDestroy(stream);
            return Field::unavailable("runtime:hipEventCreate", "event creation failed");
        }
        std::vector<double> us;
        const std::size_t small = 4096;
        for (int i = 0; i < runs; ++i) {
            if (ctx.hip.hipEventRecord(ev_start, stream) != 0) continue;
            int rc = ctx.hip.hipMemcpyAsync(kind == 1 ? dev : host,
                                            kind == 1 ? host : dev,
                                            small,
                                            kind == 1 ? hip::MEMCOPY_HOST_TO_DEVICE
                                                      : hip::MEMCOPY_DEVICE_TO_HOST,
                                            stream);
            if (rc != 0) {
                ctx.hip.hipEventDestroy(ev_start);
                ctx.hip.hipEventDestroy(ev_end);
                ctx.hip.hipStreamDestroy(stream);
                return Field::unavailable("runtime:hipMemcpyAsync",
                    std::string(label) + ": " + hip_error_name(rc));
            }
            if (ctx.hip.hipEventRecord(ev_end, stream) != 0) continue;
            if (ctx.hip.hipEventSynchronize(ev_end) != 0) continue;
            float ms = 0;
            if (ctx.hip.hipEventElapsedTime(&ms, ev_start, ev_end) == 0)
                us.push_back((double)ms * 1000.0);
        }
        ctx.hip.hipEventDestroy(ev_start);
        ctx.hip.hipEventDestroy(ev_end);
        ctx.hip.hipStreamDestroy(stream);
        if (us.empty())
            return Field::unavailable("measurement", std::string(label) + ": no valid runs");
        double med = median(us);
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%.1f us (median of %zu runs, 4 KiB)", med, us.size());
        return Field::ok(buf, "measurement:hip events " + std::to_string(runs) + " runs");
    };
    o.set("h2d_expert_latency", latency_field(1, "H2D latency"));
    o.set("d2h_expert_latency", latency_field(2, "D2H latency"));
    o.set("runs_per_measurement", mj::Value::integer(runs));

    ctx.hip.hipHostFree(host);
    ctx.hip.hipFree(dev);
    return o;
}

} // namespace
namespace {

// Case-insensitive substring test (ASCII only).
std::string to_lower_ascii(std::string s) {
    for (char& c : s)
        if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
    return s;
}
bool contains_ci(const std::string& hay, const std::string& needle) {
    if (needle.empty()) return false;
    return to_lower_ascii(hay).find(to_lower_ascii(needle)) != std::string::npos;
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
                          "page_cache_bypassed"})
        o.set(k, f);
}

mj::Value nvme_section(const SectionCtx& ctx, const DoctorConfig& config) {
    mj::Value o = mj::Value::object();
    std::string target_dir = ctx.opts->scratch_dir.empty()
        ? platform::temp_dir() : ctx.opts->scratch_dir;

    // Cheap, read-only identity probes: always run.
    platform::StorageInfo st = platform::storage_info(target_dir);
    if (!st.raw_capture_name.empty() && ctx.raw)
        ctx.raw->save(st.raw_capture_name, st.raw_capture_text);
    o.set("model", st.ok ? Field::ok(st.model, st.source)
                         : Field::unavailable("platform:storage_info", st.error));
    o.set("pcie_link_speed", st.have_link_speed
        ? Field::ok(st.link_speed, st.source)
        : Field::unavailable(st.source.empty() ? "platform:storage_info" : st.source,
              st.ok ? "PCIe link speed not exposed to user-mode probes" : st.error));
    platform::DiskFree df = platform::disk_free_bytes(target_dir);
    o.set("free_space", df.ok
        ? Field::ok(human_bytes((long long)df.bytes), "platform:disk_free_bytes")
        : Field::unavailable("platform:disk_free_bytes", df.error));
    o.set("target_path", Field::ok(target_dir, "doctor:configuration"));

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
    platform::DirectIoFile wf;
    if (!platform::direct_open_write(path, wf, err)) {
        set_io_fields(o, Field::unavailable("measurement:direct I/O",
            "creating test file failed: " + err));
        return o;
    }
    // Fill the test file through unbuffered writes (1 MiB chunks).
    const std::size_t fill_chunk = 1024 * 1024;
    void* wbuf = platform::aligned_alloc(fill_chunk);
    bool io_failed = false;
    if (!wbuf) {
        platform::direct_close(wf);
        set_io_fields(o, Field::unavailable("measurement:aligned allocation",
            "aligned buffer for fill failed"));
        return o;
    }
    std::memset(wbuf, 0xA5, fill_chunk);
    for (long i = 0; i < test_mb && !io_failed; ++i) {
        if (!platform::direct_write(wf, wbuf, fill_chunk, err)) {
            io_failed = true;
            set_io_fields(o, Field::unavailable("measurement:direct I/O",
                "writing test file failed at chunk " + std::to_string(i) + ": " + err));
        }
    }
    platform::direct_flush(wf, err);
    platform::direct_close(wf);
    platform::aligned_free(wbuf);
    if (io_failed) return o;

    // Reopen unbuffered for reading.
    platform::DirectIoFile rf;
    if (!platform::direct_open_read(path, rf, err)) {
        std::string del_err;
        platform::delete_file(path, del_err);
        set_io_fields(o, Field::unavailable("measurement:direct I/O",
            "opening test file for reading failed: " + err));
        return o;
    }

    const std::size_t total = (std::size_t)test_mb * 1024 * 1024;
    const std::size_t align = platform::kDirectIoAlignment;

    // Sequential read: whole file in 4 MiB aligned chunks.
    Field seq_field;
    {
        const std::size_t seq_chunk = 4 * 1024 * 1024;
        void* rbuf = platform::aligned_alloc(seq_chunk);
        if (!rbuf) {
            seq_field = Field::unavailable("measurement:aligned allocation",
                "aligned buffer for sequential read failed");
        } else {
            std::uint64_t t0 = platform::now_ns();
            std::size_t pos = 0;
            bool ok = true;
            while (pos < total) {
                std::size_t want = total - pos;
                if (want > seq_chunk) want = seq_chunk;
                want &= ~(align - 1); // total is a multiple of 1 MiB, so never 0
                std::size_t got = 0;
                if (!platform::direct_seek(rf, pos, err)
                    || !platform::direct_read(rf, rbuf, want, got, err)
                    || got != want) { ok = false; break; }
                pos += got;
            }
            std::uint64_t t1 = platform::now_ns();
            if (!ok) {
                seq_field = Field::unavailable("measurement:direct I/O",
                    "sequential read failed: " + err);
            } else {
                double sec = (double)(t1 - t0) / 1e9;
                double mib_s = sec > 0 ? (double)pos / sec / (1024.0 * 1024.0) : 0.0;
                char buf[96];
                std::snprintf(buf, sizeof(buf), "%.1f MiB/s (%zu MiB, single stream)",
                              mib_s, (std::size_t)test_mb);
                seq_field = Field::ok(buf, "measurement:unbuffered sequential read");
            }
            platform::aligned_free(rbuf);
        }
    }
    o.set("sequential_read", seq_field);
    // Random 4 KiB reads: 512 runs, LCG offsets, p50/p99 latency.
    auto random_reads = [&](std::size_t req_bytes, int runs, const char* label,
                            mj::Value& o, const char* key_p50, const char* key_p99) {
        std::size_t bytes = req_bytes & ~(align - 1); // unbuffered I/O size limit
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
                || got != bytes) {
                ok = false;
                break;
            }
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
        char buf[128];
        std::snprintf(buf, sizeof(buf), "%.1f us (p50 of %zu runs, %zu bytes)",
                      percentile(us, 50.0), us.size(), bytes);
        o.set(key_p50, Field::ok(buf, std::string("measurement:unbuffered random ") + label));
        std::snprintf(buf, sizeof(buf), "%.1f us (p99 of %zu runs, %zu bytes)",
                      percentile(us, 99.0), us.size(), bytes);
        o.set(key_p99, Field::ok(buf, std::string("measurement:unbuffered random ") + label));
    };
    random_reads(4096, 512, "4 KiB", o, "random_4k_p50", "random_4k_p99");
    // Expert size is not a multiple of 4 KiB; unbuffered I/O rounds the
    // transfer down to the alignment boundary (stated in the field value).
    random_reads(1782272, 64, "expert 1.7 MB", o, "random_expert_p50", "random_expert_p99");

    o.set("page_cache_bypassed", Field::ok(
        "yes: unbuffered I/O (O_DIRECT / FILE_FLAG_NO_BUFFERING)",
        "platform:direct I/O"));

    // Close the read handle before deleting: an open handle causes a
    // sharing violation (ERROR_SHARING_VIOLATION) and leaves the file behind.
    platform::direct_close(rf);

    std::string del_err;
    if (!platform::delete_file(path, del_err))
        o.set("cleanup_warning", Field::estimated(
            "test file left behind: " + path, "platform:delete_file", del_err));
    return o;
}

mj::Value power_clocks_section(const SectionCtx& ctx) {
    (void)ctx; // read-only sysfs probes run in dry runs too; nothing to skip
    mj::Value o = mj::Value::object();
    platform::GpuSysInfo sys = platform::gpu_sys_info();
    std::string why = sys.ok ? "not exposed by the OS/driver" : sys.error;
    std::string src = sys.ok ? "file:/sys/class/drm/*/device" : "platform:gpu_sys_info";
    o.set("gpu_power_limit_w", sys.ok && sys.have_power_cap
        ? Field::ok(human_watts(sys.power_cap_watts), src)
        : Field::unavailable(src, why));
    o.set("gpu_core_clock", sys.ok && sys.have_sclk
        ? Field::ok(trim_copy(sys.sclk), src)
        : Field::unavailable(src, why));
    o.set("gpu_memory_clock", sys.ok && sys.have_mem_clock
        ? Field::ok(trim_copy(sys.mem_clock), src)
        : Field::unavailable(src, why));
    o.set("power_management_level", sys.ok && sys.have_power_management
        ? Field::ok(trim_copy(sys.power_management), src)
        : Field::unavailable(src, why));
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
    std::vector<std::string> hip_missing;
    ctx.hip_loaded = hip_load(platform::platform_load_library,
                              platform::platform_symbol,
                              ctx.hip, ctx.hip_error, hip_missing);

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

    // Target detection: RX 7800 XT / gfx1101 only (plan section 3).
    auto field_value = [](const mj::Value& section, const char* key) -> std::string {
        const mj::Value* f = section.find(key);
        if (!f || !f->is_object()) return std::string();
        const mj::Value* v = f->find("value");
        if (!v || !v->is_string()) return std::string();
        return v->as_string();
    };
    std::string gpu_name = field_value(gpu, "name");
    std::string gfx = field_value(gpu, "gfx_target");
    bool is_target = contains_ci(gpu_name, "7800 XT")
        || contains_ci(gpu_name, "7800XT")
        || gfx.find("gfx1101") != std::string::npos;
    bool non_target = !is_target;

    target_tags_out.clear();
    target_tags_out.push_back(non_target ? "NONTARGET" : "TARGET");

    // Plain-language reason for the tag, so a NONTARGET on a target machine
    // is never mysterious: detection failure must be distinguishable from
    // "this really is not an RX 7800 XT / gfx1101".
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
    bool name_ok = field_status(gpu, "name") == "ok";
    bool gfx_ok = field_status(gpu, "gfx_target") == "ok";
    std::string tag_reason;
    if (is_target) {
        tag_reason = "match: GPU name '" + gpu_name + "', gfx target '" + gfx
                     + "' matches the RX 7800 XT / gfx1101 target";
    } else if (opts.dry_run) {
        tag_reason = "not evaluated in dry run: GPU name and gfx target are "
                     "not measured, so the RX 7800 XT / gfx1101 match cannot be checked";
    } else if (!name_ok && !gfx_ok) {
        tag_reason = "no gfx1101 device found via HIP or sysfs: GPU name "
                     "unavailable (" + field_detail(gpu, "name") + "); gfx target "
                     "unavailable (" + field_detail(gpu, "gfx_target") + ")";
    } else {
        tag_reason = "no match: GPU name '" + (name_ok ? gpu_name : std::string("unavailable"))
                     + "', gfx target '" + (gfx_ok ? gfx : std::string("unavailable"))
                     + "' is not an RX 7800 XT / gfx1101";
    }

    std::string cpu_desc = field_value(cpu, "model");
    if (cpu_desc.empty()) cpu_desc = "unknown";
    std::string gpu_desc = gpu_name.empty() ? std::string("unknown") : gpu_name;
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