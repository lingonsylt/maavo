// M0.2 dispatch and bandwidth spike: driver. Loads kernels.co, runs the requested
// sections, writes results.json (metadata, environment snapshots, every record).
#include <dirent.h>
#include <sys/stat.h>
#include <unistd.h>

#include <ctime>
#include <fstream>
#include <sstream>

#include "common.h"

static std::string json_escape(const std::string& s) {
    std::string o;
    for (unsigned char ch : s) {
        switch (ch) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\t': o += "\\t"; break;
            default:
                if (ch < 0x20) { char b[8]; std::snprintf(b, sizeof b, "\\u%04x", ch); o += b; }
                else o += (char)ch;
        }
    }
    return o;
}

static std::string read_file(const std::string& p) {
    std::ifstream f(p);
    if (!f) return "";
    std::stringstream ss;
    ss << f.rdbuf();
    std::string s = ss.str();
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) s.pop_back();
    return s;
}

static std::string active_line(const std::string& txt) {  // the pp_dpm_* line marked with '*'
    std::stringstream ss(txt);
    std::string line, out;
    while (std::getline(ss, line)) if (line.find('*') != std::string::npos) out += (out.empty() ? "" : " | ") + line;
    return out;
}

static std::string hwmon_dir(const std::string& card) {
    std::string base = card + "/hwmon";
    DIR* d = opendir(base.c_str());
    if (!d) return "";
    std::string found;
    while (dirent* e = readdir(d)) {
        if (std::strncmp(e->d_name, "hwmon", 5) == 0) { found = base + "/" + e->d_name; break; }
    }
    closedir(d);
    return found;
}

std::string env_snapshot_json(const Opts& o) {
    std::string hw = hwmon_dir(o.card);
    auto kv = [&](const char* k, const std::string& v) { return std::string("\"") + k + "\":\"" + json_escape(v) + "\""; };
    std::string j = "{";
    j += kv("sclk_active", active_line(read_file(o.card + "/pp_dpm_sclk"))) + ",";
    j += kv("mclk_active", active_line(read_file(o.card + "/pp_dpm_mclk"))) + ",";
    j += kv("perf_level", read_file(o.card + "/power_dpm_force_performance_level")) + ",";
    j += kv("power_dpm_state", read_file(o.card + "/power_dpm_state")) + ",";
    j += kv("vram_used_bytes", read_file(o.card + "/mem_info_vram_used")) + ",";
    j += kv("hwmon_dir", hw) + ",";
    j += kv("power1_cap_uW", read_file(hw + "/power1_cap")) + ",";
    j += kv("power1_average_uW", read_file(hw + "/power1_average")) + ",";
    j += kv("freq1_input_Hz", read_file(hw + "/freq1_input")) + ",";
    j += kv("freq2_input_Hz", read_file(hw + "/freq2_input")) + ",";
    j += kv("temp1_input_mC", read_file(hw + "/temp1_input")) + ",";
    j += kv("mem_available_kB", [] {
        std::ifstream f("/proc/meminfo");
        std::string l;
        while (std::getline(f, l)) if (l.rfind("MemAvailable:", 0) == 0) return l.substr(13);
        return std::string();
    }());
    j += "}";
    return j;
}

static std::string stats_json(const Stats& s) {
    char b[400];
    std::snprintf(b, sizeof b, "{\"n\":%zu,\"median\":%.9g,\"p10\":%.9g,\"p90\":%.9g,\"min\":%.9g,\"max\":%.9g}", s.n, s.median, s.p10, s.p90, s.min, s.max);
    return b;
}

static std::string maps_lib(const char* needle) {
    std::ifstream f("/proc/self/maps");
    std::string l;
    while (std::getline(f, l)) {
        if (l.find(needle) != std::string::npos) {
            size_t p = l.find('/');
            if (p != std::string::npos) return l.substr(p);
        }
    }
    return "";
}

static std::string getenv_s(const char* k) { const char* v = std::getenv(k); return v ? v : ""; }

int main(int argc, char** argv) {
    Ctx c;
    Opts& o = c.opt;
    std::string label;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", a.c_str()); std::exit(1); } return argv[++i]; };
        if (a == "--sections") o.sections = next();
        else if (a == "--out") o.outdir = next();
        else if (a == "--warmup") o.warmup = std::atoi(next().c_str());
        else if (a == "--runs") o.runs = std::atoi(next().c_str());
        else if (a == "--pin-core") o.pin_core = std::atoi(next().c_str());
        else if (a == "--co") o.kernels_co = next();
        else if (a == "--hsa-co") o.hsa_co = next();
        else if (a == "--card") o.card = next();
        else if (a == "--label") label = next();
        else if (a == "--quick") { o.quick = true; o.runs = 5; o.warmup = 1; }
        else { std::fprintf(stderr, "unknown arg %s\n", a.c_str()); return 1; }
    }
    if (!o.quick && (o.runs < 20 || o.warmup < 3)) {
        std::fprintf(stderr, "refusing: task requires >= 3 warmup and >= 20 measured runs (use --quick for smoke tests)\n");
        return 1;
    }
    mkdir(o.outdir.c_str(), 0755);

    HC(hipInit(0));
    int ndev = 0;
    HC(hipGetDeviceCount(&ndev));
    HC(hipSetDevice(0));
    int rtv = 0, drv = 0;
    HC(hipRuntimeGetVersion(&rtv));
    HC(hipDriverGetVersion(&drv));
    hipDeviceProp_t prop;
    HC(hipGetDeviceProperties(&prop, 0));
    int wall_khz = 0;
    HC(hipDeviceGetAttribute(&wall_khz, hipDeviceAttributeWallClockRate, 0));
    c.wall_khz = wall_khz;
    size_t freeB = 0, totB = 0;
    HC(hipMemGetInfo(&freeB, &totB));
    std::printf("device: %s %s CUs=%d wall_clock=%d kHz free=%zu total=%zu\n", prop.name, prop.gcnArchName, prop.multiProcessorCount, wall_khz, freeB, totB);
    std::string hip_lib = maps_lib("libamdhip64");

    {
        std::ifstream f(o.kernels_co, std::ios::binary);
        if (!f) { std::fprintf(stderr, "cannot open %s (run build.sh)\n", o.kernels_co.c_str()); return 1; }
        std::stringstream ss;
        ss << f.rdbuf();
        static std::string img = ss.str();
        hipError_t e = hipModuleLoadData(&c.mod, img.data());
        if (e != hipSuccess) { std::fprintf(stderr, "hipModuleLoadData failed: %s\n", hipGetErrorString(e)); return 1; }
    }

    std::vector<std::pair<std::string, std::string>> env_snaps;
    env_snaps.push_back({"start", env_snapshot_json(o)});
    std::stringstream sec(o.sections);
    std::string item;
    while (std::getline(sec, item, ',')) {
        std::printf("=== section %s ===\n", item.c_str());
        std::fflush(stdout);
        if (item == "1") section_launch(c);
        else if (item == "2") section_persist(c);
        else if (item == "3") section_signal(c);
        else if (item == "4") section_bw(c);
        else if (item == "5") section_zerocopy(c);
        else if (item == "6") section_overlap(c);
        else if (item == "7") section_hsa(c);
        else { std::fprintf(stderr, "unknown section %s\n", item.c_str()); return 1; }
        env_snaps.push_back({"after section " + item, env_snapshot_json(o)});
    }

    // JSON
    time_t t = time(nullptr);
    char tb[64];
    std::strftime(tb, sizeof tb, "%Y-%m-%dT%H:%M:%SZ", gmtime(&t));
    std::string j = "{\n";
    j += "\"meta\":{";
    j += "\"task\":\"M0.2\",\"label\":\"" + json_escape(label) + "\",\"date_utc\":\"" + tb + "\",";
    j += "\"doctor_profile_id\":\"" + json_escape(getenv_s("MAAVO_PROFILE_ID")) + "\",";
    j += "\"git_commit\":\"" + json_escape(getenv_s("MAAVO_GIT_COMMIT")) + "\",";
    j += "\"hipcc_version\":\"" + json_escape(getenv_s("MAAVO_HIPCC_VERSION")) + "\",";
    j += "\"command\":\"" + json_escape(getenv_s("MAAVO_CMDLINE")) + "\",";
    j += "\"hip_runtime_version\":" + std::to_string(rtv) + ",\"hip_driver_version\":" + std::to_string(drv) + ",";
    j += "\"libamdhip64\":\"" + json_escape(hip_lib) + "\",";
    j += "\"device_name\":\"" + json_escape(prop.name) + "\",\"gcn_arch\":\"" + json_escape(prop.gcnArchName) + "\",\"compute_units\":" + std::to_string(prop.multiProcessorCount) + ",";
    j += "\"wall_clock_rate_khz\":" + std::to_string(wall_khz) + ",\"vram_free_bytes_at_start\":" + std::to_string(freeB) + ",\"vram_total_bytes\":" + std::to_string(totB) + ",";
    j += "\"env_HSA_ENABLE_SDMA\":\"" + json_escape(getenv_s("HSA_ENABLE_SDMA")) + "\",";
    j += "\"warmup\":" + std::to_string(o.warmup) + ",\"runs\":" + std::to_string(o.runs) + ",\"quick\":" + (o.quick ? "true" : "false") + ",\"pin_core\":" + std::to_string(o.pin_core) + ",";
    j += "\"percentile_method\":\"linear interpolation between order statistics (numpy default)\",";
    j += "\"sections\":\"" + json_escape(o.sections) + "\"},\n";
    j += "\"env_snapshots\":[";
    for (size_t i = 0; i < env_snaps.size(); ++i) {
        j += std::string(i ? "," : "") + "{\"when\":\"" + json_escape(env_snaps[i].first) + "\",\"sysfs\":" + env_snaps[i].second + "}";
    }
    j += "],\n\"records\":[\n";
    for (size_t i = 0; i < c.recs.size(); ++i) {
        const Rec& r = c.recs[i];
        j += "{\"section\":\"" + json_escape(r.section) + "\",\"name\":\"" + json_escape(r.name) + "\",\"unit\":\"" + json_escape(r.unit) +
             "\",\"timer\":\"" + json_escape(r.timer) + "\",\"warmup\":" + std::to_string(r.warmup) + ",\"status\":\"" + json_escape(r.status) +
             "\",\"stats\":" + stats_json(r.st) + ",\"note\":\"" + json_escape(r.note) + "\"}" + (i + 1 < c.recs.size() ? ",\n" : "\n");
    }
    j += "]}\n";
    std::string path = o.outdir + "/results" + (label.empty() ? "" : "_" + label) + ".json";
    std::ofstream(path) << j;
    std::printf("wrote %s (%zu records)\n", path.c_str(), c.recs.size());
    return 0;
}
