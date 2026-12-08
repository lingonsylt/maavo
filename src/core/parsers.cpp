#include "core/parsers.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <sstream>

namespace maavo {
namespace {

std::vector<std::string> split_lines(const std::string& text) {
    std::vector<std::string> lines;
    size_t start = 0;
    while (start <= text.size()) {
        const size_t nl = text.find('\n', start);
        if (nl == std::string::npos) {
            lines.push_back(text.substr(start));
            break;
        }
        lines.push_back(text.substr(start, nl - start));
        start = nl + 1;
    }
    if (!lines.empty() && lines.back().empty() && !text.empty() &&
        text.back() == '\n') {
        lines.pop_back();
    }
    return lines;
}

std::string trim(const std::string& s) {
    size_t b = 0;
    size_t e = s.size();
    const auto ws = [](char c) {
        return c == ' ' || c == '\t' || c == '\r' || c == '\n';
    };
    while (b < e && ws(s[b])) ++b;
    while (e > b && ws(s[e - 1])) --e;
    return s.substr(b, e - b);
}

std::vector<std::string> split_words(const std::string& s) {
    std::vector<std::string> out;
    std::istringstream iss(s);
    std::string w;
    while (iss >> w) out.push_back(w);
    return out;
}

std::string lower_case(std::string s) {
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return s;
}

bool parse_long_field(const std::string& s, long& out) {
    const std::string t = trim(s);
    if (t.empty()) return false;
    char* end = nullptr;
    errno = 0;
    const long v = std::strtol(t.c_str(), &end, 10);
    if (end == t.c_str() || *end != '\0') return false;
    out = v;
    return true;
}

bool parse_ll_field(const std::string& s, long long& out) {
    const std::string t = trim(s);
    if (t.empty()) return false;
    char* end = nullptr;
    errno = 0;
    const long long v = std::strtoll(t.c_str(), &end, 10);
    if (end == t.c_str() || *end != '\0') return false;
    out = v;
    return true;
}

// Parses "Key: value" lines used by lscpu, meminfo, rocminfo and friends.
// Returns false when the line has no colon.
bool split_key_value(const std::string& line, std::string& key,
                     std::string& value) {
    const size_t colon = line.find(':');
    if (colon == std::string::npos) return false;
    key = trim(line.substr(0, colon));
    value = trim(line.substr(colon + 1));
    return true;
}

// First integer run in the text, or false when there is none.
bool first_int(const std::string& s, long long& out) {
    size_t i = 0;
    while (i < s.size() && !(s[i] >= '0' && s[i] <= '9') && s[i] != '-') ++i;
    if (i >= s.size()) return false;
    const size_t start = i;
    if (s[i] == '-') ++i;
    while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
    if (i == start + (s[start] == '-' ? 1 : 0)) return false;
    std::string tok = s.substr(start, i - start);
    return parse_ll_field(tok, out);
}

} // namespace

LscpuInfo parse_lscpu(const std::string& text) {
    LscpuInfo info;
    bool saw_cpu_line = false;
    for (const std::string& raw : split_lines(text)) {
        std::string key;
        std::string value;
        if (!split_key_value(raw, key, value)) continue;
        const std::string k = lower_case(key);
        if (k == "model name") {
            info.model_name = value;
        } else if (k == "socket(s)") {
            parse_long_field(value, info.sockets);
        } else if (k == "core(s) per socket") {
            parse_long_field(value, info.cores_per_socket);
        } else if (k == "thread(s) per core") {
            parse_long_field(value, info.threads_per_core);
        } else if (k == "cpu(s)") {
            if (parse_long_field(value, info.cpus)) saw_cpu_line = true;
        }
    }
    info.ok = saw_cpu_line;
    return info;
}

ProcCpuinfo parse_proc_cpuinfo(const std::string& text) {
    ProcCpuinfo info;
    bool in_first_entry = true;
    for (const std::string& raw : split_lines(text)) {
        const std::string line = trim(raw);
        if (line.empty()) {
            in_first_entry = false;
            continue;
        }
        std::string key;
        std::string value;
        if (!split_key_value(line, key, value)) continue;
        const std::string k = lower_case(key);
        if (k == "processor") {
            ++info.processors;
        } else if (in_first_entry && k == "model name") {
            info.model_name = value;
        } else if (in_first_entry && k == "flags") {
            info.flags = value;
        }
    }
    info.ok = info.processors > 0;
    return info;
}

MemInfo parse_meminfo(const std::string& text) {
    MemInfo info;
    bool saw_total = false;
    for (const std::string& raw : split_lines(text)) {
        std::string key;
        std::string value;
        if (!split_key_value(raw, key, value)) continue;
        // Values are "12345 kB"; keep only the number.
        long long kb = 0;
        const size_t sp = value.find(' ');
        const std::string num = (sp == std::string::npos) ? value
                                                          : value.substr(0, sp);
        if (!parse_ll_field(num, kb)) continue;
        const std::string k = key;
        if (k == "MemTotal") { info.mem_total_kb = kb; saw_total = true; }
        else if (k == "MemAvailable") info.mem_available_kb = kb;
        else if (k == "MemFree") info.mem_free_kb = kb;
        else if (k == "Buffers") info.buffers_kb = kb;
        else if (k == "Cached") info.cached_kb = kb;
        else if (k == "SwapTotal") info.swap_total_kb = kb;
        else if (k == "SwapFree") info.swap_free_kb = kb;
    }
    info.ok = saw_total;
    return info;
}

std::string parse_sysfs_value(const std::string& text) { return trim(text); }

RocmInfo parse_rocminfo(const std::string& text) {
    RocmInfo info;
    int current_section = 0; // 0 = none, 1 = CPU agent, 2 = GPU agent
    RocmAgent current;
    bool current_has = false;
    const auto flush = [&]() {
        if (current_section == 2 && current_has) {
            info.gpu_agents.push_back(current);
        }
        current = RocmAgent();
        current_has = false;
    };
    for (const std::string& raw : split_lines(text)) {
        const std::string line = trim(raw);
        if (line.empty()) continue;
        if (line.compare(0, 9, "CPU Agent") == 0) {
            flush();
            current_section = 1;
            continue;
        }
        if (line.compare(0, 9, "GPU Agent") == 0) {
            flush();
            current_section = 2;
            continue;
        }
        if (current_section != 2) continue;
        std::string key;
        std::string value;
        if (!split_key_value(line, key, value)) continue;
        const std::string k = lower_case(key);
        if (k == "name") {
            current.name = value;
            current.gfx = value;
            current_has = true;
        } else if (k == "marketing name") {
            current.marketing_name = value;
            current_has = true;
        } else if (k == "compute unit") {
            parse_long_field(value, current.compute_units);
            current_has = true;
        }
    }
    flush();
    info.ok = !info.gpu_agents.empty();
    return info;
}

RocmSmiVram parse_rocm_smi_vram(const std::string& text) {
    RocmSmiVram info;
    // Real rocm-smi prints "VRAM Total Memory (B)" and "VRAM Total Used
    // Memory (B)" per GPU and has no "Available" line; captures that do have
    // a "VRAM Total Available Memory (B)" line keep its meaning (total =
    // available). The first GPU's lines win so a second (e.g. integrated)
    // GPU cannot overwrite the first GPU's values.
    bool have_used = false, have_available = false, have_total_mem = false;
    long long used_bytes = 0, available_bytes = 0, total_mem_bytes = 0;
    for (const std::string& raw : split_lines(text)) {
        const std::string line = lower_case(trim(raw));
        if (line.find("vram") == std::string::npos) continue;
        const size_t colon = raw.find_last_of(':');
        const std::string tail =
            (colon == std::string::npos) ? raw : raw.substr(colon + 1);
        long long value = -1;
        if (line.find("used") != std::string::npos) {
            if (!have_used && first_int(tail, value)) {
                have_used = true; used_bytes = value;
            }
        } else if (line.find("available") != std::string::npos) {
            if (!have_available && first_int(tail, value)) {
                have_available = true; available_bytes = value;
            }
        } else if (line.find("total memory") != std::string::npos) {
            if (!have_total_mem && first_int(tail, value)) {
                have_total_mem = true; total_mem_bytes = value;
            }
        }
    }
    if (have_used) { info.have_used = true; info.used_bytes = used_bytes; info.ok = true; }
    if (have_available) {
        info.have_total = true; info.total_bytes = available_bytes; info.ok = true;
    } else if (have_total_mem) {
        info.have_total = true; info.total_bytes = total_mem_bytes; info.ok = true;
    }
    return info;
}

RocmSmiUse parse_rocm_smi_use(const std::string& text) {
    RocmSmiUse info;
    for (const std::string& raw : split_lines(text)) {
        const std::string line = lower_case(trim(raw));
        if (line.find("gpu use") == std::string::npos) continue;
        // Take the text after the last ':' and read the first integer there.
        const size_t colon = raw.find_last_of(':');
        const std::string tail =
            (colon == std::string::npos) ? raw : raw.substr(colon + 1);
        long long v = -1;
        if (first_int(tail, v)) {
            info.gpu_use_percent = static_cast<long>(v);
            info.ok = true;
            return info;
        }
    }
    return info;
}

std::vector<LspciDevice> parse_lspci(const std::string& text) {
    std::vector<LspciDevice> devices;
    for (const std::string& raw : split_lines(text)) {
        const std::string line = trim(raw);
        if (line.empty()) continue;
        // Slot pattern: dddd:dd.d at the start of the line.
        const std::vector<std::string> words = split_words(line);
        if (words.empty()) continue;
        const std::string& first = words[0];
        // Two real lspci slot shapes: "dd:dd.d" and "dddd:dd:dd.d".
        bool looks_like_slot =
            (first.size() >= 7 && first[2] == ':' && first[5] == '.') ||
            (first.size() >= 12 && first[4] == ':' && first[7] == ':' &&
             first[10] == '.');
        if (!looks_like_slot) continue;
        LspciDevice dev;
        dev.slot = first;
        dev.description = trim(line.substr(first.size()));
        devices.push_back(dev);
    }
    return devices;
}

namespace {

// Reads the value after "Speed " / "Width " inside an LnkCap/LnkSta line,
// stopping at ',', '(' or end of line.
bool extract_link_field(const std::string& line, const char* marker,
                        std::string& out) {
    const std::string m(marker);
    size_t pos = line.find(m);
    if (pos == std::string::npos) return false;
    pos += m.size();
    size_t end = pos;
    while (end < line.size() && line[end] != ',' && line[end] != '(') ++end;
    out = trim(line.substr(pos, end - pos));
    return !out.empty();
}

} // namespace

PciLinkInfo parse_pci_link(const std::string& text) {
    PciLinkInfo info;
    for (const std::string& raw : split_lines(text)) {
        const std::string line = trim(raw);
        if (line.compare(0, 7, "LnkCap:") == 0) {
            extract_link_field(line, "Speed ", info.max_speed);
            extract_link_field(line, "Width ", info.max_width);
        } else if (line.compare(0, 7, "LnkSta:") == 0) {
            extract_link_field(line, "Speed ", info.current_speed);
            extract_link_field(line, "Width ", info.current_width);
        }
    }
    info.ok = !info.max_speed.empty() || !info.current_speed.empty();
    return info;
}

NvidiaSmiGpu parse_nvidia_smi(const std::string& text) {
    NvidiaSmiGpu info;
    for (const std::string& raw : split_lines(text)) {
        const std::string line = trim(raw);
        if (line.empty() || line[0] == '#') continue;
        std::vector<std::string> cols;
        std::string current;
        for (char c : line) {
            if (c == ',') {
                cols.push_back(trim(current));
                current.clear();
            } else {
                current.push_back(c);
            }
        }
        cols.push_back(trim(current));
        if (cols.size() >= 1) info.name = cols[0];
        if (cols.size() >= 2) info.driver_version = cols[1];
        if (cols.size() >= 3) parse_ll_field(cols[2], info.memory_total_mib);
        if (cols.size() >= 4) parse_ll_field(cols[3], info.memory_used_mib);
        if (cols.size() >= 5) {
            long v = 0;
            if (parse_long_field(cols[4], v)) info.utilization_percent = v;
        }
        info.ok = true;
        break; // first data line only (single-GPU query)
    }
    return info;
}
CpuTimeCounters parse_cpu_stat_line(const std::string& text) {
    CpuTimeCounters c;
    // Find the aggregate "cpu " line; fixture header comments are ignored.
    std::string line;
    bool found = false;
    for (const std::string& raw : split_lines(text)) {
        const std::string t = trim(raw);
        if (t.compare(0, 4, "cpu ") == 0) { line = t; found = true; break; }
    }
    if (!found) return c;
    const std::vector<std::string> w = split_words(line);
    // w[0] == "cpu", then user nice system idle iowait irq softirq steal ...
    if (w.size() < 5) return c;
    unsigned long long* fields[8] = {
        &c.user, &c.nice, &c.system, &c.idle,
        &c.iowait, &c.irq, &c.softirq, &c.steal,
    };
    for (size_t i = 0; i < 8 && i + 1 < w.size(); ++i) {
        const std::string& tok = w[i + 1];
        char* end = nullptr;
        errno = 0;
        const unsigned long long parsed = std::strtoull(tok.c_str(), &end, 10);
        if (end == tok.c_str() || *end != '\0') continue;
        *fields[i] = parsed;
    }
    c.ok = true;
    return c;
}

double cpu_busy_percent(const CpuTimeCounters& prev, const CpuTimeCounters& cur) {
    if (!prev.ok || !cur.ok) return std::nan("");
    auto total = [](const CpuTimeCounters& c) {
        return c.user + c.nice + c.system + c.idle + c.iowait + c.irq +
               c.softirq + c.steal;
    };
    const unsigned long long d_total = total(cur) - total(prev);
    if (d_total == 0) return std::nan("");
    // iowait counts as idle time: this measures compute contention.
    const unsigned long long d_idle =
        (cur.idle + cur.iowait) - (prev.idle + prev.iowait);
    if (d_idle > d_total) return std::nan(""); // counter wrap; caller retries
    const double busy = 100.0 * (1.0 - static_cast<double>(d_idle) /
                                          static_cast<double>(d_total));
    return busy;
}

LoadAvg parse_loadavg(const std::string& text) {
    LoadAvg la;
    // Real /proc/loadavg is one line; skip comment/empty lines so fixture
    // headers do not pollute the word list.
    std::string first_line;
    for (const std::string& raw : split_lines(text)) {
        const std::string t = trim(raw);
        if (t.empty() || t[0] == '#') continue;
        first_line = t;
        break;
    }
    const std::vector<std::string> w = split_words(first_line);
    if (w.size() < 4) return la;
    auto to_d = [](const std::string& s, double& out) {
        char* end = nullptr;
        const double v = std::strtod(s.c_str(), &end);
        if (end == s.c_str() || *end != '\0') return false;
        out = v;
        return true;
    };
    if (!to_d(w[0], la.l1)) return la;
    if (!to_d(w[1], la.l5)) return la;
    if (!to_d(w[2], la.l15)) return la;
    const size_t slash = w[3].find('/');
    if (slash == std::string::npos) return la;
    parse_long_field(w[3].substr(0, slash), la.runnable);
    parse_long_field(w[3].substr(slash + 1), la.total);
    la.ok = true;
    return la;
}

ProcPidStat parse_proc_pid_stat(const std::string& text) {
    ProcPidStat ps;
    // Real /proc/<pid>/stat is one line; pick the first line that contains
    // parentheses so fixture headers do not pollute the pid prefix.
    std::string line;
    for (const std::string& raw : split_lines(text)) {
        if (raw.find('(') != std::string::npos) { line = raw; break; }
    }
    const size_t open = line.find('(');
    const size_t close = line.rfind(')');
    if (open == std::string::npos || close == std::string::npos ||
        close < open) {
        return ps;
    }
    const std::string head = trim(line.substr(0, open));
    parse_long_field(head, ps.pid);
    ps.comm = line.substr(open + 1, close - open - 1);
    const std::vector<std::string> rest =
        split_words(line.substr(close + 1));
    // rest[0] is field 3 (state); utime is field 14 -> rest[11],
    // stime field 15 -> rest[12], rss (pages) field 24 -> rest[21].
    if (rest.size() < 22) return ps;
    char* end = nullptr;
    errno = 0;
    const unsigned long long ut = std::strtoull(rest[11].c_str(), &end, 10);
    if (end == rest[11].c_str() || *end != '\0') return ps;
    ps.utime_ticks = ut;
    end = nullptr;
    errno = 0;
    const unsigned long long st = std::strtoull(rest[12].c_str(), &end, 10);
    if (end == rest[12].c_str() || *end != '\0') return ps;
    ps.stime_ticks = st;
    end = nullptr;
    errno = 0;
    const long long rss = std::strtoll(rest[21].c_str(), &end, 10);
    if (end == rest[21].c_str() || *end != '\0') return ps;
    ps.rss_pages = rss;
    ps.ok = true;
    return ps;
}

std::vector<RegValue> parse_reg_query(const std::string& text) {
    std::vector<RegValue> values;
    for (const std::string& raw : split_lines(text)) {
        if (raw.find_first_not_of(" \t\r\n") == std::string::npos) continue;
        size_t pos = 0;
        while (pos < raw.size() && (raw[pos] == ' ' || raw[pos] == '\t')) ++pos;
        const size_t name_start = pos;
        while (pos < raw.size() && raw[pos] != ' ' && raw[pos] != '\t') ++pos;
        const std::string name = raw.substr(name_start, pos - name_start);
        while (pos < raw.size() && (raw[pos] == ' ' || raw[pos] == '\t')) ++pos;
        const size_t type_start = pos;
        while (pos < raw.size() && raw[pos] != ' ' && raw[pos] != '\t') ++pos;
        const std::string type = raw.substr(type_start, pos - type_start);
        if (type.compare(0, 4, "REG_") != 0) continue; // key line or noise
        while (pos < raw.size() && (raw[pos] == ' ' || raw[pos] == '\t')) ++pos;
        RegValue v;
        v.name = name;
        v.type = type;
        v.data = trim(raw.substr(pos));
        values.push_back(v);
    }
    return values;
}

bool find_reg_value(const std::string& text, const std::string& value_name,
                    std::string& data) {
    for (const RegValue& v : parse_reg_query(text)) {
        if (lower_case(v.name) == lower_case(value_name)) {
            data = v.data;
            return true;
        }
    }
    return false;
}
MemoryModuleInfo parse_memory_module_lines(const std::string& text) {
    MemoryModuleInfo info;
    const std::vector<std::string> lines = split_lines(text);
    if (lines.empty()) {
        info.error = "empty output";
        return info;
    }
    for (size_t i = 0; i < lines.size(); ++i) {
        const std::string line = trim(lines[i]);
        if (line.empty() || line[0] == '#') continue;
        std::vector<std::string> f;
        std::string current;
        for (char c : line) {
            if (c == '|') {
                f.push_back(current);
                current.clear();
            } else {
                current.push_back(c);
            }
        }
        f.push_back(current);
        if (f.size() != 8) {
            info.ok = false;
            info.error = "line " + std::to_string(i + 1) +
                         ": expected 8 pipe-separated fields, got " +
                         std::to_string(f.size());
            return info;
        }
        MemoryModule m;
        m.bank_label = trim(f[0]);
        parse_ll_field(f[1], m.capacity_bytes);
        long v = 0;
        if (parse_long_field(f[2], v)) m.speed_mts = v;
        if (parse_long_field(f[3], v)) m.configured_speed_mts = v;
        if (parse_long_field(f[4], v)) m.type_detail = v;
        // TypeDetail bit-to-string mapping: only DDR4 (128) is verified here.
        // Everything else is reported as the raw value, never guessed.
        if (m.type_detail == 128) m.type_string = "DDR4";
        else if (m.type_detail == 1) m.type_string = "Other";
        else if (m.type_detail == 2) m.type_string = "Unknown";
        else m.type_string = "unknown (raw TypeDetail=" +
                             std::to_string(m.type_detail) + ")";
        m.form_factor = trim(f[5]);
        m.manufacturer = trim(f[6]);
        m.part_number = trim(f[7]);
        info.modules.push_back(m);
    }
    info.ok = !info.modules.empty();
    if (!info.ok && info.error.empty()) info.error = "no module lines parsed";
    return info;
}

CpuCapacitySummary summarize_cpu_capacities(
    const std::vector<CpuCapacityEntry>& entries) {
    CpuCapacitySummary s;
    if (entries.empty()) {
        s.note = "no cpu_capacity entries";
        return s;
    }
    s.ok = true;
    s.logical_cpu_count = static_cast<long>(entries.size());
    std::vector<long> caps;
    long max_cap = 0;
    for (const CpuCapacityEntry& e : entries) {
        if (e.capacity < 0) continue;
        caps.push_back(e.capacity);
        if (e.capacity > max_cap) max_cap = e.capacity;
    }
    std::sort(caps.begin(), caps.end());
    caps.erase(std::unique(caps.begin(), caps.end()), caps.end());
    s.distinct_capacities = caps;
    if (caps.size() >= 2) {
        s.hybrid = true;
        s.higher_capacity_cores = 0;
        for (const CpuCapacityEntry& e : entries) {
            if (e.capacity == max_cap) ++s.higher_capacity_cores;
        }
        s.note = "P/E inferred: higher-capacity group treated as P; "
                 "labels not verified on this CPU";
    } else {
        s.hybrid = false;
        s.higher_capacity_cores = s.logical_cpu_count;
        s.note = "single capacity class (or capacity files unavailable)";
    }
    return s;
}

IsaFlags cpu_flags_from_cpuid(const CpuidWords& words) {
    IsaFlags f;
    f.avx = (words.leaf1_ecx & (1u << 28)) != 0;
    f.f16c = (words.leaf1_ecx & (1u << 29)) != 0;
    f.avx2 = (words.leaf7_0_ebx & (1u << 5)) != 0;
    f.avx512f = (words.leaf7_0_ebx & (1u << 16)) != 0;
    f.avx512_bf16 = (words.leaf7_1_eax & (1u << 5)) != 0;
    f.avx512_vnni = (words.leaf7_1_eax & (1u << 11)) != 0;
    return f;
}

UnameInfo parse_uname_a(const std::string& text) {
    UnameInfo u;
    // uname -a prints one line; skip fixture header comments.
    std::string first_line;
    for (const std::string& raw : split_lines(text)) {
        const std::string t = trim(raw);
        if (t.empty() || t[0] == '#') continue;
        first_line = t;
        break;
    }
    const std::vector<std::string> w = split_words(first_line);
    // uname -a prints: sysname nodename release version machine [OS]
    // where version itself contains spaces, and some distros append "GNU/Linux".
    if (w.size() < 5) return u;
    size_t machine_idx = w.size() - 1;
    if (w.back() == "GNU/Linux") machine_idx = w.size() - 2;
    if (machine_idx < 4) return u;
    u.kernel_name = w[0];
    u.nodename = w[1];
    u.release = w[2];
    u.machine = w[machine_idx];
    std::string version = w[3];
    for (size_t i = 4; i < machine_idx; ++i) {
        version += " ";
        version += w[i];
    }
    u.version = version;
    u.ok = true;
    return u;
}

DmidecodeMemory parse_dmidecode_memory(const std::string& text) {
    DmidecodeMemory out;
    if (text.find("Memory Device") == std::string::npos
        && text.find("Locator:") == std::string::npos) {
        return out; // not dmidecode memory output
    }
    out.ok = true;
    DmidecodeModule cur;
    bool in_module = false;
    auto flush = [&]() {
        if (!in_module) return;
        if (cur.installed) {
            out.installed_modules.push_back(cur);
            out.total_size_mb += cur.size_mb;
        }
        cur = DmidecodeModule();
    };
    size_t pos = 0;
    while (pos <= text.size()) {
        size_t eol = text.find('\n', pos);
        bool last = (eol == std::string::npos);
        std::string line = last ? text.substr(pos) : text.substr(pos, eol - pos);
        pos = last ? text.size() + 1 : eol + 1;
        // Trim leading whitespace for field matching.
        size_t b = line.find_first_not_of(" \t\r");
        if (b == std::string::npos) { if (last) break; continue; }
        std::string s = line.substr(b);
        auto field_after = [&](const char* name) -> std::string {
            std::string prefix(name);
            prefix += ":";
            if (s.rfind(prefix, 0) != 0) return std::string();
            std::string v = s.substr(prefix.size());
            size_t vb = v.find_first_not_of(" \t");
            if (vb == std::string::npos) return std::string();
            v = v.substr(vb);
            while (!v.empty() && (v.back() == '\r')) v.pop_back();
            return v;
        };
        if (s.rfind("Locator:", 0) == 0 || s.rfind("Device Locator:", 0) == 0) {
            flush();
            cur = DmidecodeModule();
            in_module = true;
            std::string prefix = (s.rfind("Device Locator:", 0) == 0)
                                     ? "Device Locator:" : "Locator:";
            std::string v = s.substr(strlen(prefix.c_str()));
            size_t vb = v.find_first_not_of(" \t");
            cur.locator = (vb == std::string::npos) ? std::string() : v.substr(vb);
            continue;
        }
        if (!in_module) continue;
        std::string size_v = field_after("Size");
        if (!size_v.empty()) {
            if (size_v.find("No Module Installed") == 0) {
                cur.installed = false;
            } else {
                cur.installed = true;
                long long num = strtoll(size_v.c_str(), nullptr, 10);
                if (size_v.find("TB") != std::string::npos) cur.size_mb = num * 1024 * 1024;
                else if (size_v.find("GB") != std::string::npos) cur.size_mb = num * 1024;
                else if (size_v.find("MB") != std::string::npos) cur.size_mb = num;
                else cur.size_mb = 0; // unit unknown: leave 0, never guess
            }
        }
        std::string speed_v = field_after("Speed");
        if (!speed_v.empty() && speed_v.find("Unknown") == std::string::npos
            && speed_v.find("MT/s") != std::string::npos) {
            cur.speed_mts = strtol(speed_v.c_str(), nullptr, 10);
        }
        std::string type_v = field_after("Type");
        if (!type_v.empty() && type_v != "Unknown") cur.type = type_v;
        std::string man_v = field_after("Manufacturer");
        if (!man_v.empty() && man_v != "Unknown" && man_v != "Not Specified")
            cur.manufacturer = man_v;
        std::string pn_v = field_after("Part Number");
        if (!pn_v.empty() && pn_v != "Unknown" && pn_v != "Not Specified"
            && pn_v != "No Module Installed")
            cur.part_number = pn_v;
        if (last) break;
    }
    flush();
    return out;
}

} // namespace maavo