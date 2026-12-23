#include "dashboard/log_import.h"

#include <cstdlib>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

namespace maavo::dashboard {

namespace {

// "key=value" words of a line; brackets around a word are dropped. First one wins (the timing line starts with the totals).
std::vector<std::pair<std::string, std::string>> fields(const std::string& s) {
    std::vector<std::pair<std::string, std::string>> out;
    std::istringstream in(s);
    std::string w;
    while (in >> w) {
        while (!w.empty() && w.front() == '(') w.erase(0, 1);
        while (!w.empty() && w.back() == ')') w.pop_back();
        const std::size_t eq = w.find('=');
        if (eq == std::string::npos || eq == 0) continue;
        if (w.compare(0, 5, "note=") == 0) break;   // free text to the end of the line
        out.emplace_back(w.substr(0, eq), w.substr(eq + 1));
    }
    return out;
}

const std::string* get(const std::vector<std::pair<std::string, std::string>>& f, const char* key) {
    for (const auto& kv : f) if (kv.first == key) return &kv.second;
    return nullptr;
}

bool num(const std::string* s, double& out) {   // "8221ms" and "8221.4" alike
    if (!s) return false;
    char* end = nullptr;
    const double d = std::strtod(s->c_str(), &end);
    if (end == s->c_str()) return false;
    out = d;
    return true;
}

// The lines a server prints at its start that tell its profile: (process id, profile). Servers from before --profile only print their workgroups, which scripts/maavo.sh
// chose by profile: 52 with monitors, 60 without. The line of --profile comes later and wins.
std::optional<std::pair<long, std::string>> profile_line(const std::string& line) {
    const std::string said = "]: maavo-server: profile ", engine = "]: engine: window decode kernel";
    std::size_t tag = line.find(said);
    std::string profile;
    if (tag != std::string::npos) profile = line.substr(tag + said.size());
    else if ((tag = line.find(engine)) != std::string::npos) {
        const std::size_t end = line.find(" workgroups", tag), start = end == std::string::npos ? end : line.rfind(' ', end - 1);
        if (start == std::string::npos) return std::nullopt;
        const std::string wgs = line.substr(start + 1, end - start - 1);
        profile = wgs == "52" ? "monitors" : wgs == "60" ? "headless" : "custom";
    } else return std::nullopt;
    const std::size_t br = line.rfind('[', tag);
    if (br == std::string::npos) return std::nullopt;
    return std::make_pair(std::strtol(line.c_str() + br + 1, nullptr, 10), profile);
}

} // namespace

ImportCounts read_log(std::istream& in, const std::function<void(const RequestRow&)>& on_request) {
    ImportCounts n;
    std::map<std::pair<long, long long>, RequestRow> open;   // seen, still waiting for its timing line
    auto flush = [&](std::map<std::pair<long, long long>, RequestRow>::iterator it) {
        on_request(it->second);
        ++n.requests;
        return open.erase(it);
    };
    std::map<long, std::string> profiles;   // of the server processes; a process id can come back, then its first lines say it anew
    std::string line;
    while (std::getline(in, line)) {
        ++n.lines;
        if (const auto p = profile_line(line)) profiles[p->first] = p->second;
        const std::size_t tag = line.find("]: [req ");
        if (tag == std::string::npos) continue;
        const std::size_t br = line.rfind('[', tag);
        if (br == std::string::npos) continue;
        char* end = nullptr;
        const double t = std::strtod(line.c_str(), &end);
        const long pid = std::strtol(line.c_str() + br + 1, nullptr, 10);
        const long long req = std::strtoll(line.c_str() + tag + 8, &end, 10);
        if (*end != ']' || pid <= 0 || t <= 0) continue;
        const std::string rest = end + 1;
        const auto key = std::make_pair(pid, req);
        if (rest.compare(0, 6, " POST ") == 0) {
            const auto f = fields(rest);
            RequestRow r;
            double prompt, gen, v;
            if (!num(get(f, "prompt"), prompt) || !num(get(f, "gen"), gen) || !get(f, "finish")) continue;   // a refused request: "-> 400 ..."
            r.t = t;
            r.pid = pid;
            r.req = req;
            r.source = "import";
            if (const auto p = profiles.find(pid); p != profiles.end()) r.profile = p->second;
            const std::string path = rest.substr(6, rest.find(' ', 6) - 6);
            r.api = path.find("/messages") != std::string::npos ? "anthropic" : path.find("/chat/") != std::string::npos ? "chat" : "completion";
            r.stream = get(f, "stream") && *get(f, "stream") == "1";
            r.prompt = static_cast<int>(prompt);
            r.generated = static_cast<int>(gen);
            const std::size_t re = rest.find("(reused ");
            if (re != std::string::npos) r.reused = std::atoi(rest.c_str() + re + 8);
            r.finish = rest.find("(client gone)") != std::string::npos ? "cancelled" : *get(f, "finish");
            if (num(get(f, "setup"), v)) r.setup_ms = v;
            if (num(get(f, "prefill"), v)) r.prefill_ms = v;
            if (num(get(f, "decode"), v)) r.decode_ms = v;
            if (num(get(f, "total"), v)) r.total_ms = v;
            const auto old = open.find(key);
            if (old != open.end()) flush(old);
            open[key] = std::move(r);
        } else if (rest.compare(0, 8, " timing ") == 0) {
            const auto it = open.find(key);
            if (it == open.end()) continue;
            RequestRow& r = it->second;
            mj::Value timing = mj::Value::object();
            bool details = false;   // everything after gen_other=, flush=, respond=, other= comes from the backend
            for (const auto& kv : fields(rest)) {
                double v = 0;
                const bool is_num = num(&kv.second, v) && kv.second.find_first_not_of("0123456789.-") == std::string::npos;
                if (kv.first == "queue" && is_num) r.queue_ms = v;
                else if (kv.first == "setup" && is_num) r.setup_ms = v;
                else if (kv.first == "prefill" && is_num) r.prefill_ms = v;
                else if (kv.first == "decode" && is_num) r.decode_ms = v;
                else if (kv.first == "req_total" && is_num) r.total_ms = v;
                else if (kv.first == "session") r.session = kv.second;
                else if (kv.first == "route") r.route = kv.second;
                else if (kv.first == "other") details = true;
                else if (details && is_num) timing.set(kv.first, mj::Value::number(v));
            }
            r.timing = timing.dump(0);
            flush(it);
        }
    }
    for (auto it = open.begin(); it != open.end();) it = flush(it);
    return n;
}

} // namespace maavo::dashboard
