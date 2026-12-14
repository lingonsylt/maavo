#include "tools/doctor/report.h"

#include <cstdio>
#include <string>
#include <vector>

namespace maavo::doctor {

namespace {

bool is_field_object(const mj::Value& v) {
    return v.is_object() && v.has_key("value") && v.has_key("source")
        && v.has_key("status");
}

std::string scalar_text(const mj::Value& v) {
    if (v.is_string()) return v.as_string();
    if (v.is_number()) {
        if (v.is_integer()) return std::to_string(v.as_integer());
        char buf[48];
        std::snprintf(buf, sizeof(buf), "%.6g", v.as_number());
        return buf;
    }
    if (v.is_bool()) return v.as_bool() ? "true" : "false";
    return "?";
}

void render_field(std::string& out, const std::string& indent,
                  const std::string& key, const mj::Value& f) {
    std::string value, source, status, detail;
    if (const mj::Value* v = f.find("value"); v && v->is_string()) value = v->as_string();
    if (const mj::Value* v = f.find("source"); v && v->is_string()) source = v->as_string();
    if (const mj::Value* v = f.find("status"); v && v->is_string()) status = v->as_string();
    if (const mj::Value* v = f.find("detail"); v && v->is_string()) detail = v->as_string();
    out += indent + "- " + key + ": " + (value.empty() ? "(no value)" : value);
    out += "  [" + status + "]";
    if (!source.empty()) out += "  source: " + source;
    out += "\n";
    if (!detail.empty()) out += indent + "    detail: " + detail + "\n";
}

void render_array(std::string& out, const std::string& indent, const mj::Value& arr) {
    for (const mj::Value& item : arr.items()) {
        if (item.is_string()) {
            out += indent + "- " + item.as_string() + "\n";
        } else if (item.is_object()) {
            out += indent + "- ";
            bool first = true;
            for (const auto& kv : item.members()) {
                if (!first) out += ", ";
                first = false;
                out += kv.first + ": " + scalar_text(kv.second);
            }
            out += "\n";
        }
    }
}

void render_object(std::string& out, const std::string& indent, const mj::Value& obj) {
    for (const auto& kv : obj.members()) {
        const mj::Value& val = kv.second;
        if (is_field_object(val)) {
            render_field(out, indent, kv.first, val);
        } else if (val.is_object()) {
            out += indent + kv.first + ":\n";
            render_object(out, indent + "  ", val);
        } else if (val.is_string() || val.is_number() || val.is_bool()) {
            out += indent + "- " + kv.first + ": " + scalar_text(val) + "\n";
        } else if (val.is_array() && !val.items().empty()) {
            out += indent + kv.first + ":\n";
            render_array(out, indent + "  ", val);
        }
    }
}

} // namespace

std::string render_summary(const mj::Value& profile) {
    std::string out;

    // The verdict must appear in the first three lines.
    std::string verdict = "unknown";
    std::vector<std::string> reasons;
    if (const mj::Value* q = profile.find("measurement_quality"); q && q->is_object()) {
        if (const mj::Value* v = q->find("verdict"); v && v->is_string())
            verdict = v->as_string();
        for (const char* key : {"reasons", "unknowns"}) {
            if (const mj::Value* arr = q->find(key); arr && arr->is_array()) {
                for (const mj::Value& r : arr->items())
                    if (r.is_string()) reasons.push_back(r.as_string());
            }
        }
    }
    out += "MAAVO DOCTOR - machine profile\n";
    out += "MEASUREMENT QUALITY: " + verdict + "\n";
    if (reasons.empty())
        out += "No contamination reasons reported.\n";
    else
        out += "Reasons: " + reasons[0]
             + (reasons.size() > 1 ? " (see the JSON for the full list)" : "") + "\n";

    auto top_str = [&profile](const char* key) -> std::string {
        const mj::Value* v = profile.find(key);
        return (v && v->is_string()) ? v->as_string() : std::string("?");
    };
    out += "Profile id: " + top_str("machine_profile_id") + "\n";
    out += "Generated (UTC): " + top_str("generated_at_utc") + "\n";
    out += "Output file name: " + top_str("output_file_name") + "\n";
    out += "Target tags: ";
    if (const mj::Value* tags = profile.find("target_tags"); tags && tags->is_array()) {
        bool first = true;
        for (const mj::Value& t : tags->items()) {
            if (!first) out += ", ";
            first = false;
            out += scalar_text(t);
        }
    }
    out += "\n";
    if (const mj::Value* r = profile.find("target_tag_reason"); r && r->is_string())
        out += "Target tag reason: " + r->as_string() + "\n";
    if (const mj::Value* nt = profile.find("non_target"); nt && nt->is_bool() && nt->as_bool())
        out += "NOTE: this machine is NOT a target (RX 7800 XT / gfx1101). "
               "Numbers from this run are not comparable with plan estimates.\n";
    out += "\n";

    for (const char* section : {"measurement_quality", "os", "cpu", "ram",
                                "cpu_bandwidth", "pinned_memory", "gpu",
                                "host_gpu_bandwidth", "nvme", "power_clocks"}) {
        const mj::Value* s = profile.find(section);
        if (!s) continue;
        out += "== " + std::string(section) + " ==\n";
        if (s->is_object()) render_object(out, "", *s);
        out += "\n";
    }
    return out;
}

} // namespace maavo::doctor