#include "server/output_parser.h"

#include <algorithm>

namespace maavo::server {

namespace {

constexpr const char* kReplacement = "\xEF\xBF\xBD";

// Status of the UTF-8 sequence starting at s[i]: its length when valid, 0 when invalid, -1 when s ends inside a sequence
// that could still become valid.
int utf8_status(const std::string& s, std::size_t i) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    int len;
    if (c < 0x80) return 1;
    else if (c >= 0xC2 && c <= 0xDF) len = 2;
    else if (c >= 0xE0 && c <= 0xEF) len = 3;
    else if (c >= 0xF0 && c <= 0xF4) len = 4;
    else return 0;
    for (int k = 1; k < len; ++k) {
        if (i + k >= s.size()) return -1;
        const unsigned char d = static_cast<unsigned char>(s[i + k]);
        if (d < 0x80 || d > 0xBF) return 0;
        if (k == 1) {
            if (c == 0xE0 && d < 0xA0) return 0;
            if (c == 0xED && d > 0x9F) return 0;
            if (c == 0xF0 && d < 0x90) return 0;
            if (c == 0xF4 && d > 0x8F) return 0;
        }
    }
    return len;
}

bool is_ws(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }

} // namespace

std::string_view trim_ws(std::string_view s) {
    while (!s.empty() && is_ws(s.front())) s.remove_prefix(1);
    while (!s.empty() && is_ws(s.back())) s.remove_suffix(1);
    return s;
}

// Longest suffix of `s` that is a proper prefix of `marker`.
std::size_t partial_suffix(std::string_view s, std::string_view marker) {
    const std::size_t m = std::min(s.size(), marker.size() - 1);
    for (std::size_t k = m; k > 0; --k)
        if (s.compare(s.size() - k, k, marker, 0, k) == 0) return k;
    return 0;
}

void Utf8Holder::push(std::string_view bytes, std::string& out) {
    held_.append(bytes);
    std::size_t i = 0;
    while (i < held_.size()) {
        const int st = utf8_status(held_, i);
        if (st == -1) break;
        if (st == 0) { out += kReplacement; ++i; continue; }
        out.append(held_, i, static_cast<std::size_t>(st));
        i += static_cast<std::size_t>(st);
    }
    held_.erase(0, i);
}

void Utf8Holder::finish(std::string& out) {
    if (!held_.empty()) out += kReplacement;
    held_.clear();
}

StopMatcher::StopMatcher(std::vector<std::string> stops) {
    for (auto& s : stops)
        if (!s.empty()) stops_.push_back(std::move(s));
}

bool StopMatcher::push(std::string_view text, std::string& out) {
    if (stopped_) return true;
    if (stops_.empty()) { out.append(text); return false; }
    held_.append(text);
    std::size_t first = std::string::npos;
    for (const auto& s : stops_) {
        const std::size_t p = held_.find(s);
        if (p != std::string::npos && p < first) { first = p; matched_ = s; }
    }
    if (first != std::string::npos) {
        out.append(held_, 0, first);
        held_.clear();
        stopped_ = true;
        return true;
    }
    std::size_t keep = 0;
    for (const auto& s : stops_) keep = std::max(keep, partial_suffix(held_, s));
    out.append(held_, 0, held_.size() - keep);
    held_.erase(0, held_.size() - keep);
    return false;
}

void StopMatcher::finish(std::string& out) {
    if (!stopped_) out += held_;
    held_.clear();
}

mj::Value convert_parameter(const std::string& text, const std::string& type) {
    if (type.empty() || type == "string") return mj::Value::string(text);
    const std::string t(trim_ws(text));
    mj::Value v;
    std::string err;
    if (!mj::parse(t, v, err)) return mj::Value::string(text);
    const bool ok = (type == "integer" && v.is_number() && v.is_integer()) || (type == "number" && v.is_number()) ||
                    (type == "boolean" && v.is_bool()) || (type == "object" && v.is_object()) ||
                    (type == "array" && v.is_array()) || (type == "null" && v.is_null());
    return ok ? v : mj::Value::string(text);
}

void PlainParser::feed(std::string_view text, std::vector<ParseEvent>& out) {
    if (text.empty()) return;
    ParseEvent ev;
    ev.kind = ParseEvent::Kind::Content;
    ev.text.assign(text);
    out.push_back(std::move(ev));
}

void SectionWriter::write(ParseEvent::Kind kind, std::string_view text, std::vector<ParseEvent>& out) {
    if (text.empty()) return;
    std::size_t b = 0;
    if (!started_)
        while (b < text.size() && is_ws(text[b])) ++b;
    std::size_t e = text.size();
    while (e > b && is_ws(text[e - 1])) --e;
    if (e == b) {   // whitespace only: held until something follows it in the same section
        if (started_) pending_ws_.append(text.substr(b));
        return;
    }
    ParseEvent ev;
    ev.kind = kind;
    ev.text = pending_ws_;
    ev.text.append(text.substr(b, e - b));
    pending_ws_.assign(text.substr(e));
    started_ = true;
    out.push_back(std::move(ev));
}

} // namespace maavo::server
