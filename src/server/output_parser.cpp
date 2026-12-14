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

} // namespace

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

OutputParser::OutputParser(bool start_in_reasoning, ToolSchemas tools, bool plain)
    : state_(start_in_reasoning ? State::Reasoning : State::Content), tools_(std::move(tools)), plain_(plain) {}

void OutputParser::emit_text(ParseEvent::Kind kind, std::string_view text, std::vector<ParseEvent>& out) {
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

bool OutputParser::parse_call(std::string_view body, ParsedToolCall& call) const {
    static constexpr std::string_view kFn = "<function=", kParam = "<parameter=", kParamEnd = "</parameter>";
    std::size_t p = body.find(kFn);
    if (p == std::string_view::npos) return false;
    p += kFn.size();
    std::size_t e = body.find('>', p);
    if (e == std::string_view::npos) return false;
    call.name = std::string(trim_ws(body.substr(p, e - p)));
    if (call.name.empty()) return false;
    call.arguments = mj::Value::object();
    const auto tool = tools_.find(call.name);
    std::size_t cur = e + 1;
    const std::size_t fn_end = body.find("</function>", cur);
    const std::size_t limit = fn_end == std::string_view::npos ? body.size() : fn_end;
    for (;;) {
        const std::size_t k = body.find(kParam, cur);
        if (k == std::string_view::npos || k >= limit) break;
        const std::size_t ke = body.find('>', k + kParam.size());
        if (ke == std::string_view::npos) return false;
        const std::string key(trim_ws(body.substr(k + kParam.size(), ke - (k + kParam.size()))));
        std::size_t vs = ke + 1;
        const std::size_t ve = body.find(kParamEnd, vs);
        if (ve == std::string_view::npos || key.empty()) return false;
        std::string val(body.substr(vs, ve - vs));
        if (!val.empty() && val.front() == '\n') val.erase(0, 1);
        if (!val.empty() && val.back() == '\n') val.pop_back();
        std::string type;
        if (tool != tools_.end()) {
            const auto it = tool->second.find(key);
            if (it != tool->second.end()) type = it->second;
        }
        call.arguments.set(key, convert_parameter(val, type));
        cur = ve + kParamEnd.size();
    }
    return true;
}

void OutputParser::feed(std::string_view text, std::vector<ParseEvent>& out) {
    if (plain_) {
        if (!text.empty()) { ParseEvent ev; ev.kind = ParseEvent::Kind::Content; ev.text.assign(text); out.push_back(std::move(ev)); }
        return;
    }
    buf_.append(text);
    for (;;) {
        std::vector<std::string_view> markers;
        switch (state_) {
            case State::Reasoning: markers = {"</think>"}; break;
            case State::Content: markers = {"<tool_call>", "<think>"}; break;
            case State::ToolCall: markers = {"</tool_call>"}; break;
        }
        std::size_t pos = std::string::npos, which = 0;
        for (std::size_t i = 0; i < markers.size(); ++i) {
            const std::size_t p = buf_.find(markers[i]);
            if (p != std::string::npos && p < pos) { pos = p; which = i; }
        }
        const ParseEvent::Kind kind = state_ == State::Reasoning ? ParseEvent::Kind::Reasoning : ParseEvent::Kind::Content;
        if (pos == std::string::npos) {
            if (state_ == State::ToolCall) return;   // keep collecting until </tool_call>
            std::size_t hold = 0;
            for (auto m : markers) hold = std::max(hold, partial_suffix(buf_, m));
            emit_text(kind, std::string_view(buf_).substr(0, buf_.size() - hold), out);
            buf_.erase(0, buf_.size() - hold);
            return;
        }
        const std::string_view m = markers[which];
        if (state_ == State::ToolCall) {
            ParsedToolCall call;
            const std::string body = buf_.substr(0, pos);
            if (parse_call(body, call)) {
                ParseEvent ev;
                ev.kind = ParseEvent::Kind::ToolCall;
                ev.call = std::move(call);
                out.push_back(std::move(ev));
                ++n_calls_;
            } else {
                ++malformed_;
                end_section();
                emit_text(ParseEvent::Kind::Content, "<tool_call>" + body + "</tool_call>", out);
            }
            end_section();
            state_ = State::Content;
        } else {
            emit_text(kind, std::string_view(buf_).substr(0, pos), out);
            end_section();
            if (state_ == State::Reasoning) state_ = State::Content;
            else if (m == "<tool_call>") state_ = State::ToolCall;
            else state_ = State::Reasoning;
        }
        buf_.erase(0, pos + m.size());
    }
}

void OutputParser::finish(std::vector<ParseEvent>& out) {
    if (plain_) return;
    if (state_ == State::ToolCall) {
        ++malformed_;
        end_section();
        emit_text(ParseEvent::Kind::Content, "<tool_call>" + buf_, out);
    } else {
        emit_text(state_ == State::Reasoning ? ParseEvent::Kind::Reasoning : ParseEvent::Kind::Content, buf_, out);
    }
    buf_.clear();
    end_section();
}

} // namespace maavo::server
