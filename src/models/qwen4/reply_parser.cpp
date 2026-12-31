#include "models/qwen4/reply_parser.h"

#include <algorithm>

namespace maavo::qwen4 {

using server::ParsedToolCall;
using server::ParseEvent;
using server::convert_parameter;
using server::partial_suffix;
using server::trim_ws;

bool ReplyParser::parse_call(std::string_view body, ParsedToolCall& call) const {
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

void ReplyParser::feed(std::string_view text, std::vector<ParseEvent>& out) {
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
            section_.write(kind, std::string_view(buf_).substr(0, buf_.size() - hold), out);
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
                section_.end();
                section_.write(ParseEvent::Kind::Content, "<tool_call>" + body + "</tool_call>", out);
            }
            section_.end();
            state_ = State::Content;
        } else {
            section_.write(kind, std::string_view(buf_).substr(0, pos), out);
            section_.end();
            if (state_ == State::Reasoning) state_ = State::Content;
            else if (m == "<tool_call>") state_ = State::ToolCall;
            else state_ = State::Reasoning;
        }
        buf_.erase(0, pos + m.size());
    }
}

void ReplyParser::finish(std::vector<ParseEvent>& out) {
    if (state_ == State::ToolCall) {
        ++malformed_;
        section_.end();
        section_.write(ParseEvent::Kind::Content, "<tool_call>" + buf_, out);
    } else {
        section_.write(state_ == State::Reasoning ? ParseEvent::Kind::Reasoning : ParseEvent::Kind::Content, buf_, out);
    }
    buf_.clear();
    section_.end();
}

} // namespace maavo::qwen4
