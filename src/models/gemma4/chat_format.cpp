#include "models/gemma4/chat_format.h"

#include <algorithm>

namespace maavo::gemma4 {

namespace {

using tok::Json;
using Type = tok::Json::Type;

constexpr std::string_view kQuote = "<|\"|>", kChannel = "<|channel>", kChannelEnd = "<channel|>", kCall = "<|tool_call>", kCallEnd = "<tool_call|>";

// ---- prompt ---------------------------------------------------------------------------------------------------------------------------------------------------------

std::string quoted(std::string_view s) { return std::string(kQuote).append(s).append(kQuote); }

char ascii_lower(char c) { return c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c; }

std::string upper(std::string s) {   // the template uppercases JSON-schema type names: ASCII
    for (char& c : s) if (c >= 'a' && c <= 'z') c = static_cast<char>(c - 'a' + 'A');
    return s;
}

// Members in the order of Jinja's dictsort: by key, without regard to case.
std::vector<const std::pair<std::string, Json>*> sorted(const Json& object) {
    std::vector<const std::pair<std::string, Json>*> v;
    for (const auto& m : object.o) v.push_back(&m);
    std::stable_sort(v.begin(), v.end(), [](const auto* a, const auto* b) {
        return std::lexicographical_compare(a->first.begin(), a->first.end(), b->first.begin(), b->first.end(),
                                            [](char x, char y) { return static_cast<unsigned char>(ascii_lower(x)) < static_cast<unsigned char>(ascii_lower(y)); });
    });
    return v;
}

bool truthy(const Json* v) {
    if (!v) return false;
    switch (v->type) {
        case Type::Null: return false;
        case Type::Bool: return v->b;
        case Type::Int: return v->i != 0;
        case Type::Float: return v->d != 0;
        case Type::String: return !v->s.empty();
        case Type::Array: return !v->a.empty();
        case Type::Object: return !v->o.empty();
    }
    return false;
}

const Json* member(const Json& v, std::string_view key) { return v.is_object() ? v.find(key) : nullptr; }

std::string plain(const Json* v) { return !v ? std::string() : v->is_string() ? v->s : v->dump(); }

// JSON value -> the model's notation. quote_keys: keys inside string delimiters (tool declarations) or bare (calls and results).
std::string argument(const Json& v, bool quote_keys) {
    if (v.is_string()) return quoted(v.s);
    if (v.is_object()) {
        std::string out = "{";
        for (const auto* m : sorted(v)) {
            if (out.size() > 1) out += ',';
            out += quote_keys ? quoted(m->first) : m->first;
            out += ':' + argument(m->second, quote_keys);
        }
        return out + '}';
    }
    if (v.type == Type::Array) {
        std::string out = "[";
        for (const Json& e : v.a) {
            if (out.size() > 1) out += ',';
            out += argument(e, quote_keys);
        }
        return out + ']';
    }
    return v.dump();
}

std::string string_list(const Json& list) {
    std::string out = "[";
    for (const Json& e : list.a) {
        if (out.size() > 1) out += ',';
        out += quoted(plain(&e));
    }
    return out + ']';
}

// The JSON schema of a tool's parameters. `skip_keywords`: `properties` is a schema object itself, only its other keys are properties.
std::string parameters(const Json& properties, bool skip_keywords) {
    std::string out;
    if (!properties.is_object()) return out;
    for (const auto* m : sorted(properties)) {
        const std::string& key = m->first;
        const Json& v = m->second;
        if (skip_keywords && (key == "description" || key == "type" || key == "properties" || key == "required" || key == "nullable")) continue;
        if (!out.empty()) out += ',';
        out += key + ":{";
        const std::string type = upper(plain(member(v, "type")));
        bool comma = false;
        auto field = [&](const std::string& text) { if (comma) out += ','; comma = true; out += text; };
        if (truthy(member(v, "description"))) field("description:" + quoted(plain(member(v, "description"))));
        if (type == "STRING") {
            if (truthy(member(v, "enum"))) field("enum:" + argument(*member(v, "enum"), true));
        } else if (type == "ARRAY") {
            if (const Json* items = member(v, "items"); items && items->is_object() && truthy(items)) {
                std::string inner;
                for (const auto* im : sorted(*items)) {
                    if (im->second.is_null()) continue;
                    if (!inner.empty()) inner += ',';
                    if (im->first == "properties") inner += "properties:{" + parameters(im->second, false) + '}';
                    else if (im->first == "required") inner += "required:" + string_list(im->second);
                    else if (im->first == "type") {
                        Json t = im->second;
                        if (t.is_string()) t.s = upper(t.s);
                        for (Json& e : t.a) e.s = upper(e.s);
                        inner += "type:" + argument(t, true);
                    } else inner += im->first + ':' + argument(im->second, true);
                }
                field("items:{" + inner + '}');
            }
        }
        if (truthy(member(v, "nullable"))) field("nullable:true");
        if (type == "OBJECT") {
            if (const Json* p = member(v, "properties"); p && p->is_object()) field("properties:{" + parameters(*p, false) + '}');
            else field("properties:{" + parameters(v, true) + '}');
            if (truthy(member(v, "required"))) field("required:" + string_list(*member(v, "required")));
        }
        field("type:" + quoted(type) + '}');
    }
    return out;
}

std::string declaration(const Json& tool) {
    const Json& fn = *tool.find("function");
    std::string out = "declaration:" + plain(fn.find("name")) + "{description:" + quoted(plain(fn.find("description")));
    if (const Json* p = fn.find("parameters"); truthy(p)) {
        out += ",parameters:{";
        if (truthy(member(*p, "properties"))) out += "properties:{" + parameters(*member(*p, "properties"), false) + "},";
        if (truthy(member(*p, "required"))) out += "required:" + string_list(*member(*p, "required")) + ',';
        if (truthy(member(*p, "type"))) out += "type:" + quoted(upper(plain(member(*p, "type")))) + '}';
    }
    return tok::strip(out + '}');
}

// Removes the thought channels that a client sent back inside the text of an assistant message.
std::string without_thoughts(std::string_view text) {
    std::string out;
    for (;;) {
        const std::size_t end = text.find(kChannelEnd);
        const std::string_view part = text.substr(0, end);
        out += part.substr(0, part.find(kChannel));
        if (end == std::string_view::npos) return tok::strip(out);
        text.remove_prefix(end + kChannelEnd.size());
    }
}

// The text of a message; a client may send it in parts, and the template trims each of them.
std::string message_text(const tok::ChatMessage& m) {
    const bool model = m.role == "assistant";
    if (m.part_ends.empty()) return model ? without_thoughts(m.content) : tok::strip(m.content);
    std::string out;
    std::size_t begin = 0;
    for (const std::size_t end : m.part_ends) {
        const std::string part = m.content.substr(begin, end - begin);
        out += model ? without_thoughts(part) : tok::strip(part);
        begin = end;
    }
    return out;
}

std::string system_text(const tok::ChatMessage& m) {   // the system message puts a space after each part
    if (m.part_ends.empty()) return tok::strip(m.content);
    std::string out;
    std::size_t begin = 0;
    for (const std::size_t end : m.part_ends) { out += tok::strip(m.content.substr(begin, end - begin)) + ' '; begin = end; }
    return out;
}

std::string tool_response(const std::string& name, const std::string& text) { return "<|tool_response>response:" + name + "{value:" + quoted(text) + "}<tool_response|>"; }

bool render_text(const tok::ChatRequest& req, server::RenderedPrompt& out, std::string& error) {
    const bool think = req.enable_thinking == tok::Tri::True, preserve = req.preserve_thinking == tok::Tri::True;
    std::vector<const tok::ChatMessage*> msgs;
    for (const tok::ChatMessage& m : req.messages) {
        if (!m.content_plain_text) { error = "this engine takes text only"; return false; }
        if (m.role != "system" && m.role != "developer" && m.role != "user" && m.role != "assistant" && m.role != "tool") {
            error = "Unexpected message role " + m.role + ". Supported roles are system, developer, user, assistant and tool.";
            return false;
        }
        if (m.role == "tool") {   // the template leaves out a result that does not follow its call, without a word
            const tok::ChatMessage* caller = nullptr;
            for (std::size_t k = msgs.size(); k > 0 && !caller; --k) if (msgs[k - 1]->role != "tool") caller = msgs[k - 1];
            if (!caller || caller->role != "assistant" || caller->tool_calls.empty()) { error = "a tool message must follow the assistant message with the tool call"; return false; }
        }
        msgs.push_back(&m);
    }
    std::string& s = out.text;
    s = "<bos>";
    const bool system = !msgs.empty() && (msgs[0]->role == "system" || msgs[0]->role == "developer");
    if (think || system || !req.tools.empty()) {
        s += "<|turn>system\n";
        if (think) s += "<|think|>\n";
        if (system) { s += system_text(*msgs[0]); msgs.erase(msgs.begin()); }
        for (const Json& t : req.tools) s += "<|tool>" + declaration(t) + "<tool|>";
        s += "<turn|>\n";
    }
    std::ptrdiff_t last_user = -1;
    for (std::size_t i = 0; i < msgs.size(); ++i) if (msgs[i]->role == "user") last_user = static_cast<std::ptrdiff_t>(i);

    enum class Last { Text, Call, Response } last = Last::Text;   // what the previous message ended with
    std::string previous_role;                                    // of the last message that is not a tool result
    for (std::size_t i = 0; i < msgs.size(); ++i) {
        const tok::ChatMessage& m = *msgs[i];
        if (m.role == "tool") continue;   // rendered with the call it answers
        last = Last::Text;
        const bool model = m.role == "assistant";
        if (!(model && previous_role == "assistant")) s += "<|turn>" + (model ? "model" : m.role == "developer" ? "system" : m.role) + '\n';
        if (!m.reasoning_content.empty() && (static_cast<std::ptrdiff_t>(i) > last_user || (preserve && !m.tool_calls.empty())))
            s += std::string(kChannel) + "thought\n" + m.reasoning_content + '\n' + std::string(kChannelEnd);
        for (const tok::ChatToolCall& c : m.tool_calls) {
            if (!c.arguments.is_object() && !c.arguments.is_null()) { error = "tool call arguments must be a JSON object"; return false; }
            const std::string args = c.arguments.is_object() ? argument(c.arguments, false) : std::string("{}");
            s += std::string(kCall) + "call:" + c.name + args + std::string(kCallEnd);
            last = Last::Call;
        }
        bool answered = false;
        for (std::size_t k = i + 1; !m.tool_calls.empty() && k < msgs.size() && msgs[k]->role == "tool"; ++k) {
            const tok::ChatMessage& r = *msgs[k];
            std::string name = r.name.empty() ? "unknown" : r.name;
            for (const tok::ChatToolCall& c : m.tool_calls)
                if (c.has_id == r.has_tool_call_id && c.id == r.tool_call_id) name = c.name;
            s += tool_response(name, r.content);
            answered = true;
            last = Last::Response;
        }
        const std::string text = message_text(m);
        s += text;
        const tok::ChatMessage* next = nullptr;
        for (std::size_t k = i + 1; k < msgs.size() && !next; ++k) if (msgs[k]->role != "tool") next = msgs[k];
        const bool goes_on = model && next && next->role == "assistant" && (m.tool_calls.empty() || answered);
        if (last == Last::Call && !answered) s += "<|tool_response>";
        else if (!goes_on && !(answered && tok::strip(text).empty() && !next)) s += "<turn|>\n";
        previous_role = m.role;
    }
    if (!req.add_generation_prompt) return true;
    if (last == Last::Text) {
        s += "<|turn>model\n";
        if (!think) s += std::string(kChannel) + "thought\n" + std::string(kChannelEnd);
    } else if (last == Last::Response && s.ends_with("<turn|>\n")) {
        // Text after the tool results closed the turn. The template opens no new one; llama.cpp does it here, but not with thinking on.
        s += think ? std::string(kChannel) + "thought\n" : std::string("<|turn>model\n");
        out.in_reasoning = think;
    } else if (last == Last::Response && think) {
        s += std::string(kChannel) + "thought\n";
        out.in_reasoning = true;
    }
    return true;
}

// ---- reply ----------------------------------------------------------------------------------------------------------------------------------------------------------

// Recursive reader of the model's value notation.
class ValueReader {
public:
    explicit ValueReader(std::string_view s) : s_(s) {}
    bool object(mj::Value& out, int depth = 0) {
        out = mj::Value::object();
        if (depth > 64 || !eat("{")) return false;
        space();
        if (eat("}")) return true;
        for (;;) {
            std::string key;
            mj::Value v;
            if (!read_key(key)) return false;
            space();
            if (!value(v, depth + 1)) return false;
            out.set(key, std::move(v));
            space();
            if (eat("}")) return true;
            if (!eat(",")) return false;
            space();
        }
    }
    bool at_end() { space(); return s_.empty(); }

private:
    void space() { while (!s_.empty() && (s_[0] == ' ' || s_[0] == '\n' || s_[0] == '\t' || s_[0] == '\r')) s_.remove_prefix(1); }
    bool eat(std::string_view t) { if (!s_.starts_with(t)) return false; s_.remove_prefix(t.size()); return true; }
    bool until(std::string_view end, std::string& out) {
        const std::size_t p = s_.find(end);
        if (p == std::string_view::npos) return false;
        out.assign(s_.substr(0, p));
        s_.remove_prefix(p + end.size());
        return true;
    }
    bool read_key(std::string& key) {   // bare in the template; the model sometimes quotes one
        for (std::string_view q : {kQuote, std::string_view("\""), std::string_view("'")})
            if (eat(q)) return until(q, key) && eat(":");
        if (!until(":", key)) return false;
        while (!key.empty() && key.back() == ' ') key.pop_back();
        return !key.empty() && key.find('}') == std::string::npos;
    }
    bool value(mj::Value& out, int depth) {
        if (depth > 64 || s_.empty()) return false;
        if (eat(kQuote)) { std::string t; if (!until(kQuote, t)) return false; out = mj::Value::string(std::move(t)); return true; }
        if (s_[0] == '{') return object(out, depth);
        if (eat("[")) {
            out = mj::Value::array();
            space();
            if (eat("]")) return true;
            for (;;) {
                mj::Value v;
                if (!value(v, depth + 1)) return false;
                out.push_back(std::move(v));
                space();
                if (eat("]")) return true;
                if (!eat(",")) return false;
                space();
            }
        }
        const std::size_t n = std::min(s_.find_first_of(",}] \n\t\r"), s_.size());   // a number, true, false or null: as in JSON
        std::string err;
        if (n == 0 || s_[0] == '"' || !mj::parse(std::string(s_.substr(0, n)), out, err)) return false;
        s_.remove_prefix(n);
        return true;
    }
    std::string_view s_;
};

class ReplyParser final : public server::OutputParser {
public:
    explicit ReplyParser(bool in_reasoning) : state_(in_reasoning ? State::Reasoning : State::Content) {}

    void feed(std::string_view text, std::vector<server::ParseEvent>& out) override {
        buf_.append(text);
        while (step(out)) {}
    }
    void finish(std::vector<server::ParseEvent>& out) override {
        if (state_ == State::Call) bad_call(std::string(kCall) + buf_, out);
        else if (state_ != State::ChannelName) section_.write(kind(), buf_, out);
        buf_.clear();
        section_.end();
    }
    int malformed() const override { return malformed_; }
    int tool_calls() const override { return calls_; }

private:
    enum class State { Content, ChannelName, Reasoning, Call };
    server::ParseEvent::Kind kind() const { return state_ == State::Reasoning ? server::ParseEvent::Kind::Reasoning : server::ParseEvent::Kind::Content; }

    void bad_call(const std::string& raw, std::vector<server::ParseEvent>& out) {   // never dropped silently: the client gets the text
        ++malformed_;
        section_.end();
        section_.write(server::ParseEvent::Kind::Content, raw, out);
    }
    void enter(State s) { section_.end(); state_ = s; }
    void resume() { if (before_call_ == State::Reasoning) state_ = State::Reasoning; else enter(State::Content); }   // a call inside the reasoning does not end it

    // Handles the next marker in buf_. false: more text is needed.
    bool step(std::vector<server::ParseEvent>& out) {
        if (state_ == State::ChannelName) {   // <|channel>thought\n: any other name is not a channel, only the marker is dropped
            constexpr std::string_view name = "thought";
            const std::size_t n = std::min(buf_.size(), name.size());
            if (buf_.compare(0, n, name.substr(0, n)) != 0) { state_ = State::Content; return true; }
            if (n < name.size()) return false;
            buf_.erase(0, n);
            state_ = State::Reasoning;
            return true;
        }
        if (state_ == State::Call) {
            const std::size_t end = call_end();
            if (end == std::string::npos) return false;
            const std::string body = buf_.substr(0, end);
            buf_.erase(0, end + kCallEnd.size());
            server::ParseEvent ev;
            ev.kind = server::ParseEvent::Kind::ToolCall;
            if (read_call(body, ev.call)) { out.push_back(std::move(ev)); ++calls_; }
            else { bad_call(std::string(kCall) + body + std::string(kCallEnd), out); section_.end(); }
            resume();
            return true;
        }
        std::size_t at = std::string::npos;
        std::string_view marker;
        std::size_t hold = 0;
        for (std::string_view m : {kChannel, kChannelEnd, kCall}) {
            if (state_ == State::Reasoning && m == kChannel) continue;
            const std::size_t p = buf_.find(m);
            if (p < at) { at = p; marker = m; }
            hold = std::max(hold, server::partial_suffix(buf_, m));
        }
        if (at == std::string::npos) {
            section_.write(kind(), std::string_view(buf_).substr(0, buf_.size() - hold), out);
            buf_.erase(0, buf_.size() - hold);
            return false;
        }
        section_.write(kind(), std::string_view(buf_).substr(0, at), out);
        buf_.erase(0, at + marker.size());
        if (marker == kCall) { before_call_ = state_; if (state_ == State::Reasoning) state_ = State::Call; else enter(State::Call); }
        else if (marker == kChannel) enter(State::ChannelName);
        else if (state_ == State::Reasoning) enter(State::Content);   // <channel|> in the text: a stray end marker, dropped
        return true;
    }
    // The end marker outside of a string value.
    std::size_t call_end() const {
        bool in_string = false;
        for (std::size_t p = 0; p < buf_.size(); ++p) {
            if (buf_[p] != '<') continue;
            if (buf_.compare(p, kQuote.size(), kQuote) == 0) { in_string = !in_string; p += kQuote.size() - 1; }
            else if (!in_string && buf_.compare(p, kCallEnd.size(), kCallEnd) == 0) return p;
        }
        return std::string::npos;
    }
    static bool read_call(std::string_view body, server::ParsedToolCall& call) {
        if (!body.starts_with("call:")) return false;
        const std::size_t brace = body.find('{');
        if (brace == std::string_view::npos) return false;
        call.name = tok::strip(std::string(body.substr(5, brace - 5)));
        ValueReader r(body.substr(brace));
        return !call.name.empty() && r.object(call.arguments) && r.at_end();
    }

    State state_, before_call_ = State::Content;
    std::string buf_;
    server::SectionWriter section_;
    int malformed_ = 0, calls_ = 0;
};

class Format final : public server::ChatFormat {
    bool render(const tok::ChatRequest& req, server::RenderedPrompt& out, std::string& error) const override {
        out = {};
        return render_text(req, out, error);
    }
    std::unique_ptr<server::OutputParser> reply_parser(bool in_reasoning, server::ToolSchemas) const override { return std::make_unique<ReplyParser>(in_reasoning); }   // the values carry their types
};

} // namespace

const server::ChatFormat& chat_format() {
    static const Format f;
    return f;
}

} // namespace maavo::gemma4
