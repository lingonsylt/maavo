// See chat_template.h.
#include "core/tokenizer/chat_template.h"

#include <algorithm>
#include <cfloat>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "core/tokenizer/unicode.h"

namespace maavo::tok {

// ---------------------------------------------------------------------------
// JSON
// ---------------------------------------------------------------------------

const Json* Json::find(std::string_view key) const {
    if (type != Type::Object) return nullptr;
    for (const auto& kv : o) {
        if (kv.first == key) return &kv.second;
    }
    return nullptr;
}

namespace {

// a float as Python's repr() writes it (llama.cpp common/jinja/value.cpp float_repr)
std::string float_repr(double val) {
    if (!std::isfinite(val)) return std::isnan(val) ? "nan" : val < 0 ? "-inf" : "inf";
    const double mag = std::fabs(val);
    int exp2 = 0;
    const bool is_pow2 = std::frexp(mag, &exp2) == 0.5;
    std::string digits;
    int exp10 = 0;
    for (int prec = mag < DBL_MIN ? 0 : DBL_DIG - 1; digits.empty(); prec++) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%.*e", prec, mag);
        const char* e = std::strchr(buf, 'e');
        std::string d(buf, e - buf);
        d.erase(std::remove_if(d.begin(), d.end(), [](char c) { return c < '0' || c > '9'; }), d.end());
        exp10 = std::atoi(e + 1);
        const auto reads_back = [&](const std::string& cand) {
            return std::strtod((cand + "e" + std::to_string(exp10 - prec)).c_str(), nullptr) == mag;
        };
        if (prec == 16 || reads_back(d)) {
            digits = d;
        } else if (is_pow2 && d.back() != '9') {
            d.back()++;
            if (reads_back(d)) digits = d;
        }
    }
    while (digits.size() > 1 && digits.back() == '0') digits.pop_back();
    const int n = static_cast<int>(digits.size());
    const int point = exp10 + 1;
    std::string out = std::signbit(val) ? "-" : "";
    if (point > -4 && point <= 16) {
        if (point <= 0) out += "0." + std::string(-point, '0') + digits;
        else if (point >= n) out += digits + std::string(point - n, '0') + ".0";
        else out += digits.substr(0, point) + "." + digits.substr(point);
    } else {
        char buf[16];
        std::snprintf(buf, sizeof(buf), "e%c%02d", exp10 < 0 ? '-' : '+', std::abs(exp10));
        out += digits.substr(0, 1) + (n > 1 ? "." + digits.substr(1) : "") + buf;
    }
    return out;
}

std::string float_json(double v) {
    if (std::isnan(v)) return "NaN";
    if (std::isinf(v)) return v < 0 ? "-Infinity" : "Infinity";
    return float_repr(v);
}

void dump_string(const std::string& s, std::string& out) {
    out.push_back('"');
    for (const char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned char>(c));
                    out += buf;
                } else {
                    out.push_back(c);
                }
        }
    }
    out.push_back('"');
}

void dump_json(const Json& j, std::string& out, int depth) {
    switch (j.type) {
        case Json::Type::Null: out += "null"; break;
        case Json::Type::Bool: out += j.b ? "true" : "false"; break;
        case Json::Type::Int: out += std::to_string(j.i); break;
        case Json::Type::Float: out += float_json(j.d); break;
        case Json::Type::String: dump_string(j.s, out); break;
        case Json::Type::Array:
            out.push_back('[');
            for (std::size_t k = 0; k < j.a.size(); ++k) {
                if (k) out += ", ";
                dump_json(j.a[k], out, depth + 1);
            }
            out.push_back(']');
            break;
        case Json::Type::Object:
            out.push_back('{');
            for (std::size_t k = 0; k < j.o.size(); ++k) {
                if (k) out += ", ";
                dump_string(j.o[k].first, out);
                out += ": ";
                dump_json(j.o[k].second, out, depth + 1);
            }
            out.push_back('}');
            break;
    }
}

struct JsonParser {
    std::string_view s;
    std::size_t p = 0;
    std::string err;
    int depth = 0;

    bool fail(const std::string& m) {
        if (err.empty()) err = m + " at offset " + std::to_string(p);
        return false;
    }
    void ws() {
        while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\n' || s[p] == '\r')) ++p;
    }
    bool lit(const char* w) {
        const std::size_t n = std::strlen(w);
        if (s.compare(p, n, w) != 0) return fail("invalid literal");
        p += n;
        return true;
    }
    static void put_utf8(std::uint32_t c, std::string& out) { append_utf8(c, out); }
    bool hex4(std::uint32_t& v) {
        if (p + 4 > s.size()) return fail("truncated \\u escape");
        v = 0;
        for (int k = 0; k < 4; ++k) {
            const char c = s[p + k];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= c - '0';
            else if (c >= 'a' && c <= 'f') v |= c - 'a' + 10;
            else if (c >= 'A' && c <= 'F') v |= c - 'A' + 10;
            else return fail("bad hex digit");
        }
        p += 4;
        return true;
    }
    bool str(std::string& out) {
        if (p >= s.size() || s[p] != '"') return fail("expected string");
        ++p;
        while (true) {
            if (p >= s.size()) return fail("unterminated string");
            const unsigned char c = static_cast<unsigned char>(s[p++]);
            if (c == '"') return true;
            if (c < 0x20) return fail("control character in string");
            if (c != '\\') { out.push_back(static_cast<char>(c)); continue; }
            if (p >= s.size()) return fail("truncated escape");
            const char e = s[p++];
            switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    std::uint32_t v;
                    if (!hex4(v)) return false;
                    if (v >= 0xD800 && v <= 0xDBFF) {
                        if (s.compare(p, 2, "\\u") != 0) return fail("unpaired surrogate");
                        p += 2;
                        std::uint32_t lo;
                        if (!hex4(lo)) return false;
                        if (lo < 0xDC00 || lo > 0xDFFF) return fail("bad low surrogate");
                        v = 0x10000 + ((v - 0xD800) << 10) + (lo - 0xDC00);
                    } else if (v >= 0xDC00 && v <= 0xDFFF) {
                        return fail("unpaired surrogate");
                    }
                    put_utf8(v, out);
                    break;
                }
                default: return fail("bad escape");
            }
        }
    }
    bool value(Json& j) {
        if (++depth > 256) return fail("nesting too deep");
        ws();
        if (p >= s.size()) return fail("unexpected end of input");
        const char c = s[p];
        bool ok = false;
        if (c == '{') {
            ++p;
            j.type = Json::Type::Object;
            ws();
            if (p < s.size() && s[p] == '}') { ++p; ok = true; }
            else {
                ok = true;
                while (true) {
                    ws();
                    std::string key;
                    if (!str(key)) { ok = false; break; }
                    ws();
                    if (p >= s.size() || s[p] != ':') { ok = fail("expected ':'"); break; }
                    ++p;
                    Json v;
                    if (!value(v)) { ok = false; break; }
                    bool replaced = false;
                    for (auto& kv : j.o) {
                        if (kv.first == key) { kv.second = std::move(v); replaced = true; break; }  // last duplicate wins
                    }
                    if (!replaced) j.o.emplace_back(std::move(key), std::move(v));
                    ws();
                    if (p < s.size() && s[p] == ',') { ++p; continue; }
                    if (p < s.size() && s[p] == '}') { ++p; break; }
                    ok = fail("expected ',' or '}'");
                    break;
                }
            }
        } else if (c == '[') {
            ++p;
            j.type = Json::Type::Array;
            ws();
            if (p < s.size() && s[p] == ']') { ++p; ok = true; }
            else {
                ok = true;
                while (true) {
                    Json v;
                    if (!value(v)) { ok = false; break; }
                    j.a.push_back(std::move(v));
                    ws();
                    if (p < s.size() && s[p] == ',') { ++p; continue; }
                    if (p < s.size() && s[p] == ']') { ++p; break; }
                    ok = fail("expected ',' or ']'");
                    break;
                }
            }
        } else if (c == '"') {
            j.type = Json::Type::String;
            ok = str(j.s);
        } else if (c == 't') {
            j.type = Json::Type::Bool; j.b = true; ok = lit("true");
        } else if (c == 'f') {
            j.type = Json::Type::Bool; j.b = false; ok = lit("false");
        } else if (c == 'n') {
            j.type = Json::Type::Null; ok = lit("null");
        } else if (c == '-' || (c >= '0' && c <= '9')) {
            const std::size_t b = p;
            bool is_float = false;
            if (s[p] == '-') ++p;
            if (p >= s.size() || !(s[p] >= '0' && s[p] <= '9')) return fail("bad number");
            if (s[p] == '0') ++p;
            else while (p < s.size() && s[p] >= '0' && s[p] <= '9') ++p;
            if (p < s.size() && s[p] == '.') {
                is_float = true;
                ++p;
                if (p >= s.size() || !(s[p] >= '0' && s[p] <= '9')) return fail("bad number");
                while (p < s.size() && s[p] >= '0' && s[p] <= '9') ++p;
            }
            if (p < s.size() && (s[p] == 'e' || s[p] == 'E')) {
                is_float = true;
                ++p;
                if (p < s.size() && (s[p] == '+' || s[p] == '-')) ++p;
                if (p >= s.size() || !(s[p] >= '0' && s[p] <= '9')) return fail("bad number");
                while (p < s.size() && s[p] >= '0' && s[p] <= '9') ++p;
            }
            const std::string num(s.substr(b, p - b));
            if (!is_float) {
                errno = 0;
                char* end = nullptr;
                const long long v = std::strtoll(num.c_str(), &end, 10);
                if (errno == 0) { j.type = Json::Type::Int; j.i = v; ok = true; }
                else is_float = true;  // beyond int64: kept as a double (not exact)
            }
            if (is_float) {
                j.type = Json::Type::Float;
                j.d = std::strtod(num.c_str(), nullptr);
                ok = true;
            }
        } else {
            ok = fail("unexpected character");
        }
        --depth;
        return ok;
    }
};

} // namespace

std::string Json::dump() const {
    std::string out;
    dump_json(*this, out, 0);
    return out;
}

bool Json::parse(std::string_view text, Json& out, std::string& error) {
    JsonParser jp;
    jp.s = text;
    out = Json();
    if (!jp.value(out)) { error = jp.err; return false; }
    jp.ws();
    if (jp.p != text.size()) { error = "trailing characters after JSON value at offset " + std::to_string(jp.p); return false; }
    return true;
}

// ---------------------------------------------------------------------------
// request parsing (common_chat_msgs_parse_oaicompat / common_chat_tools_parse_oaicompat)
// ---------------------------------------------------------------------------

namespace {

constexpr const char* kImage = "<|vision_start|><|image_pad|><|vision_end|>";
constexpr const char* kVideo = "<|vision_start|><|video_pad|><|vision_end|>";
constexpr const char* kAudio = "<|audio_start|><|audio_pad|><|audio_end|>";

bool parse_message(const Json& m, ChatMessage& msg, std::string& err) {
    if (!m.is_object()) { err = "message is not an object"; return false; }
    const Json* role = m.find("role");
    if (!role) { err = "Missing 'role' in message"; return false; }
    if (!role->is_string()) { err = "'role' must be a string"; return false; }
    msg.role = role->s;
    const Json* content = m.find("content");
    const Json* tool_calls = m.find("tool_calls");
    if (content) {
        if (content->is_string()) {
            msg.content = content->s;
        } else if (content->type == Json::Type::Array) {
            for (const Json& part : content->a) {
                const Json* type = part.find("type");
                if (!type || !type->is_string()) { err = "Missing content part type"; return false; }
                const std::string& t = type->s;
                if (t == "text") {
                    const Json* text = part.find("text");
                    if (!text || !text->is_string()) { err = "text content part without a string 'text'"; return false; }
                    msg.content += text->s;
                } else if (t == "image" || t == "image_url") {
                    msg.images.push_back(msg.content.size() + std::strlen("<|vision_start|>"));
                    msg.content += kImage; msg.content_plain_text = false;
                } else if (t == "video" || t == "video_url") {
                    msg.content += kVideo; msg.content_plain_text = false;
                } else if (t == "audio" || t == "audio_url") {
                    msg.content += kAudio; msg.content_plain_text = false;
                } else {
                    err = "Unsupported content part type: " + t;
                    return false;
                }
            }
        } else if (!content->is_null()) {
            err = "Invalid 'content' type: expected string or array";
            return false;
        }
    }
    if (tool_calls) {
        if (tool_calls->type != Json::Type::Array) { err = "'tool_calls' must be an array"; return false; }
        for (const Json& tc : tool_calls->a) {
            const Json* type = tc.find("type");
            if (!type) { err = "Missing tool call type"; return false; }
            if (!type->is_string() || type->s != "function") { err = "Unsupported tool call type"; return false; }
            const Json* fn = tc.find("function");
            if (!fn || !fn->is_object()) { err = "Missing tool call function"; return false; }
            const Json* name = fn->find("name");
            if (!name || !name->is_string()) { err = "Missing tool call name"; return false; }
            const Json* args = fn->find("arguments");
            if (!args) { err = "Missing tool call arguments"; return false; }
            ChatToolCall call;
            call.name = name->s;
            if (args->is_string()) {
                // llama.cpp parses string arguments as JSON (workaround::func_args_not_string); failure is an error.
                std::string perr;
                if (!Json::parse(args->s, call.arguments, perr)) {
                    err = "Failed to parse tool call arguments as JSON: " + perr;
                    return false;
                }
            } else {
                call.arguments = *args;
            }
            if (const Json* id = tc.find("id")) {
                if (!id->is_string()) { err = "tool call 'id' must be a string"; return false; }
                if (!id->s.empty()) { call.has_id = true; call.id = id->s; }  // empty ids are omitted
            }
            msg.tool_calls.push_back(std::move(call));
        }
    }
    if (!content && !tool_calls) { err = "Expected 'content' or 'tool_calls'"; return false; }
    if (const Json* r = m.find("reasoning_content")) {
        if (!r->is_string()) { err = "'reasoning_content' must be a string"; return false; }
        msg.reasoning_content = r->s;
    }
    if (const Json* id = m.find("tool_call_id")) {
        if (!id->is_string()) { err = "'tool_call_id' must be a string"; return false; }
        if (!id->s.empty()) { msg.has_tool_call_id = true; msg.tool_call_id = id->s; }
    }
    return true;
}

bool parse_tool(const Json& t, Json& out, std::string& err) {
    const Json* type = t.find("type");
    if (!type) { err = "Missing tool type"; return false; }
    if (!type->is_string() || type->s != "function") { err = "Unsupported tool type"; return false; }
    const Json* fn = t.find("function");
    if (!fn || !fn->is_object()) { err = "Missing tool function"; return false; }
    const Json* name = fn->find("name");
    if (!name || !name->is_string()) { err = "tool function without a string 'name'"; return false; }
    Json function;
    function.type = Json::Type::Object;
    Json jn; jn.type = Json::Type::String; jn.s = name->s;
    function.o.emplace_back("name", jn);
    Json jd; jd.type = Json::Type::String;
    if (const Json* d = fn->find("description")) {
        if (!d->is_string()) { err = "tool 'description' must be a string"; return false; }
        jd.s = d->s;
    }
    function.o.emplace_back("description", jd);
    Json params;
    if (const Json* p = fn->find("parameters")) params = *p; else params.type = Json::Type::Object;
    function.o.emplace_back("parameters", params);
    out = Json();
    out.type = Json::Type::Object;
    Json jt; jt.type = Json::Type::String; jt.s = "function";
    out.o.emplace_back("type", jt);
    out.o.emplace_back("function", function);
    return true;
}

} // namespace

bool parse_chat_request(std::string_view text, ChatRequest& out, std::string& error) {
    Json root;
    if (!Json::parse(text, root, error)) return false;
    if (!root.is_object()) { error = "request must be a JSON object"; return false; }
    out = ChatRequest();
    const Json* msgs = root.find("messages");
    if (!msgs || msgs->type != Json::Type::Array) { error = "'messages' must be an array"; return false; }
    for (const Json& m : msgs->a) {
        ChatMessage cm;
        if (!parse_message(m, cm, error)) return false;
        out.messages.push_back(std::move(cm));
    }
    if (const Json* tools = root.find("tools")) {
        if (tools->type == Json::Type::Array) {
            for (const Json& t : tools->a) {
                Json nt;
                if (!parse_tool(t, nt, error)) return false;
                out.tools.push_back(std::move(nt));
            }
        } else if (!tools->is_null()) {
            error = "'tools' must be an array";
            return false;
        }
    }
    if (const Json* v = root.find("add_generation_prompt")) {
        if (v->type != Json::Type::Bool) { error = "'add_generation_prompt' must be a boolean"; return false; }
        out.add_generation_prompt = v->b;
    }
    if (const Json* v = root.find("enable_thinking")) {
        if (v->is_null()) out.enable_thinking = Tri::None;
        else if (v->type == Json::Type::Bool) out.enable_thinking = v->b ? Tri::True : Tri::False;
        else { error = "'enable_thinking' must be a boolean or null"; return false; }
    }
    if (const Json* v = root.find("reasoning_effort")) {
        if (v->is_string()) { out.has_reasoning_effort = true; out.reasoning_effort = v->s; }
        else if (!v->is_null()) { error = "'reasoning_effort' must be a string or null"; return false; }
    }
    if (const Json* v = root.find("preserve_thinking")) {
        if (v->is_null()) out.preserve_thinking = Tri::None;
        else if (v->type == Json::Type::Bool) out.preserve_thinking = v->b ? Tri::True : Tri::False;
        else { error = "'preserve_thinking' must be a boolean or null"; return false; }
    }
    return true;
}

// ---------------------------------------------------------------------------
// rendering
// ---------------------------------------------------------------------------

namespace {

// Python str.isspace() set, as used by Jinja's trim in llama.cpp (common/jinja/string.cpp).
bool py_space(std::uint32_t cp) {
    return (cp >= 0x09 && cp <= 0x0D) || (cp >= 0x1C && cp <= 0x20) || cp == 0x85 || cp == 0xA0 || cp == 0x1680 ||
           (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000;
}

// Mirrors jinja::string::strip(true, true): invalid UTF-8 never counts as whitespace. `start`: bytes removed at the front.
std::string py_strip(const std::string& s, std::size_t* start = nullptr) {
    std::vector<std::uint32_t> cps;
    std::vector<std::size_t> starts;
    // Decode by hand so that invalid bytes stay distinguishable.
    std::size_t p = 0;
    std::vector<std::pair<std::size_t, std::size_t>> spans;  // byte range of each unit
    std::vector<char> is_ws;
    while (p < s.size()) {
        const unsigned char b = static_cast<unsigned char>(s[p]);
        std::size_t len = b < 0x80 ? 1 : (b >> 5) == 6 ? 2 : (b >> 4) == 14 ? 3 : (b >> 3) == 30 ? 4 : 0;
        std::uint32_t cp = 0;
        bool ok = len != 0 && p + len <= s.size();
        if (ok) {
            if (len == 1) cp = b;
            else {
                cp = b & (0xFF >> (len + 1));
                for (std::size_t k = 1; k < len; ++k) {
                    const unsigned char c = static_cast<unsigned char>(s[p + k]);
                    if ((c & 0xC0) != 0x80) { ok = false; break; }
                    cp = (cp << 6) | (c & 0x3F);
                }
                if (ok && ((len == 2 && cp < 0x80) || (len == 3 && cp < 0x800) || (len == 4 && (cp < 0x10000 || cp > 0x10FFFF)))) ok = false;
            }
        }
        if (!ok) { spans.emplace_back(p, 1); is_ws.push_back(0); ++p; continue; }
        spans.emplace_back(p, len);
        is_ws.push_back(py_space(cp) ? 1 : 0);
        p += len;
    }
    std::size_t a = 0, z = spans.size();
    while (a < z && is_ws[a]) ++a;
    while (z > a && is_ws[z - 1]) --z;
    if (a == z) return std::string();
    const std::size_t b0 = spans[a].first;
    if (start) *start = b0;
    const std::size_t b1 = spans[z - 1].first + spans[z - 1].second;
    return s.substr(b0, b1 - b0);
}

bool in_set(const std::string& v, std::initializer_list<const char*> set) {
    for (const char* c : set) if (v == c) return true;
    return false;
}

void render_tool_calls(const std::vector<ChatToolCall>& calls, std::string& out) {
    for (const ChatToolCall& c : calls) {
        out += "<tool_call>\n<function=" + c.name + ">\n";
        if (c.arguments.type == Json::Type::Object) {
            for (const auto& kv : c.arguments.o) {
                out += "<parameter=" + kv.first + ">\n";
                out += kv.second.type == Json::Type::String ? kv.second.s : kv.second.dump();
                out += "\n</parameter>\n";
            }
        }
        out += "</function>\n</tool_call>";
    }
}

} // namespace

bool render_chat(const ChatRequest& req, std::string& out, std::string& error, std::vector<ImageSlot>* images) {
    out.clear();
    if (images) images->clear();
    // enable_thinking / reasoning_effort / effort (template lines 94-114)
    if (req.has_reasoning_effort && !in_set(req.reasoning_effort, {"xhigh", "high", "low", "off"})) {
        error = "Unexpected reasoning effort " + req.reasoning_effort + ". Supported efforts are xhigh, high, low and off.";
        return false;
    }
    std::string effort;
    if (req.enable_thinking == Tri::None) {
        effort = req.has_reasoning_effort ? req.reasoning_effort : "high";
    } else if (req.enable_thinking == Tri::True) {
        if (req.has_reasoning_effort && req.reasoning_effort == "off") {
            error = "Conflicting thinking settings: enable_thinking=true with reasoning_effort=off.";
            return false;
        }
        effort = req.has_reasoning_effort ? req.reasoning_effort : "high";
    } else {
        if (req.has_reasoning_effort && req.reasoning_effort != "off") {
            error = "Conflicting thinking settings: enable_thinking=false with reasoning_effort=" + req.reasoning_effort + ".";
            return false;
        }
        effort = "off";
    }
    const bool preserve_thinking = req.preserve_thinking != Tri::False;

    out += "<|im_start|>system\nReasoning effort is set to " + effort + ".";
    if (!req.tools.empty()) {
        out += "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
               "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
        for (const Json& t : req.tools) {
            out += t.dump();
            out += "\n";
        }
        out += "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
               "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n"
               "</function>\n</tool_call>";
    }
    out += "<|im_end|>\n";

    // Tool-result ordering (template lines 126-174).
    std::vector<const ChatMessage*> ordered;
    {
        std::vector<std::string> call_ids;
        struct Pending { long position; const ChatMessage* message; };
        std::vector<Pending> pending;
        bool unresolved = false;
        const std::size_t n = req.messages.size();
        for (std::size_t idx = 0; idx <= n; ++idx) {
            const ChatMessage* m = idx < n ? &req.messages[idx] : nullptr;
            if (!m || m->role != "tool") {
                if (!unresolved) {
                    std::stable_sort(pending.begin(), pending.end(),
                                     [](const Pending& a, const Pending& b) { return a.position < b.position; });
                }
                for (const Pending& p : pending) ordered.push_back(p.message);
                pending.clear();
                unresolved = false;
                if (m) {
                    if (m->role == "assistant") {
                        call_ids.clear();
                        for (const ChatToolCall& c : m->tool_calls) if (c.has_id) call_ids.push_back(c.id);
                    }
                    ordered.push_back(m);
                }
            } else {
                if (!m->content_plain_text) unresolved = true;
                long position = -1;
                if (m->has_tool_call_id) {
                    for (std::size_t k = 0; k < call_ids.size(); ++k) {
                        if (call_ids[k] == m->tool_call_id) { position = static_cast<long>(k); break; }
                    }
                }
                if (position < 0) unresolved = true;
                pending.push_back({position, m});
            }
        }
    }

    long last_user = -1;
    if (!preserve_thinking) {
        for (std::size_t k = 0; k < ordered.size(); ++k) if (ordered[k]->role == "user") last_user = static_cast<long>(k);
    }

    std::vector<int> first_image;   // per message of the request: how many images come before it
    int n_images = 0;
    for (const ChatMessage& m : req.messages) { first_image.push_back(n_images); n_images += static_cast<int>(m.images.size()); }
    // Notes the images of m, whose content (without its first `cut` bytes) is about to be appended to `out`.
    auto note_images = [&](const ChatMessage& m, std::size_t cut) {
        if (!images) return;
        int n = first_image[static_cast<std::size_t>(&m - req.messages.data())];
        for (const std::size_t at : m.images) images->push_back({out.size() + at - cut, n++});
    };

    for (std::size_t k = 0; k < ordered.size(); ++k) {
        const ChatMessage& m = *ordered[k];
        const std::string role = m.role == "developer" ? "system" : m.role;
        if (role == "system" || role == "user") {
            out += "<|im_start|>" + role + "\n";
            note_images(m, 0);
            out += m.content + "<|im_end|>\n";
        } else if (role == "assistant") {
            std::string reasoning;
            if (!preserve_thinking && static_cast<long>(k) < last_user) reasoning.clear();
            else if (!m.reasoning_content.empty()) reasoning = py_strip(m.reasoning_content);
            std::size_t cut = 0;
            const std::string content = py_strip(m.content, &cut);
            out += "<|im_start|>assistant\n<think>" + reasoning + "</think>";
            note_images(m, cut);
            out += content;
            for (const ChatToolCall& c : m.tool_calls) {
                if (c.arguments.type != Json::Type::Object && c.arguments.type != Json::Type::Null) {
                    error = "Unexpected argument types. Expected dict.";
                    return false;
                }
            }
            render_tool_calls(m.tool_calls, out);
            out += "<|im_end|>\n";
        } else if (role == "tool") {
            out += "<|im_start|>tool\n";
            note_images(m, 0);
            out += m.content + "\n<|im_end|>\n";
        } else {
            error = "Unexpected message role " + m.role + ". Supported roles are system, developer, user, assistant and tool.";
            return false;
        }
    }
    if (req.add_generation_prompt) {
        out += "<|im_start|>assistant\n<think>";
        if (effort == "off") out += "</think>";
    }
    return true;
}

} // namespace maavo::tok
