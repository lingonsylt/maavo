#include "server/api.h"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <mutex>
#include <optional>
#include <random>
#include <stdexcept>

#include "core/image_ids.h"
#include "core/json.h"
#include "platform/platform.h"
#include "server/image_input.h"
#include "server/output_parser.h"

namespace maavo::server {

namespace {

using mj::Value;

// ---------------------------------------------------------------------------------------------------------------------
// small helpers
// ---------------------------------------------------------------------------------------------------------------------

Value S(std::string s) { return Value::string(std::move(s)); }
Value I(long long i) { return Value::integer(i); }
Value B(bool b) { return Value::boolean(b); }
Value O() { return Value::object(); }
Value A() { return Value::array(); }

std::string fmt_double(double d) {
    char buf[64];
    std::snprintf(buf, sizeof buf, "%g", d);
    return buf;
}

std::string make_id(const char* prefix) {
    static std::mutex mu;
    static std::mt19937_64 rng(static_cast<std::uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count()) ^ 0x9E3779B97F4A7C15ull);
    std::uint64_t a, b;
    {
        std::lock_guard<std::mutex> lk(mu);
        a = rng();
        b = rng();
    }
    char buf[40];
    std::snprintf(buf, sizeof buf, "%016llx%08llx", static_cast<unsigned long long>(a), static_cast<unsigned long long>(b & 0xffffffffull));
    return std::string(prefix) + buf;
}

long long epoch_now() {
    return std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count();
}

struct ApiError {
    int status = 400;
    std::string type = "invalid_request_error";
    std::string code;
    std::string message;
};

constexpr const char* kAnyModel = "auto";   // the model name that means "the loaded one"

[[noreturn]] void fail(int status, std::string message, std::string code = "", std::string type = "invalid_request_error") {
    throw ApiError{status, std::move(type), std::move(code), std::move(message)};
}

// M13: /metrics and /cancel need no API key, so they answer only programs on this machine: no other host, no web page (browsers send Origin with cross-site
// requests, and a site whose name was pointed at 127.0.0.1 shows in Host).
void local_programs_only(const HttpRequest& req) {
    std::string host = req.header("host");
    host = host.substr(0, host.rfind(':'));
    if (req.peer.rfind("127.", 0) != 0 || !req.header("origin").empty() || (host != "127.0.0.1" && host != "localhost"))
        fail(403, req.path + " is only for programs on this machine", "forbidden");
}

const Value* get(const Value& o, const char* key) { return o.is_object() ? o.find(key) : nullptr; }
const Value* get_nonnull(const Value& o, const char* key) {
    const Value* v = get(o, key);
    return v && !v->is_null() ? v : nullptr;
}

std::optional<double> get_number(const Value& o, const char* key) {
    const Value* v = get_nonnull(o, key);
    if (!v) return std::nullopt;
    if (!v->is_number()) fail(400, std::string("'") + key + "' must be a number", "invalid_type");
    return v->as_number();
}

enum class Api { OpenAIChat, OpenAICompletion, Anthropic };

// A request after validation and translation, ready to run.
struct Prepared {
    Api api = Api::OpenAIChat;
    std::string model;
    bool stream = false;
    bool include_usage = false;
    bool plain = false;                    // /v1/completions: the output is not interpreted
    bool in_reasoning = false;             // the prompt ends inside the reasoning: the output starts there (RenderedPrompt)
    int max_tokens = -1;                   // requested; -1 = not given
    std::vector<std::string> stop;
    ToolSchemas schemas;
    sampling::Params sampling;             // greedy unless the request asked for temperature > 0 or a penalty
    std::uint64_t seed = 0;                // the request's seed, or a random one (reported in the response's maavo object)
    bool has_seed = false;
    std::string session;                   // M10.2: X-Maavo-Session header ("" = routed by prefix)
    std::string sampling_requested;        // non-empty when the request needs the sampler: what it asked for (for refusals and notes)
    std::vector<std::string> notes;        // accepted but not enforced / not honoured: reported to the client
    // chat input or raw prompt
    tok::ChatRequest chat;
    std::string prompt_text;
    std::vector<std::int32_t> prompt_tokens;
    bool prompt_is_tokens = false;
    // M11.3a: images. The sources point into the parsed request body, in the order of the image parts of `chat`
    bool images_ok = false;                       // the backend takes images
    std::vector<std::string_view> image_sources;  // base64
    std::vector<PromptImage> images;              // loaded; `first` is set when the prompt is tokenized
    std::vector<std::pair<std::string, double>> image_timing;   // for the request's log line
};

// ---------------------------------------------------------------------------------------------------------------------
// request validation shared by the three endpoints
// ---------------------------------------------------------------------------------------------------------------------

std::uint64_t random_seed() {
    static std::mutex mu;
    static std::mt19937_64 rng(std::random_device{}() ^ static_cast<std::uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::lock_guard<std::mutex> lk(mu);
    return rng() >> 11;   // 53 bits: JSON numbers are doubles, the seed is reported back exactly
}

// Sampling parameters (M5.3). Absent temperature = greedy decoding (the server's documented default; top_p / top_k / min_p cannot change the argmax).
// repeat_penalty (llama.cpp) / repetition_penalty (vLLM): 1 or 0 = off. repeat_last_n / penalty_last_n: history window of the penalties
// (default 64 as in llama.cpp, -1 = the whole prompt + output, 0 = off); the window includes the prompt tokens.
void check_sampling(const Value& b, const ServerOptions& so, Prepared& p) {
    sampling::Params sp;
    if (so.use_default_sampling) sp = so.default_sampling;   // M9.2: a parameter the request omits keeps the model's recommended value
    const sampling::Params sp_default = sp;
    std::vector<std::string> ng;
    auto num = [&](const char* k, float& dst) {
        if (auto v = get_number(b, k)) { dst = static_cast<float>(*v); return true; }
        return false;
    };
    if (num("temperature", sp.temperature) && sp.temperature > 0) ng.push_back("temperature=" + fmt_double(sp.temperature));
    if (num("top_p", sp.top_p)) {
        if (sp.top_p < 1.f) ng.push_back("top_p=" + fmt_double(sp.top_p));
    }
    num("min_p", sp.min_p);
    if (auto v = get_number(b, "top_k")) sp.top_k = static_cast<int>(std::max(-1.0, std::min(*v, 1e9)));
    num("presence_penalty", sp.presence_penalty);
    num("frequency_penalty", sp.frequency_penalty);
    if (sp.presence_penalty != 0) ng.push_back("presence_penalty=" + fmt_double(sp.presence_penalty));
    if (sp.frequency_penalty != 0) ng.push_back("frequency_penalty=" + fmt_double(sp.frequency_penalty));
    for (const char* k : {"repeat_penalty", "repetition_penalty"})
        if (auto v = get_number(b, k)) {
            sp.repeat_penalty = *v == 0 ? 1.f : static_cast<float>(*v);
            if (sp.repeat_penalty != 1.f) ng.push_back(std::string(k) + "=" + fmt_double(sp.repeat_penalty));
            break;
        }
    for (const char* k : {"repeat_last_n", "penalty_last_n"})
        if (auto v = get_number(b, k)) { sp.penalty_last_n = static_cast<int>(std::max(-1e9, std::min(*v, 1e9))); break; }
    if (const std::string why = sp.validate(); !why.empty()) fail(400, why, "invalid_value");
    if (auto v = get_number(b, "seed")) {
        if (*v != std::floor(*v) || *v < 0 || *v >= 9007199254740992.0) fail(400, "'seed' must be an integer in [0, 2^53)", "invalid_value");
        p.seed = static_cast<std::uint64_t>(*v);
        p.has_seed = true;
    }
    if (!p.has_seed) p.seed = random_seed();
    p.sampling = sp;
    if (so.use_default_sampling) {
        std::string used;
        auto add = [&](const char* name, bool omitted) { if (omitted) used += std::string(used.empty() ? "" : ", ") + name; };
        add("temperature", !get_number(b, "temperature"));
        add("top_p", !get_number(b, "top_p"));
        add("top_k", !get_number(b, "top_k"));
        if (!used.empty() && sp.needs_sampler()) p.notes.push_back("sampling: defaults applied for " + used + " (" + so.default_sampling_source + ")");
    }
    (void)sp_default;
    p.sampling_requested.clear();
    if (sp.needs_sampler()) {
        // top_p / min_p / top_k only count when something is sampled; the list names what the request asked for
        for (const auto& s : ng) p.sampling_requested += (p.sampling_requested.empty() ? "" : ", ") + s;
        if (p.sampling_requested.empty()) p.sampling_requested = "sampled decoding";
    }
    if (const Value* n = get_nonnull(b, "n"); n && n->is_number() && n->as_number() != 1) fail(400, "n > 1 is not supported (one choice per request)", "unsupported_parameter");
    if (const Value* v = get_nonnull(b, "logit_bias"); v && v->is_object() && !v->members().empty()) fail(400, "logit_bias is not supported", "unsupported_parameter");
    if (const Value* v = get_nonnull(b, "logprobs"); v && ((v->is_bool() && v->as_bool()) || (v->is_number() && v->as_number() > 0)))
        fail(400, "logprobs are not supported", "unsupported_parameter");
    if (const Value* v = get_nonnull(b, "top_logprobs"); v && v->is_number() && v->as_number() > 0) fail(400, "top_logprobs are not supported", "unsupported_parameter");
    if (const Value* v = get_nonnull(b, "response_format")) {
        const Value* t = get(*v, "type");
        if (t && t->is_string() && t->as_string() != "text")
            fail(400, "response_format '" + t->as_string() + "' is not supported (no constrained decoding yet); use a tool call or prompt for JSON", "unsupported_parameter");
    }
    if (const Value* v = get_nonnull(b, "echo"); v && v->is_bool() && v->as_bool()) fail(400, "echo is not supported", "unsupported_parameter");
    if (get_nonnull(b, "suffix")) fail(400, "suffix is not supported", "unsupported_parameter");
    if (const Value* v = get_nonnull(b, "best_of"); v && v->is_number() && v->as_number() > 1) fail(400, "best_of > 1 is not supported", "unsupported_parameter");
}

void parse_stop(const Value& b, const char* key, Prepared& p) {
    const Value* s = get_nonnull(b, key);
    if (!s) return;
    if (s->is_string()) p.stop.push_back(s->as_string());
    else if (s->is_array()) {
        for (const Value& v : s->items()) {
            if (!v.is_string()) fail(400, std::string("'") + key + "' must be a string or an array of strings", "invalid_type");
            p.stop.push_back(v.as_string());
        }
    } else fail(400, std::string("'") + key + "' must be a string or an array of strings", "invalid_type");
}

std::string map_effort(const std::string& e) {
    if (e == "none" || e == "off") return "off";
    if (e == "minimal" || e == "low") return "low";
    if (e == "medium" || e == "high") return "high";
    if (e == "xhigh" || e == "max") return "xhigh";
    fail(400, "unknown reasoning effort '" + e + "' (none, minimal, low, medium, high, xhigh)", "invalid_value");
}

// Fills chat.enable_thinking / reasoning_effort / preserve_thinking in `oa` (the OpenAI-shaped request handed to the template).
void resolve_thinking(const Value& body, bool default_on, Value& oa, Prepared& p) {
    std::optional<bool> et;
    std::string effort;
    std::optional<bool> preserve;
    auto read_bool = [&](const Value* v, const char* what, std::optional<bool>& dst) {
        if (!v) return;
        if (!v->is_bool()) fail(400, std::string("'") + what + "' must be a boolean", "invalid_type");
        dst = v->as_bool();
    };
    auto read_effort = [&](const Value* v) {
        if (!v) return;
        if (!v->is_string()) fail(400, "reasoning effort must be a string", "invalid_type");
        effort = map_effort(v->as_string());
    };
    const Value* kw = get_nonnull(body, "chat_template_kwargs");
    if (kw && !kw->is_object()) fail(400, "'chat_template_kwargs' must be an object", "invalid_type");
    // precedence: chat_template_kwargs, then the top-level fields
    read_bool(kw ? get_nonnull(*kw, "enable_thinking") : nullptr, "chat_template_kwargs.enable_thinking", et);
    if (!et) read_bool(get_nonnull(body, "enable_thinking"), "enable_thinking", et);
    if (!et)
        if (const Value* th = get_nonnull(body, "thinking")) {
            const Value* t = get(*th, "type");
            if (!t || !t->is_string()) fail(400, "'thinking.type' must be a string", "invalid_type");
            if (t->as_string() == "enabled" || t->as_string() == "adaptive") et = true;
            else if (t->as_string() == "disabled") et = false;
            else fail(400, "unknown thinking type '" + t->as_string() + "' (enabled, disabled)", "invalid_value");
            if (get_nonnull(*th, "budget_tokens")) p.notes.push_back("thinking.budget_tokens is not enforced (thinking length is limited by max_tokens only)");
        }
    if (kw) read_effort(get_nonnull(*kw, "reasoning_effort"));
    if (effort.empty()) read_effort(get_nonnull(body, "reasoning_effort"));
    if (effort.empty())
        if (const Value* r = get_nonnull(body, "reasoning")) read_effort(get_nonnull(*r, "effort"));
    if (effort.empty())
        if (const Value* r = get_nonnull(body, "output_config")) read_effort(get_nonnull(*r, "effort"));
    read_bool(kw ? get_nonnull(*kw, "preserve_thinking") : nullptr, "chat_template_kwargs.preserve_thinking", preserve);
    if (!preserve) read_bool(get_nonnull(body, "preserve_thinking"), "preserve_thinking", preserve);
    if (!et) {
        if (effort == "off") et = false;
        else if (!effort.empty()) et = true;
        else et = default_on;
    }
    oa.set("enable_thinking", B(*et));
    if (!effort.empty()) oa.set("reasoning_effort", S(effort));
    if (preserve) oa.set("preserve_thinking", B(*preserve));
}

// Rejects media the backend cannot take: the template would turn it into a placeholder the model cannot see.
[[noreturn]] void reject_media_part(const std::string& type, bool images_ok) {
    fail(400, "content part type '" + type + "' is not supported: " + (images_ok ? "this server takes text and images only" : "this server has no vision/audio input (text only)"), "unsupported_content");
}

// M11.3a: the part of the template request that stands for an image. The data stays in the request body.
Value image_part() {
    Value v = O();
    v.set("type", S("image"));
    return v;
}
Value text_part(const std::string& text) {
    Value v = O();
    v.set("type", S("text"));
    v.set("text", S(text));
    return v;
}

// OpenAI: {"type":"image_url","image_url": "data:..." or {"url":"data:..."}}
std::string_view openai_image_source(const Value& part, Prepared& p) {
    const Value* iu = get(part, "image_url");
    const Value* url = iu && iu->is_object() ? get(*iu, "url") : iu;
    if (!url || !url->is_string()) fail(400, "an image_url part needs 'image_url' with a string 'url'", "invalid_image");
    const char* note = "image_url.detail is not used (every image is resized by the same rule)";
    if (const Value* d = get_nonnull(*iu, "detail"); d && !(d->is_string() && d->as_string() == "auto") && std::find(p.notes.begin(), p.notes.end(), note) == p.notes.end()) p.notes.push_back(note);
    try { return data_url_payload(url->as_string()); }
    catch (const std::runtime_error& e) { fail(400, e.what(), "invalid_image"); }
}

// Anthropic: {"type":"image","source":{"type":"base64","media_type":...,"data":...}}. The format is read from the data, not from media_type.
std::string_view anthropic_image_source(const Value& block) {
    const Value* src = get(block, "source");
    const Value* type = src ? get(*src, "type") : nullptr;
    const Value* data = src ? get(*src, "data") : nullptr;
    if (!type || !type->is_string()) fail(400, "an image block needs 'source' with a 'type'", "invalid_image");
    if (type->as_string() != "base64") fail(400, "only image sources of type 'base64' are accepted: this server never fetches a URL or a file", "invalid_image");
    if (!data || !data->is_string()) fail(400, "a base64 image source needs a string 'data'", "invalid_image");
    return data->as_string();
}

Value normalize_openai_message(const Value& m, Prepared& p) {
    if (!m.is_object()) fail(400, "each message must be an object", "invalid_type");
    Value out = O();
    bool has_rc = m.has_key("reasoning_content") && !m.find("reasoning_content")->is_null();
    for (const auto& [k, v] : m.members()) {
        if (k == "reasoning") {   // alias used by several clients; llama.cpp only reads reasoning_content
            if (!has_rc && v.is_string()) { out.set("reasoning_content", v); has_rc = true; }
            continue;
        }
        if (k == "content" && v.is_array()) {
            Value parts = A();
            for (const Value& part : v.items()) {
                const Value* t = get(part, "type");
                const bool media = t && t->is_string() && t->as_string() != "text";
                if (media && !(p.images_ok && t->as_string() == "image_url")) reject_media_part(t->as_string(), p.images_ok);
                if (media) p.image_sources.push_back(openai_image_source(part, p));
                parts.push_back(media ? image_part() : part);
            }
            out.set(k, parts);
            continue;
        }
        out.set(k, v);
    }
    return out;
}

void extract_tool_schemas(const Value& tools, Prepared& p) {
    for (const Value& t : tools.items()) {
        const Value* fn = get(t, "function");
        const Value& f = fn && fn->is_object() ? *fn : t;
        const Value* name = get(f, "name");
        if (!name || !name->is_string()) continue;
        auto& params = p.schemas[name->as_string()];
        const Value* schema = get(f, "parameters");
        if (!schema) schema = get(f, "input_schema");
        const Value* props = schema ? get(*schema, "properties") : nullptr;
        if (!props || !props->is_object()) continue;
        for (const auto& [pname, pv] : props->members()) {
            std::string type;
            if (const Value* ty = get(pv, "type")) {
                if (ty->is_string()) type = ty->as_string();
                else if (ty->is_array()) {   // ["string","null"]: a string wins, otherwise the first non-null type
                    for (const Value& e : ty->items())
                        if (e.is_string() && e.as_string() == "string") { type = "string"; break; }
                    if (type.empty())
                        for (const Value& e : ty->items())
                            if (e.is_string() && e.as_string() != "null") { type = e.as_string(); break; }
                }
            }
            params[pname] = type;
        }
    }
}

void finish_chat_request(const Value& oa, Prepared& p) {
    std::string err;
    if (!tok::parse_chat_request(oa.dump(0), p.chat, err)) fail(400, "chat request: " + err, "invalid_request");
}

// ---------------------------------------------------------------------------------------------------------------------
// OpenAI /v1/chat/completions
// ---------------------------------------------------------------------------------------------------------------------

void prepare_openai_chat(const Value& body, const ServerOptions& o, Prepared& p) {
    p.api = Api::OpenAIChat;
    if (const Value* s = get_nonnull(body, "stream")) { if (!s->is_bool()) fail(400, "'stream' must be a boolean", "invalid_type"); p.stream = s->as_bool(); }
    if (const Value* so = get_nonnull(body, "stream_options"))
        if (const Value* iu = get(*so, "include_usage")) p.include_usage = iu->is_bool() && iu->as_bool();
    const Value* msgs = get_nonnull(body, "messages");
    if (!msgs || !msgs->is_array() || msgs->items().empty()) fail(400, "'messages' must be a non-empty array", "invalid_request");
    Value oa = O();
    Value out_msgs = A();
    for (const Value& m : msgs->items()) out_msgs.push_back(normalize_openai_message(m, p));
    oa.set("messages", out_msgs);
    // tools and tool_choice
    bool drop_tools = false;
    if (const Value* tc = get_nonnull(body, "tool_choice")) {
        if (tc->is_string()) {
            const std::string& s = tc->as_string();
            if (s == "none") drop_tools = true;
            else if (s != "auto") fail(400, "tool_choice '" + s + "' is not supported: the call format cannot be forced without constrained decoding (use auto or none)", "unsupported_parameter");
        } else fail(400, "tool_choice naming a specific function is not supported (use auto or none)", "unsupported_parameter");
    }
    if (const Value* tools = get_nonnull(body, "tools")) {
        if (!tools->is_array()) fail(400, "'tools' must be an array", "invalid_type");
        if (!drop_tools && !tools->items().empty()) {
            oa.set("tools", *tools);
            extract_tool_schemas(*tools, p);
        }
    }
    resolve_thinking(body, o.default_thinking, oa, p);
    int mt = -1;
    if (auto v = get_number(body, "max_completion_tokens")) mt = static_cast<int>(*v);
    else if (auto v2 = get_number(body, "max_tokens")) mt = static_cast<int>(*v2);
    if (mt == 0 || mt < -1) fail(400, "max_tokens must be a positive integer", "invalid_value");
    p.max_tokens = mt;
    parse_stop(body, "stop", p);
    check_sampling(body, o, p);
    finish_chat_request(oa, p);
}

// ---------------------------------------------------------------------------------------------------------------------
// OpenAI /v1/completions
// ---------------------------------------------------------------------------------------------------------------------

void prepare_completion(const Value& body, const ServerOptions& o, Prepared& p) {
    p.api = Api::OpenAICompletion;
    p.plain = true;
    if (const Value* s = get_nonnull(body, "stream")) { if (!s->is_bool()) fail(400, "'stream' must be a boolean", "invalid_type"); p.stream = s->as_bool(); }
    if (const Value* so = get_nonnull(body, "stream_options"))
        if (const Value* iu = get(*so, "include_usage")) p.include_usage = iu->is_bool() && iu->as_bool();
    const Value* prompt = get_nonnull(body, "prompt");
    if (!prompt) fail(400, "'prompt' is required", "invalid_request");
    if (prompt->is_string()) p.prompt_text = prompt->as_string();
    else if (prompt->is_array() && prompt->items().size() == 1 && prompt->items()[0].is_string()) p.prompt_text = prompt->items()[0].as_string();
    else if (prompt->is_array() && !prompt->items().empty() && prompt->items()[0].is_number()) {
        for (const Value& v : prompt->items()) {
            if (!v.is_number()) fail(400, "a token-id prompt must contain only integers", "invalid_type");
            p.prompt_tokens.push_back(static_cast<std::int32_t>(v.as_number()));
        }
        p.prompt_is_tokens = true;
    } else fail(400, "'prompt' must be a string, a single-element array of strings, or an array of token ids (batches are not supported)", "invalid_type");
    int mt = -1;
    if (auto v = get_number(body, "max_tokens")) mt = static_cast<int>(*v);
    if (mt == 0 || mt < -1) fail(400, "max_tokens must be a positive integer", "invalid_value");
    p.max_tokens = mt;
    parse_stop(body, "stop", p);
    check_sampling(body, o, p);
}

// ---------------------------------------------------------------------------------------------------------------------
// Anthropic /v1/messages
// ---------------------------------------------------------------------------------------------------------------------

// Content of an Anthropic message for the template: one string as long as there are only text blocks, a list of parts once there is an image. Neighbouring text blocks are
// joined by a newline in both cases; nothing is put between text and image.
struct AnthropicContent {
    std::string text;
    bool has_text = false;
    Value parts = A();
    void add_text(const std::string& t, bool newline) { if (newline) text += "\n"; text += t; has_text = true; }
    void add_image() { flush(); parts.push_back(image_part()); }
    void flush() { if (has_text) parts.push_back(text_part(text)); text.clear(); has_text = false; }
    bool empty() const { return !has_text && parts.items().empty(); }
    Value take() { if (parts.items().empty()) return S(text); flush(); return parts; }
};

// Text of `content`; image blocks are allowed (and their sources collected) when `images` is given.
Value anthropic_content_of(const Value& content, const char* what, bool images_ok, std::vector<std::string_view>* images) {
    if (content.is_string()) return content;
    if (!content.is_array()) fail(400, std::string(what) + " must be a string or an array of content blocks", "invalid_type");
    AnthropicContent out;
    for (const Value& b : content.items()) {
        const Value* t = get(b, "type");
        if (!t || !t->is_string()) fail(400, std::string(what) + ": every content block needs a 'type'", "invalid_request");
        if (t->as_string() == "text") {
            const Value* tx = get(b, "text");
            if (tx && tx->is_string()) out.add_text(tx->as_string(), !out.text.empty());
        } else if (images && images_ok && t->as_string() == "image") {
            images->push_back(anthropic_image_source(b));
            out.add_image();
        } else reject_media_part(t->as_string(), images_ok);
    }
    return out.take();
}

void prepare_anthropic(const Value& body, const ServerOptions& o, Prepared& p, bool need_max_tokens) {
    p.api = Api::Anthropic;
    if (const Value* s = get_nonnull(body, "stream")) { if (!s->is_bool()) fail(400, "'stream' must be a boolean", "invalid_type"); p.stream = s->as_bool(); }
    Value oa = O();
    Value msgs = A();
    if (const Value* sys = get_nonnull(body, "system")) {
        Value m = O();
        m.set("role", S("system"));
        m.set("content", anthropic_content_of(*sys, "'system'", p.images_ok, nullptr));
        msgs.push_back(m);
    }
    const Value* in = get_nonnull(body, "messages");
    if (!in || !in->is_array() || in->items().empty()) fail(400, "'messages' must be a non-empty array", "invalid_request");
    for (const Value& m : in->items()) {
        const Value* role = get(m, "role");
        const Value* content = get(m, "content");
        if (!role || !role->is_string() || !content) fail(400, "each message needs 'role' and 'content'", "invalid_request");
        if (role->as_string() != "user" && role->as_string() != "assistant") fail(400, "message role must be 'user' or 'assistant'", "invalid_value");
        if (content->is_string()) {
            Value om = O();
            om.set("role", *role);
            om.set("content", *content);
            msgs.push_back(om);
            continue;
        }
        if (!content->is_array()) fail(400, "message content must be a string or an array of blocks", "invalid_type");
        if (role->as_string() == "user") {
            AnthropicContent turn;
            std::vector<Value> tool_msgs;
            std::vector<std::string_view> turn_images;   // after those of the tool results, like the messages
            for (const Value& b : content->items()) {
                const Value* t = get(b, "type");
                if (!t || !t->is_string()) fail(400, "every content block needs a 'type'", "invalid_request");
                const std::string& ty = t->as_string();
                if (ty == "text") {
                    const Value* tx = get(b, "text");
                    if (tx && tx->is_string()) turn.add_text(tx->as_string(), turn.has_text);
                } else if (ty == "image" && p.images_ok) {
                    turn_images.push_back(anthropic_image_source(b));
                    turn.add_image();
                } else if (ty == "tool_result") {
                    const Value* id = get(b, "tool_use_id");
                    if (!id || !id->is_string()) fail(400, "tool_result needs 'tool_use_id'", "invalid_request");
                    const Value* c = get(b, "content");
                    Value tm = O();
                    tm.set("role", S("tool"));
                    tm.set("tool_call_id", *id);
                    tm.set("content", c && !c->is_null() ? anthropic_content_of(*c, "tool_result content", p.images_ok, &p.image_sources) : S(""));
                    tool_msgs.push_back(tm);
                } else reject_media_part(ty, p.images_ok);
            }
            for (auto& tm : tool_msgs) msgs.push_back(tm);   // tool results come first in a user turn
            p.image_sources.insert(p.image_sources.end(), turn_images.begin(), turn_images.end());
            if (!turn.empty()) {
                Value om = O();
                om.set("role", S("user"));
                om.set("content", turn.take());
                msgs.push_back(om);
            }
        } else {
            std::string text, thinking;
            bool has_thinking = false;
            Value calls = A();
            for (const Value& b : content->items()) {
                const Value* t = get(b, "type");
                if (!t || !t->is_string()) fail(400, "every content block needs a 'type'", "invalid_request");
                const std::string& ty = t->as_string();
                if (ty == "text") {
                    const Value* tx = get(b, "text");
                    if (tx && tx->is_string()) text += tx->as_string();
                } else if (ty == "thinking") {
                    const Value* tx = get(b, "thinking");
                    if (tx && tx->is_string()) { if (has_thinking) thinking += "\n"; thinking += tx->as_string(); has_thinking = true; }
                } else if (ty == "redacted_thinking") {
                    // opaque to us (we never produce one); nothing to render
                } else if (ty == "tool_use") {
                    const Value* id = get(b, "id");
                    const Value* name = get(b, "name");
                    if (!name || !name->is_string()) fail(400, "tool_use needs 'name'", "invalid_request");
                    Value call = O();
                    if (id && id->is_string()) call.set("id", *id);
                    call.set("type", S("function"));
                    Value fn = O();
                    fn.set("name", *name);
                    const Value* input = get(b, "input");
                    fn.set("arguments", input && input->is_object() ? *input : O());
                    call.set("function", fn);
                    calls.push_back(call);
                } else reject_media_part(ty, p.images_ok);
            }
            Value om = O();
            om.set("role", S("assistant"));
            om.set("content", S(text));
            if (has_thinking) om.set("reasoning_content", S(thinking));
            if (!calls.items().empty()) om.set("tool_calls", calls);
            msgs.push_back(om);
        }
    }
    oa.set("messages", msgs);
    bool drop_tools = false;
    if (const Value* tc = get_nonnull(body, "tool_choice")) {
        const Value* t = get(*tc, "type");
        const std::string ty = t && t->is_string() ? t->as_string() : std::string();
        if (ty == "none") drop_tools = true;
        else if (ty != "auto") fail(400, "tool_choice '" + ty + "' is not supported: the call format cannot be forced without constrained decoding (use auto or none)", "unsupported_parameter");
        if (const Value* d = get(*tc, "disable_parallel_tool_use"); d && d->is_bool() && d->as_bool())
            p.notes.push_back("tool_choice.disable_parallel_tool_use is not enforced (the model decides how many calls to make)");
    }
    if (const Value* tools = get_nonnull(body, "tools")) {
        if (!tools->is_array()) fail(400, "'tools' must be an array", "invalid_type");
        Value ot = A();
        for (const Value& t : tools->items()) {
            const Value* name = get(t, "name");
            const Value* schema = get(t, "input_schema");
            if (!name || !name->is_string() || !schema) fail(400, "only custom tools with 'name' and 'input_schema' are supported (server tools such as web search are not)", "unsupported_tool");
            Value fn = O();
            fn.set("name", *name);
            if (const Value* d = get(t, "description"); d && d->is_string()) fn.set("description", *d);
            fn.set("parameters", *schema);
            Value tool = O();
            tool.set("type", S("function"));
            tool.set("function", fn);
            ot.push_back(tool);
        }
        if (!drop_tools && !ot.items().empty()) {
            oa.set("tools", ot);
            extract_tool_schemas(ot, p);
        }
    }
    // Anthropic semantics: thinking is off unless the request enables it.
    Value body2 = O();   // without the messages: they can hold many megabytes of images
    for (const auto& [k, v] : body.members())
        if (k != "messages") body2.set(k, v);
    if (!get_nonnull(body, "thinking") && !get_nonnull(body, "enable_thinking") && !get_nonnull(body, "chat_template_kwargs") && !get_nonnull(body, "reasoning_effort") &&
        !get_nonnull(body, "output_config")) {
        Value th = O();
        th.set("type", S("disabled"));
        body2.set("thinking", th);
    }
    resolve_thinking(body2, o.default_thinking, oa, p);
    auto mt = get_number(body, "max_tokens");
    if (!mt && need_max_tokens) fail(400, "'max_tokens' is required", "invalid_request");
    if (mt && *mt < 1) fail(400, "max_tokens must be a positive integer", "invalid_value");
    if (mt) p.max_tokens = static_cast<int>(*mt);
    parse_stop(body, "stop_sequences", p);
    check_sampling(body, o, p);
    finish_chat_request(oa, p);
}

// ---------------------------------------------------------------------------------------------------------------------
// images (M11.3a)
// ---------------------------------------------------------------------------------------------------------------------

// Decodes and resizes the images of a request, in its own thread and before it queues for the engine. False: `gone` said that the client left.
// `reuse` (null: off) keeps the results for later requests.
bool load_images(const ChatFormat& format, Prepared& p, ImageReuse* reuse, const std::function<bool()>& gone) {
    if (p.image_sources.empty()) return true;
    if (p.image_sources.size() > static_cast<std::size_t>(kMaxImagesPerRequest))
        fail(400, "the request has " + std::to_string(p.image_sources.size()) + " images, the limit is " + std::to_string(kMaxImagesPerRequest), "too_many_images");
    static std::mutex one_at_a_time;   // a large image needs hundreds of MB while it is decoded, and the cores are shared with a running generation
    double wait = 0, bytes = 0, pixels = 0, tokens = 0, decode = 0, resize = 0, hits = 0, reuse_ms = 0, held = 0;
    for (std::size_t i = 0; i < p.image_sources.size(); ++i) {
        const std::string name = "image " + std::to_string(i + 1);
        const std::uint64_t t0 = platform::now_ns();
        std::lock_guard<std::mutex> lk(one_at_a_time);
        wait += static_cast<double>(platform::now_ns() - t0) * 1e-6;
        if (gone()) return false;
        std::optional<LoadedImage> kept;
        if (reuse) {
            const std::uint64_t t = platform::now_ns();
            if (i == 0) reuse->next_request();
            kept = reuse->find(p.image_sources[i]);
            hits += kept ? 1 : 0;
            reuse_ms += static_cast<double>(platform::now_ns() - t) * 1e-6;
        }
        LoadedImage im;
        try { im = kept ? std::move(*kept) : load_image(format, p.image_sources[i]); }
        catch (const std::runtime_error& e) { fail(400, name + ": " + e.what(), "invalid_image"); }
        if (reuse) {
            const std::uint64_t t = platform::now_ns();
            if (!kept) reuse->add(p.image_sources[i], im);
            held = static_cast<double>(reuse->bytes());
            reuse_ms += static_cast<double>(platform::now_ns() - t) * 1e-6;
        }
        if (im.broken_exif) p.notes.push_back(name + ": its EXIF data cannot be read, the image was not rotated");
        bytes += static_cast<double>(im.file_bytes);
        pixels += static_cast<double>(im.w) * im.h;
        tokens += im.image->n_tokens();
        decode += im.decode_ms;
        resize += im.resize_ms;
        p.images.push_back({im.image, 0, im.image->grid_w, im.image->grid_h, im.hash});
    }
    p.image_timing = {{"images", static_cast<double>(p.images.size())}, {"image_bytes", bytes}, {"image_pixels", pixels}, {"image_tokens", tokens},
                      {"image_wait_ms", wait}, {"image_decode_ms", decode}, {"image_resize_ms", resize}};
    // Decode and resize count this request only. Reuse includes the search and copying new base64 text.
    if (reuse) p.image_timing.insert(p.image_timing.end(), {{"image_reuse_hits", hits}, {"image_reuse_ms", reuse_ms}, {"image_reuse_held_bytes", held}});
    return true;
}

// Prompt ids of the rendered chat text. The renderer says where the placeholder of each image part is; the text is cut there and the image's ids go in between. A placeholder
// string that a user typed is not in `slots`: it stays part of the text and becomes the ids it always did. Without images this is one tokenize() call on the whole text.
std::vector<std::int32_t> tokenize_chat(const GenerateBackend& be, const std::string& text, const std::vector<tok::ImageSlot>& slots, std::vector<PromptImage>& images) {
    if (slots.size() != images.size()) fail(500, "the chat template placed " + std::to_string(slots.size()) + " of " + std::to_string(images.size()) + " images", "template_error", "server_error");
    if (slots.empty()) return be.tokenize(text, true);
    std::vector<std::int32_t> ids;
    std::vector<PromptImage> placed;   // in the order of the prompt
    std::size_t pos = 0;
    auto add_text = [&](std::size_t end) {
        const std::vector<std::int32_t> t = be.tokenize(text.substr(pos, end - pos), true);
        ids.insert(ids.end(), t.begin(), t.end());
    };
    for (const tok::ImageSlot& s : slots) {
        add_text(s.offset);
        pos = s.offset + tok::kImagePad.size();
        placed.push_back(images.at(static_cast<std::size_t>(s.image)));
        PromptImage& im = placed.back();
        im.first = static_cast<int>(ids.size());
        for (int i = 0; i < im.nx * im.ny; ++i) ids.push_back(image_token_id(im.hash, i));
    }
    add_text(text.size());
    images = std::move(placed);
    return ids;
}

// ---------------------------------------------------------------------------------------------------------------------
// output sinks
// ---------------------------------------------------------------------------------------------------------------------

struct Sink {
    virtual ~Sink() = default;
    // false: the consumer is gone, stop generating
    virtual bool reasoning(const std::string& text) = 0;
    virtual bool content(const std::string& text) = 0;
    virtual bool tool_call(const ParsedToolCall& call, const std::string& id) = 0;
};

struct Collector final : Sink {
    std::string reasoning_text, content_text;
    struct Call { std::string id; ParsedToolCall call; };
    std::vector<Call> calls;
    bool reasoning(const std::string& t) override { reasoning_text += t; return true; }
    bool content(const std::string& t) override { content_text += t; return true; }
    bool tool_call(const ParsedToolCall& c, const std::string& id) override { calls.push_back({id, c}); return true; }
};

struct RunSummary {
    std::string finish;            // stop | length | tool_calls
    std::string matched_stop;      // set when a stop sequence ended the generation
    int n_prompt = 0, n_completion = 0, n_reused = 0;
    int malformed_tool_calls = 0;
    std::string error;
    bool client_gone = false;
    GenResult gen;
    double gen_wall_ms = 0, flush_ms = 0;   // M9.3: backend generate() call, then the flush of the streaming stages
};

RunSummary run_generation(GenerateBackend& be, const Prepared& p, const std::vector<std::int32_t>& prompt, int max_tokens, Sink& sink,
                          const CancelFn& cancel, GenProgress& progress) {
    RunSummary rs;
    Utf8Holder u8;
    const std::unique_ptr<OutputParser> reply = p.plain ? std::make_unique<PlainParser>() : be.chat_format().reply_parser(p.in_reasoning, p.schemas);
    OutputParser& parser = *reply;
    StopMatcher stopper(p.stop);
    bool sink_ok = true;
    std::vector<ParseEvent> events;
    auto dispatch = [&]() -> bool {   // false: stop generating
        bool go = true;
        for (const ParseEvent& ev : events) {
            if (!sink_ok || stopper.stopped()) break;
            switch (ev.kind) {
                case ParseEvent::Kind::Reasoning:
                    if (!sink.reasoning(ev.text)) sink_ok = false;
                    break;
                case ParseEvent::Kind::Content: {
                    std::string out;
                    stopper.push(ev.text, out);
                    if (!out.empty() && !sink.content(out)) sink_ok = false;
                    break;
                }
                case ParseEvent::Kind::ToolCall:
                    if (!sink.tool_call(ev.call, make_id("call_"))) sink_ok = false;
                    break;
            }
        }
        events.clear();
        if (!sink_ok || stopper.stopped()) go = false;
        return go;
    };
    // FNV-1a on token IDs before detokenization, including pieces buffered by the parser.
    auto mix = [](std::uint64_t h, std::int32_t id) { return (h ^ static_cast<std::uint32_t>(id)) * 1099511628211ull; };
    std::uint64_t ph = 14695981039346656037ull, gh = ph;
    for (auto id : prompt) ph = mix(ph, id);
    auto on_token = [&](std::int32_t id) {
        gh = mix(gh, id);
        progress.generated.fetch_add(1, std::memory_order_relaxed);
        std::string text;
        u8.push(be.piece(id), text);
        if (!text.empty()) parser.feed(text, events);
        return dispatch();
    };
    GenOptions go;
    go.max_tokens = max_tokens;
    go.sampling = p.sampling;
    go.seed = p.seed;
    go.session = p.session;
    go.progress = &progress;
    go.images = p.images;
    const std::uint64_t tg0 = platform::now_ns();
    rs.gen = be.generate(prompt, go, on_token, cancel);
    const std::uint64_t tg1 = platform::now_ns();
    rs.gen.tags.emplace_back("prompt_hash", "u" + std::to_string(ph));
    rs.gen.tags.emplace_back("generated_hash", "u" + std::to_string(gh));
    rs.gen.timing.insert(rs.gen.timing.end(), p.image_timing.begin(), p.image_timing.end());
    rs.gen_wall_ms = (tg1 - tg0) * 1e-6;
    // flush what the streaming stages still hold
    if (rs.gen.stop != StopReason::Error) {
        std::string tail;
        u8.finish(tail);
        if (!tail.empty()) parser.feed(tail, events);
        parser.finish(events);
        dispatch();
        std::string out;
        stopper.finish(out);
        if (!out.empty() && sink_ok && !sink.content(out)) sink_ok = false;
    }
    rs.flush_ms = (platform::now_ns() - tg1) * 1e-6;
    rs.n_prompt = rs.gen.n_prompt;
    rs.n_completion = rs.gen.n_generated;
    rs.n_reused = rs.gen.n_prompt_reused;
    rs.malformed_tool_calls = parser.malformed();
    rs.client_gone = !sink_ok || rs.gen.stop == StopReason::Cancelled;
    if (rs.gen.stop == StopReason::Error) rs.error = rs.gen.error;
    if (stopper.stopped()) { rs.finish = "stop"; rs.matched_stop = stopper.matched(); }
    else if (rs.gen.stop == StopReason::MaxTokens) rs.finish = "length";
    else rs.finish = parser.tool_calls() > 0 ? "tool_calls" : "stop";
    return rs;
}

// ---------------------------------------------------------------------------------------------------------------------
// formatting
// ---------------------------------------------------------------------------------------------------------------------

std::string tool_args_json(const ParsedToolCall& c) { return c.arguments.dump(0); }

Value usage_openai(const RunSummary& rs) {
    Value u = O();
    u.set("prompt_tokens", I(rs.n_prompt));
    u.set("completion_tokens", I(rs.n_completion));
    u.set("total_tokens", I(rs.n_prompt + rs.n_completion));
    Value d = O();
    d.set("cached_tokens", I(rs.n_reused));
    u.set("prompt_tokens_details", d);
    return u;
}

Value maavo_info(const RunSummary& rs, const Prepared& p) {
    Value m = O();
    m.set("sampling", S(p.sampling.needs_sampler() ? (p.sampling.greedy() ? "greedy+penalties" : "sampled") : "greedy"));
    if (p.sampling.needs_sampler()) m.set("seed", I(static_cast<long long>(p.seed)));
    m.set("prefill_ms", Value::number(rs.gen.prefill_ms));
    m.set("decode_ms", Value::number(rs.gen.decode_ms));
    m.set("prompt_tokens_reused", I(rs.n_reused));
    if (!rs.gen.timing.empty()) {   // M9.3
        Value t = O();
        t.set("setup_ms", Value::number(rs.gen.setup_ms));
        t.set("end_ms", Value::number(rs.gen.end_ms));
        if (!rs.gen.restore.empty()) t.set("restore", S(rs.gen.restore));
        for (const auto& kv : rs.gen.tags) t.set(kv.first, S(kv.second));
        for (const auto& kv : rs.gen.timing) t.set(kv.first, Value::number(kv.second));
        m.set("timing", t);
    }
    if (rs.malformed_tool_calls) m.set("malformed_tool_calls", I(rs.malformed_tool_calls));
    if (!p.notes.empty()) {
        Value n = A();
        for (const auto& s : p.notes) n.push_back(S(s));
        m.set("notes", n);
    }
    return m;
}

std::string sse(const std::string& event, const Value& data) {
    std::string out;
    if (!event.empty()) out = "event: " + event + "\n";
    out += "data: " + data.dump(0) + "\n\n";
    return out;
}

// ---- OpenAI chat -------------------------------------------------------------------------------------------------------

Value chat_chunk(const std::string& id, long long created, const std::string& model) {
    Value c = O();
    c.set("id", S(id));
    c.set("object", S("chat.completion.chunk"));
    c.set("created", I(created));
    c.set("model", S(model));
    return c;
}

struct OpenAIChatStream final : Sink {
    ResponseWriter& w;
    std::string id, model;
    long long created;
    bool started = false, ok = true;
    int n_calls = 0;
    OpenAIChatStream(ResponseWriter& w_, std::string model_) : w(w_), id(make_id("chatcmpl-")), model(std::move(model_)), created(epoch_now()) {}

    bool write(const std::string& s) { if (ok && !w.write_chunk(s)) ok = false; return ok; }
    void start(const std::vector<std::pair<std::string, std::string>>& hdr) {
        if (started) return;
        started = true;
        ok = w.begin_stream(200, "text/event-stream", hdr);
        Value c = chat_chunk(id, created, model);
        Value ch = O();
        ch.set("index", I(0));
        Value d = O();
        d.set("role", S("assistant"));
        d.set("content", S(""));
        ch.set("delta", d);
        ch.set("finish_reason", Value::null());
        Value cs = A();
        cs.push_back(ch);
        c.set("choices", cs);
        write(sse("", c));
    }
    std::vector<std::pair<std::string, std::string>> headers;
    bool delta(const char* field, const std::string& text) {
        start(headers);
        Value c = chat_chunk(id, created, model);
        Value ch = O();
        ch.set("index", I(0));
        Value d = O();
        d.set(field, S(text));
        ch.set("delta", d);
        ch.set("finish_reason", Value::null());
        Value cs = A();
        cs.push_back(ch);
        c.set("choices", cs);
        return write(sse("", c));
    }
    bool reasoning(const std::string& t) override { return delta("reasoning_content", t); }
    bool content(const std::string& t) override { return delta("content", t); }
    bool tool_call(const ParsedToolCall& call, const std::string& cid) override {
        start(headers);
        Value c = chat_chunk(id, created, model);
        Value ch = O();
        ch.set("index", I(0));
        Value d = O();
        Value tcs = A();
        Value tc = O();
        tc.set("index", I(n_calls++));
        tc.set("id", S(cid));
        tc.set("type", S("function"));
        Value fn = O();
        fn.set("name", S(call.name));
        fn.set("arguments", S(tool_args_json(call)));
        tc.set("function", fn);
        tcs.push_back(tc);
        d.set("tool_calls", tcs);
        ch.set("delta", d);
        ch.set("finish_reason", Value::null());
        Value cs = A();
        cs.push_back(ch);
        c.set("choices", cs);
        return write(sse("", c));
    }
    void finish(const RunSummary& rs, bool include_usage) {
        start(headers);
        Value c = chat_chunk(id, created, model);
        Value ch = O();
        ch.set("index", I(0));
        ch.set("delta", O());
        ch.set("finish_reason", S(rs.finish));
        Value cs = A();
        cs.push_back(ch);
        c.set("choices", cs);
        write(sse("", c));
        if (include_usage) {
            Value u = chat_chunk(id, created, model);
            u.set("choices", A());
            u.set("usage", usage_openai(rs));
            write(sse("", u));
        }
        write("data: [DONE]\n\n");
        if (ok) w.end_stream();
    }
    void error(const std::string& msg) {
        Value e = O();
        Value inner = O();
        inner.set("message", S(msg));
        inner.set("type", S("server_error"));
        e.set("error", inner);
        write(sse("", e));
        write("data: [DONE]\n\n");
        if (ok) w.end_stream();
    }
};

Value chat_response(const Prepared& p, const Collector& col, const RunSummary& rs, const std::string& model) {
    Value r = O();
    r.set("id", S(make_id("chatcmpl-")));
    r.set("object", S("chat.completion"));
    r.set("created", I(epoch_now()));
    r.set("model", S(model));
    Value msg = O();
    msg.set("role", S("assistant"));
    if (col.content_text.empty() && !col.calls.empty()) msg.set("content", Value::null());
    else msg.set("content", S(col.content_text));
    if (!col.reasoning_text.empty()) msg.set("reasoning_content", S(col.reasoning_text));
    if (!col.calls.empty()) {
        Value tcs = A();
        for (const auto& c : col.calls) {
            Value tc = O();
            tc.set("id", S(c.id));
            tc.set("type", S("function"));
            Value fn = O();
            fn.set("name", S(c.call.name));
            fn.set("arguments", S(tool_args_json(c.call)));
            tc.set("function", fn);
            tcs.push_back(tc);
        }
        msg.set("tool_calls", tcs);
    }
    Value ch = O();
    ch.set("index", I(0));
    ch.set("message", msg);
    ch.set("finish_reason", S(rs.finish));
    Value cs = A();
    cs.push_back(ch);
    r.set("choices", cs);
    r.set("usage", usage_openai(rs));
    r.set("maavo", maavo_info(rs, p));
    return r;
}

// ---- OpenAI completions ------------------------------------------------------------------------------------------------

struct CompletionStream final : Sink {
    ResponseWriter& w;
    std::string id, model;
    long long created;
    bool started = false, ok = true;
    std::vector<std::pair<std::string, std::string>> headers;
    CompletionStream(ResponseWriter& w_, std::string model_) : w(w_), id(make_id("cmpl-")), model(std::move(model_)), created(epoch_now()) {}
    void start() {
        if (started) return;
        started = true;
        ok = w.begin_stream(200, "text/event-stream", headers);
    }
    Value chunk(const std::string& text, const Value& finish) {
        Value c = O();
        c.set("id", S(id));
        c.set("object", S("text_completion"));
        c.set("created", I(created));
        c.set("model", S(model));
        Value ch = O();
        ch.set("text", S(text));
        ch.set("index", I(0));
        ch.set("logprobs", Value::null());
        ch.set("finish_reason", finish);
        Value cs = A();
        cs.push_back(ch);
        c.set("choices", cs);
        return c;
    }
    bool reasoning(const std::string&) override { return true; }   // plain mode never produces reasoning
    bool content(const std::string& t) override {
        start();
        if (ok && !w.write_chunk(sse("", chunk(t, Value::null())))) ok = false;
        return ok;
    }
    bool tool_call(const ParsedToolCall&, const std::string&) override { return true; }
    void finish(const RunSummary& rs, bool include_usage) {
        start();
        if (ok) w.write_chunk(sse("", chunk("", S(rs.finish))));
        if (include_usage && ok) {
            Value u = chunk("", Value::null());
            u.set("choices", A());
            u.set("usage", usage_openai(rs));
            w.write_chunk(sse("", u));
        }
        if (ok) w.write_chunk("data: [DONE]\n\n");
        if (ok) w.end_stream();
    }
    void error(const std::string& msg) {
        Value e = O();
        Value inner = O();
        inner.set("message", S(msg));
        inner.set("type", S("server_error"));
        e.set("error", inner);
        if (ok) w.write_chunk(sse("", e));
        if (ok) w.write_chunk("data: [DONE]\n\n");
        if (ok) w.end_stream();
    }
};

// ---- Anthropic ---------------------------------------------------------------------------------------------------------

std::string anthropic_stop_reason(const RunSummary& rs) {
    if (!rs.matched_stop.empty()) return "stop_sequence";
    if (rs.finish == "length") return "max_tokens";
    if (rs.finish == "tool_calls") return "tool_use";
    return "end_turn";
}

struct AnthropicStream final : Sink {
    ResponseWriter& w;
    std::string id, model;
    int n_prompt;
    bool started = false, ok = true;
    int index = -1;                 // current content block, -1 none open
    enum class Kind { None, Thinking, Text } open = Kind::None;
    std::vector<std::pair<std::string, std::string>> headers;
    AnthropicStream(ResponseWriter& w_, std::string model_, int n_prompt_) : w(w_), id(make_id("msg_")), model(std::move(model_)), n_prompt(n_prompt_) {}

    bool write(const std::string& s) { if (ok && !w.write_chunk(s)) ok = false; return ok; }
    void start() {
        if (started) return;
        started = true;
        ok = w.begin_stream(200, "text/event-stream", headers);
        Value ms = O();
        ms.set("type", S("message_start"));
        Value m = O();
        m.set("id", S(id));
        m.set("type", S("message"));
        m.set("role", S("assistant"));
        m.set("model", S(model));
        m.set("content", A());
        m.set("stop_reason", Value::null());
        m.set("stop_sequence", Value::null());
        Value u = O();
        u.set("input_tokens", I(n_prompt));
        u.set("output_tokens", I(0));
        m.set("usage", u);
        ms.set("message", m);
        write(sse("message_start", ms));
        Value ping = O();
        ping.set("type", S("ping"));
        write(sse("ping", ping));
    }
    void close_block() {
        if (open == Kind::None) return;
        if (open == Kind::Thinking) {   // no signing key: an empty signature, so clients that expect the event get it
            Value d = O();
            d.set("type", S("content_block_delta"));
            d.set("index", I(index));
            Value dd = O();
            dd.set("type", S("signature_delta"));
            dd.set("signature", S(""));
            d.set("delta", dd);
            write(sse("content_block_delta", d));
        }
        Value s = O();
        s.set("type", S("content_block_stop"));
        s.set("index", I(index));
        write(sse("content_block_stop", s));
        open = Kind::None;
    }
    void open_block(Kind k) {
        close_block();
        ++index;
        open = k;
        Value s = O();
        s.set("type", S("content_block_start"));
        s.set("index", I(index));
        Value cb = O();
        if (k == Kind::Thinking) { cb.set("type", S("thinking")); cb.set("thinking", S("")); cb.set("signature", S("")); }
        else { cb.set("type", S("text")); cb.set("text", S("")); }
        s.set("content_block", cb);
        write(sse("content_block_start", s));
    }
    bool delta(Kind k, const char* dtype, const char* field, const std::string& text) {
        start();
        if (open != k) open_block(k);
        Value d = O();
        d.set("type", S("content_block_delta"));
        d.set("index", I(index));
        Value dd = O();
        dd.set("type", S(dtype));
        dd.set(field, S(text));
        d.set("delta", dd);
        return write(sse("content_block_delta", d));
    }
    bool reasoning(const std::string& t) override { return delta(Kind::Thinking, "thinking_delta", "thinking", t); }
    bool content(const std::string& t) override { return delta(Kind::Text, "text_delta", "text", t); }
    bool tool_call(const ParsedToolCall& call, const std::string&) override {
        start();
        close_block();
        ++index;
        Value s = O();
        s.set("type", S("content_block_start"));
        s.set("index", I(index));
        Value cb = O();
        cb.set("type", S("tool_use"));
        cb.set("id", S(make_id("toolu_")));
        cb.set("name", S(call.name));
        cb.set("input", O());
        s.set("content_block", cb);
        write(sse("content_block_start", s));
        Value d = O();
        d.set("type", S("content_block_delta"));
        d.set("index", I(index));
        Value dd = O();
        dd.set("type", S("input_json_delta"));
        dd.set("partial_json", S(tool_args_json(call)));
        d.set("delta", dd);
        write(sse("content_block_delta", d));
        Value st = O();
        st.set("type", S("content_block_stop"));
        st.set("index", I(index));
        write(sse("content_block_stop", st));
        return ok;
    }
    void finish(const RunSummary& rs) {
        start();
        close_block();
        Value md = O();
        md.set("type", S("message_delta"));
        Value d = O();
        d.set("stop_reason", S(anthropic_stop_reason(rs)));
        d.set("stop_sequence", rs.matched_stop.empty() ? Value::null() : S(rs.matched_stop));
        md.set("delta", d);
        Value u = O();
        u.set("input_tokens", I(rs.n_prompt));
        u.set("output_tokens", I(rs.n_completion));
        md.set("usage", u);
        write(sse("message_delta", md));
        Value ms = O();
        ms.set("type", S("message_stop"));
        write(sse("message_stop", ms));
        if (ok) w.end_stream();
    }
    void error(const std::string& msg) {
        Value e = O();
        e.set("type", S("error"));
        Value inner = O();
        inner.set("type", S("api_error"));
        inner.set("message", S(msg));
        e.set("error", inner);
        write(sse("error", e));
        if (ok) w.end_stream();
    }
};

Value anthropic_response(const Prepared& p, const Collector& col, const RunSummary& rs, const std::string& model) {
    Value r = O();
    r.set("id", S(make_id("msg_")));
    r.set("type", S("message"));
    r.set("role", S("assistant"));
    r.set("model", S(model));
    Value content = A();
    if (!col.reasoning_text.empty()) {
        Value b = O();
        b.set("type", S("thinking"));
        b.set("thinking", S(col.reasoning_text));
        b.set("signature", S(""));
        content.push_back(b);
    }
    if (!col.content_text.empty()) {
        Value b = O();
        b.set("type", S("text"));
        b.set("text", S(col.content_text));
        content.push_back(b);
    }
    for (const auto& c : col.calls) {
        Value b = O();
        b.set("type", S("tool_use"));
        b.set("id", S(make_id("toolu_")));
        b.set("name", S(c.call.name));
        b.set("input", c.call.arguments);
        content.push_back(b);
    }
    r.set("content", content);
    r.set("stop_reason", S(anthropic_stop_reason(rs)));
    r.set("stop_sequence", rs.matched_stop.empty() ? Value::null() : S(rs.matched_stop));
    Value u = O();
    u.set("input_tokens", I(rs.n_prompt));
    u.set("output_tokens", I(rs.n_completion));
    r.set("usage", u);
    r.set("maavo", maavo_info(rs, p));
    return r;
}

// ---- errors ------------------------------------------------------------------------------------------------------------

std::string error_body(Api api, const ApiError& e) {
    Value r = O();
    if (api == Api::Anthropic) {
        r.set("type", S("error"));
        Value inner = O();
        inner.set("type", S(e.type));
        inner.set("message", S(e.message));
        r.set("error", inner);
    } else {
        Value inner = O();
        inner.set("message", S(e.message));
        inner.set("type", S(e.type));
        inner.set("param", Value::null());
        inner.set("code", e.code.empty() ? Value::null() : S(e.code));
        r.set("error", inner);
    }
    return r.dump(0);
}

bool is_anthropic_path(const std::string& path) { return path.rfind("/v1/messages", 0) == 0; }

} // namespace

// ---------------------------------------------------------------------------------------------------------------------
// ApiServer
// ---------------------------------------------------------------------------------------------------------------------

void ApiServer::acquire_slot() {
    std::unique_lock<std::mutex> lk(mu_);
    const std::uint64_t my = next_ticket_++;
    ++waiting_;
    // M10.4: up to max_concurrent() generations at once (1 for every backend but the concurrent scheduler), admitted in arrival order
    const int cap = std::max(1, be_.max_concurrent());
    cv_.wait(lk, [&] { return serving_ == my && running_ < cap; });
    ++serving_;
    ++running_;
    --waiting_;
    cv_.notify_all();
}

bool ApiServer::idle() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (running_ > 0 || serving_ != next_ticket_) return false;
        ++next_ticket_;
        ++serving_;
        ++running_;
    }
    struct Slot { ApiServer& a; ~Slot() { a.release_slot(); } } slot{*this};
    return be_.idle();
}

void ApiServer::release_slot() {
    std::lock_guard<std::mutex> lk(mu_);
    --running_;
    cv_.notify_all();
}

void ApiServer::handle(const HttpRequest& req, ResponseWriter& w) {
    const Api err_api = is_anthropic_path(req.path) ? Api::Anthropic : Api::OpenAIChat;
    const std::uint64_t request_counter_id = ++request_counter_;
    const std::string log_id = std::to_string(request_counter_id);
    try {
        if (req.method == "OPTIONS") {
            w.send(204, "", "",
                   {{"Access-Control-Allow-Methods", "GET, POST, OPTIONS"},
                    {"Access-Control-Allow-Headers", "authorization, content-type, x-api-key, anthropic-version, anthropic-beta"},
                    {"Access-Control-Max-Age", "86400"}});
            return;
        }
        const std::string& path = req.path;
        if (path == "/health" || path == "/") {
            Value r = O();
            r.set("status", S("ok"));
            r.set("model", S(opt_.model_id.empty() ? be_.model_name() : opt_.model_id));
            r.set("backend", S(be_.describe()));
            r.set("queued", I(waiting_.load()));
            std::vector<std::pair<std::string, double>> st;   // M10.4: backend counters (the concurrent scheduler's)
            be_.status(st);
            if (!st.empty()) {
                Value c = O();
                for (const auto& kv : st) c.set(kv.first, Value::number(kv.second));
                r.set("concurrency", c);
            }
            w.send(200, "application/json", r.dump(0));
            return;
        }
        if (path == "/metrics") {   // M13.1: numbers only, no text of any request
            local_programs_only(req);
            if (req.method != "GET") fail(405, "use GET", "method_not_allowed");
            std::uint64_t since = 0;
            if (req.query.rfind("since=", 0) == 0) since = std::strtoull(req.query.c_str() + 6, nullptr, 10);
            Value r = metrics_.json(since);
            r.set("model", S(opt_.model_id.empty() ? be_.model_name() : opt_.model_id));
            r.set("profile", S(opt_.profile.empty() ? "custom" : opt_.profile));
            r.set("backend", S(be_.describe()));
            r.set("context", I(be_.context_length()));
            r.set("queued", I(waiting_.load()));
            w.send(200, "application/json", r.dump(0));
            return;
        }
        if (path == "/cancel") {   // M13.2: POST /cancel?id=N stops running request N (the id of /metrics); for maavo-dashboard, never for a web page
            local_programs_only(req);
            if (req.method != "POST") fail(405, "use POST", "method_not_allowed");
            if (req.query.rfind("id=", 0) != 0) fail(400, "use /cancel?id=N");
            const bool found = metrics_.cancel(std::strtoull(req.query.c_str() + 3, nullptr, 10));
            if (!found) fail(404, "no such running request", "not_found");
            Value r = O();
            r.set("cancelled", Value::boolean(true));
            w.send(200, "application/json", r.dump(0));
            return;
        }
        if (!opt_.api_key.empty()) {
            std::string given = req.header("x-api-key");
            const std::string auth = req.header("authorization");
            if (given.empty() && auth.rfind("Bearer ", 0) == 0) given = auth.substr(7);
            if (given != opt_.api_key) fail(401, "invalid or missing API key", "invalid_api_key", "authentication_error");
        }
        const std::string model_id = opt_.model_id.empty() ? be_.model_name() : opt_.model_id;
        if (path == "/v1/models" || path == "/models") {
            if (req.method != "GET") fail(405, "use GET", "method_not_allowed");
            Value r = O();
            r.set("object", S("list"));
            Value data = A();
            Value m = O();
            m.set("id", S(kAnyModel));   // one entry that stays valid when another model is loaded; clients keep it in their settings
            m.set("object", S("model"));
            m.set("created", I(0));
            m.set("owned_by", S("maavo"));
            m.set("loaded_model", S(model_id));
            m.set("context_length", I(be_.context_length()));
            data.push_back(m);
            r.set("data", data);
            w.send(200, "application/json", r.dump(0));
            return;
        }
        const bool chat = path == "/v1/chat/completions" || path == "/chat/completions";
        const bool comp = path == "/v1/completions" || path == "/completions";
        const bool anth = path == "/v1/messages";
        const bool count = path == "/v1/messages/count_tokens";
        if (!chat && !comp && !anth && !count) fail(404, "unknown endpoint " + path, "not_found", "not_found_error");
        if (req.method != "POST") fail(405, "use POST", "method_not_allowed");
        const std::uint64_t t_entry = platform::now_ns();   // M9.3: request accounting (see the "[req N] timing" log line)
        Value body;
        std::string perr;
        if (!mj::parse(req.body, body, perr)) fail(400, "invalid JSON body: " + perr, "invalid_json");
        const std::uint64_t t_parse = platform::now_ns();
        if (!body.is_object()) fail(400, "the request body must be a JSON object", "invalid_json");

        // Another model is never loaded or stood in for on a request: loading takes seconds and drops every session.
        if (const Value* m = get_nonnull(body, "model")) {
            if (!m->is_string()) fail(400, "'model' must be a string", "invalid_type");
            if (const std::string& name = m->as_string(); !name.empty() && name != kAnyModel && name != model_id)
                fail(404, "model '" + name + "' is not loaded, '" + model_id + "' is. Use \"" + kAnyModel + "\" for whichever model is loaded, or load the other one first",
                     "model_not_found", anth || count ? "not_found_error" : "invalid_request_error");
        }

        Prepared p;
        p.images_ok = be_.supports_images();
        if (chat) prepare_openai_chat(body, opt_, p);
        else if (comp) prepare_completion(body, opt_, p);
        else prepare_anthropic(body, opt_, p, !count);   // /v1/messages and count_tokens share the translation
        p.model = model_id;   // replies name the model that answers, whatever the request called it
        p.session = req.header("x-maavo-session");
        if (p.sampling.needs_sampler() && !be_.supports_sampling()) {
            if (!opt_.allow_greedy_fallback)
                fail(400,
                     "this server instance cannot sample (" + be_.describe() + "): requested " + p.sampling_requested +
                         ". Send temperature 0 (or leave it out) and no penalties, or start the server with --allow-greedy-fallback to run such requests "
                         "greedily (the response then carries X-Maavo-Notes).",
                     "unsupported_sampling");
            p.notes.push_back("sampling: requested " + p.sampling_requested + "; applied greedy decoding (the backend cannot sample)");
            p.sampling = sampling::Params{};
        }

        if (!load_images(be_.chat_format(), p, opt_.image_reuse ? &image_reuse_ : nullptr, [&] { return w.peer_closed(); })) {
            if (opt_.log_requests) std::fprintf(stderr, "[req %s] client went away\n", log_id.c_str());
            return;
        }
        p.image_sources.clear();   // they point into `body`
        body = Value();

        // prompt tokens
        const std::uint64_t t_prep = platform::now_ns();
        std::uint64_t t_tmpl = t_prep;
        std::vector<std::int32_t> prompt;
        if (p.api == Api::OpenAICompletion) {
            prompt = p.prompt_is_tokens ? p.prompt_tokens : be_.tokenize(p.prompt_text, true);
        } else {
            RenderedPrompt rendered;
            std::string terr;
            if (!be_.chat_format().render(p.chat, rendered, terr)) fail(400, "chat template: " + terr, "template_error");
            p.in_reasoning = rendered.in_reasoning;
            t_tmpl = platform::now_ns();
            prompt = tokenize_chat(be_, rendered.text, rendered.images, p.images);
        }
        const std::uint64_t t_tok = platform::now_ns();
        if (prompt.empty()) fail(400, "the prompt is empty", "invalid_request");
        const int ctx = be_.context_length();
        if (ctx > 0 && static_cast<int>(prompt.size()) >= ctx)
            fail(400, "the prompt has " + std::to_string(prompt.size()) + " tokens but the context holds " + std::to_string(ctx), "context_length_exceeded");
        if (count) {
            Value r = O();
            r.set("input_tokens", I(static_cast<long long>(prompt.size())));
            w.send(200, "application/json", r.dump(0));
            return;
        }
        long long mt = p.max_tokens > 0 ? p.max_tokens : (ctx > 0 ? ctx - static_cast<long long>(prompt.size()) : 4096);
        if (opt_.max_tokens_cap > 0) mt = std::min<long long>(mt, opt_.max_tokens_cap);
        const int max_tokens = static_cast<int>(std::min<long long>(mt, INT_MAX));

        std::vector<std::pair<std::string, std::string>> hdr;
        if (!p.notes.empty()) {
            std::string n;
            for (const auto& s : p.notes) n += (n.empty() ? "" : "; ") + s;
            hdr.emplace_back("X-Maavo-Notes", n);
        }

        acquire_slot();
        struct Release { ApiServer* s; ~Release() { s->release_slot(); } } release{this};
        const std::uint64_t t_slot = platform::now_ns();
        RunSummary rs;
        bool by_operator = false;
        Metrics::Request live(metrics_, request_counter_id, p.api == Api::Anthropic ? "anthropic" : p.api == Api::OpenAICompletion ? "completion" : "chat", p.stream,
                              static_cast<int>(prompt.size()));
        const CancelFn cancel = [&] { return shutting_down_.load() || live.cancelled() || w.peer_closed(); };
        // Recorded when the generation is over, whatever happens to the response afterwards.
        const auto finished = [&] {
            // M13.2: stopped from the dashboard while the client still waits. It gets what was generated so far as a cut-off reply ("length"): an error or a dropped
            // connection would make most agents send the same request again.
            if (rs.gen.stop == StopReason::Cancelled && live.cancelled() && !shutting_down_.load() && !w.peer_closed()) {
                rs.client_gone = false;
                rs.finish = "length";
                by_operator = true;
            }
            const std::uint64_t t = platform::now_ns();
            live.finish(rs.gen, !rs.error.empty() ? "error" : rs.gen.stop == StopReason::Cancelled || rs.client_gone ? "cancelled" : rs.finish, (t_slot - t_tok) * 1e-6, (t - req.t_head_ns) * 1e-6);
        };
        const double t0 = static_cast<double>(std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
        if (!p.stream) {
            Collector col;
            rs = run_generation(be_, p, prompt, max_tokens, col, cancel, live.progress());
            finished();
            if (!rs.error.empty()) fail(500, rs.error, "backend_error", "server_error");
            if (rs.client_gone) { if (opt_.log_requests) std::fprintf(stderr, "[req %s] client went away\n", log_id.c_str()); return; }
            Value r = p.api == Api::Anthropic ? anthropic_response(p, col, rs, p.model)
                    : p.api == Api::OpenAICompletion ? Value() : chat_response(p, col, rs, p.model);
            if (p.api == Api::OpenAICompletion) {
                r = O();
                r.set("id", S(make_id("cmpl-")));
                r.set("object", S("text_completion"));
                r.set("created", I(epoch_now()));
                r.set("model", S(p.model));
                Value ch = O();
                ch.set("text", S(col.content_text));
                ch.set("index", I(0));
                ch.set("logprobs", Value::null());
                ch.set("finish_reason", S(rs.finish));
                Value cs = A();
                cs.push_back(ch);
                r.set("choices", cs);
                r.set("usage", usage_openai(rs));
                r.set("maavo", maavo_info(rs, p));
            }
            w.send(200, "application/json", r.dump(0), hdr);
        } else if (p.api == Api::OpenAIChat) {
            OpenAIChatStream s(w, p.model);
            s.headers = hdr;
            rs = run_generation(be_, p, prompt, max_tokens, s, cancel, live.progress());
            finished();
            if (!rs.error.empty() && !s.started) fail(500, rs.error, "backend_error", "server_error");
            if (!rs.error.empty()) s.error(rs.error);
            else if (!rs.client_gone) s.finish(rs, p.include_usage);
        } else if (p.api == Api::OpenAICompletion) {
            CompletionStream s(w, p.model);
            s.headers = hdr;
            rs = run_generation(be_, p, prompt, max_tokens, s, cancel, live.progress());
            finished();
            if (!rs.error.empty() && !s.started) fail(500, rs.error, "backend_error", "server_error");
            if (!rs.error.empty()) s.error(rs.error);
            else if (!rs.client_gone) s.finish(rs, p.include_usage);
        } else {
            AnthropicStream s(w, p.model, static_cast<int>(prompt.size()));
            s.headers = hdr;
            rs = run_generation(be_, p, prompt, max_tokens, s, cancel, live.progress());
            finished();
            if (!rs.error.empty() && !s.started) fail(500, rs.error, "backend_error", "server_error");
            if (!rs.error.empty()) s.error(rs.error);
            else if (!rs.client_gone) s.finish(rs);
        }
        if (opt_.log_requests) {
            const double t1 = static_cast<double>(std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
            std::fprintf(stderr, "[req %s] %s %s stream=%d prompt=%d (reused %d) gen=%d finish=%s%s setup=%.0fms prefill=%.0fms decode=%.0fms (%.2f tok/s) total=%.0fms%s\n", log_id.c_str(),
                         req.method.c_str(), req.path.c_str(), p.stream ? 1 : 0, rs.n_prompt, rs.n_reused, rs.n_completion, by_operator ? "cancelled" : !rs.error.empty() ? "error" : rs.finish.c_str(),
                         rs.client_gone ? " (client gone)" : "", rs.gen.setup_ms, rs.gen.prefill_ms, rs.gen.decode_ms, rs.gen.decode_ms > 0 && rs.n_completion > 1 ? (rs.n_completion - 1) * 1000.0 / rs.gen.decode_ms : 0.0, t1 - t0,
                         rs.malformed_tool_calls ? " MALFORMED-TOOL-CALL" : "");
            for (const auto& n : p.notes) std::fprintf(stderr, "[req %s] note: %s\n", log_id.c_str(), n.c_str());
            // M9.3: the whole request, from the complete request head to the last byte written: recv (body), parse (JSON), prep (API translation), template, tokenize, queue (waiting
            // for the engine), then the generation (backend: setup, prefill, decode, end) and the work after it (flush of the streaming stages, the final response / stream events).
            // other = whatever the named parts do not cover; it should stay near 0.
            const std::uint64_t t_end = platform::now_ns();
            auto ms = [](std::uint64_t a, std::uint64_t b) { return b >= a ? (b - a) * 1e-6 : 0.0; };
            const double req_total = ms(req.t_head_ns, t_end);
            const double recv = ms(req.t_head_ns, req.t_body_ns), wait_handler = ms(req.t_body_ns, t_entry), parse = ms(t_entry, t_parse), prep = ms(t_parse, t_prep),
                         tmpl = ms(t_prep, t_tmpl), tokz = ms(t_tmpl, t_tok), queue = ms(t_tok, t_slot);
            const double gen_named = rs.gen.setup_ms + rs.gen.prefill_ms + rs.gen.decode_ms + rs.gen.end_ms;
            const double after = ms(t_slot, t_end) - rs.gen_wall_ms - rs.flush_ms;   // response building and writes after the generation
            const double other = req_total - (recv + wait_handler + parse + prep + tmpl + tokz + queue + rs.gen_wall_ms + rs.flush_ms + after);
            std::string line;
            char b[160];
            std::snprintf(b, sizeof b, "req_total=%.1f recv=%.1f handoff=%.1f parse=%.1f prep=%.1f template=%.1f tokenize=%.1f queue=%.1f", req_total, recv, wait_handler, parse, prep, tmpl, tokz, queue);
            line += b;
            std::snprintf(b, sizeof b, " gen=%.1f (setup=%.1f prefill=%.1f decode=%.1f end=%.1f gen_other=%.1f) flush=%.1f respond=%.1f other=%.1f", rs.gen_wall_ms, rs.gen.setup_ms,
                          rs.gen.prefill_ms, rs.gen.decode_ms, rs.gen.end_ms, rs.gen_wall_ms - gen_named, rs.flush_ms, after, other);
            line += b;
            if (!rs.gen.restore.empty()) line += " restore=" + rs.gen.restore;
            for (const auto& kv : rs.gen.tags) line += " " + kv.first + "=" + kv.second;
            for (const auto& kv : rs.gen.timing) {
                if (kv.second == std::floor(kv.second) && std::fabs(kv.second) < 1e15) std::snprintf(b, sizeof b, " %s=%.0f", kv.first.c_str(), kv.second);
                else std::snprintf(b, sizeof b, " %s=%.3f", kv.first.c_str(), kv.second);
                line += b;
            }
            if (!rs.gen.timing_note.empty()) line += " note=\"" + rs.gen.timing_note + "\"";
            std::fprintf(stderr, "[req %s] timing %s\n", log_id.c_str(), line.c_str());
        }
    } catch (const ApiError& e) {
        if (opt_.log_requests) std::fprintf(stderr, "[req %s] %s %s -> %d %s\n", log_id.c_str(), req.method.c_str(), req.path.c_str(), e.status, e.message.c_str());
        if (!w.started()) w.send(e.status, "application/json", error_body(err_api, e));
    }
}

} // namespace maavo::server
