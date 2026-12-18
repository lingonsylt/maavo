// Server tests (task M9.1): CPU only, fake backend, real loopback sockets. They never touch the GPU or a model.
#include <atomic>
#include <chrono>
#include <cstdio>
#include <map>
#include <string>
#include <thread>
#include <vector>

#include "core/json.h"
#include "platform/platform.h"
#include "platform/platform_net.h"
#include "server/api.h"
#include "server/fake_backend.h"
#include "server/http.h"
#include "server/output_parser.h"
#include "server/prefix_plan.h"
#include "server/scheduler_detail.h"
#include "test_framework.h"

using namespace maavo;
using namespace maavo::server;

namespace {

// ---- helpers ----------------------------------------------------------------------------------------------------------

struct Response {
    int status = 0;
    std::map<std::string, std::string> headers;   // lower-case keys
    std::string body;                             // chunked bodies are decoded
    bool ok = false;
};

struct Client {
    platform::NetSocket s;
    std::string buf;
    explicit Client(int port) {
        std::string err;
        if (!platform::net_connect("127.0.0.1", port, 2000, s, err)) throw std::runtime_error("connect: " + err);
    }
    ~Client() { platform::net_close(s); }
    void send(const std::string& data) {
        std::string err;
        if (!platform::net_send_all(s, data.data(), data.size(), err)) throw std::runtime_error("send: " + err);
    }
    bool fill() {
        char tmp[8192];
        std::string err;
        const long n = platform::net_recv(s, tmp, sizeof tmp, 20000, err);
        if (n <= 0) return false;
        buf.append(tmp, static_cast<std::size_t>(n));
        return true;
    }
    bool line(std::string& out) {
        std::size_t p;
        while ((p = buf.find("\r\n")) == std::string::npos)
            if (!fill()) return false;
        out = buf.substr(0, p);
        buf.erase(0, p + 2);
        return true;
    }
    bool need(std::size_t n) {
        while (buf.size() < n)
            if (!fill()) return false;
        return true;
    }
    Response read_response() {
        Response r;
        std::string l;
        if (!line(l)) return r;
        if (l.size() < 12) return r;
        r.status = std::atoi(l.c_str() + 9);
        while (line(l) && !l.empty()) {
            const std::size_t c = l.find(':');
            std::string k = l.substr(0, c), v = l.substr(c + 2);
            for (char& ch : k) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
            r.headers[k] = v;
        }
        if (r.headers.count("transfer-encoding")) {
            for (;;) {
                if (!line(l)) return r;
                const std::size_t n = std::strtoull(l.c_str(), nullptr, 16);
                if (n == 0) { line(l); break; }
                if (!need(n + 2)) return r;
                r.body.append(buf, 0, n);
                buf.erase(0, n + 2);
            }
        } else if (r.headers.count("content-length")) {
            const std::size_t n = std::strtoull(r.headers["content-length"].c_str(), nullptr, 10);
            if (!need(n)) return r;
            r.body.assign(buf, 0, n);
            buf.erase(0, n);
        }
        r.ok = true;
        return r;
    }
};

std::string make_request(const std::string& method, const std::string& path, const std::string& body, const std::string& extra = "") {
    std::string r = method + " " + path + " HTTP/1.1\r\nHost: localhost\r\n" + extra;
    if (!body.empty() || method == "POST") r += "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\n";
    r += "\r\n" + body;
    return r;
}

struct TestServer {
    FakeBackend backend;
    ApiServer api;
    HttpServer http;
    std::thread th;
    int port = 0;

    explicit TestServer(FakeBackend::Script script, ServerOptions opt = ServerOptions(), int ctx = 4096)
        : backend(std::move(script), ctx),
          api(backend, [&] { opt.log_requests = false; return opt; }()),
          http([this](const HttpRequest& req, ResponseWriter& w) { api.handle(req, w); }) {
        std::string err;
        if (!http.listen("127.0.0.1", 0, err)) throw std::runtime_error("listen: " + err);
        port = http.port();
        th = std::thread([this] { std::string e; http.run(e); });
    }
    ~TestServer() {
        api.shutdown();
        http.stop();
        th.join();
    }
    Response call(const std::string& method, const std::string& path, const std::string& body = "", const std::string& extra = "") {
        Client c(port);
        c.send(make_request(method, path, body, extra + "Connection: close\r\n"));
        return c.read_response();
    }
    Response post(const std::string& path, const std::string& body, const std::string& extra = "") { return call("POST", path, body, extra); }
};

mj::Value parse_json(const std::string& text) {
    mj::Value v;
    std::string err;
    if (!mj::parse(text, v, err)) throw std::runtime_error("bad JSON from the server: " + err + "\n" + text);
    return v;
}

std::string str(const mj::Value& v) { return v.as_string(); }   // by value: safe to use on temporaries inside CHECK_EQ

const mj::Value& at(const mj::Value& v, const char* key) {
    const mj::Value* f = v.find(key);
    if (!f) throw std::runtime_error(std::string("missing key ") + key + " in " + v.dump(0));
    return *f;
}

struct SseEvent { std::string event, data; };
std::vector<SseEvent> parse_sse(const std::string& body) {
    std::vector<SseEvent> out;
    std::size_t pos = 0;
    while (pos < body.size()) {
        std::size_t e = body.find("\n\n", pos);
        if (e == std::string::npos) e = body.size();
        SseEvent ev;
        std::string blk = body.substr(pos, e - pos);
        std::size_t lp = 0;
        while (lp < blk.size()) {
            std::size_t le = blk.find('\n', lp);
            if (le == std::string::npos) le = blk.size();
            const std::string line = blk.substr(lp, le - lp);
            if (line.rfind("event: ", 0) == 0) ev.event = line.substr(7);
            else if (line.rfind("data: ", 0) == 0) ev.data += line.substr(6);
            lp = le + 1;
        }
        out.push_back(ev);
        pos = e + 2;
    }
    return out;
}

const char* kToolCallText =
    "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n"
    "<parameter=metric>\ntrue\n</parameter>\n</function>\n</tool_call>";

const char* kToolsJson =
    R"("tools":[{"type":"function","function":{"name":"get_weather","description":"Weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"},"metric":{"type":"boolean"}},"required":["city"]}}}])";

bool valid_utf8(const std::string& s) {
    Utf8Holder h;
    std::string out;
    h.push(s, out);
    return h.held() == 0 && out == s;
}

} // namespace

// ---- stream helpers -----------------------------------------------------------------------------------------------------

MAAVO_TEST(srv_utf8_holder) {
    const std::string text = "h\xC3\xA9llo \xE2\x9C\x93 \xF0\x9F\x98\x80!";
    Utf8Holder h;
    std::string out;
    for (char c : text) {
        std::string piece;
        h.push(std::string(1, c), piece);
        CHECK(valid_utf8(piece));   // every emitted delta is complete UTF-8
        out += piece;
    }
    CHECK_EQ(out, text);
    CHECK_EQ(h.held(), std::size_t(0));
    // an incomplete sequence at the end becomes U+FFFD, an invalid byte too
    Utf8Holder g;
    std::string o2;
    g.push("a\xE2\x9C", o2);
    CHECK_EQ(o2, std::string("a"));
    g.finish(o2);
    CHECK_EQ(o2, std::string("a\xEF\xBF\xBD"));
    Utf8Holder k;
    std::string o3;
    k.push("x\xFFy", o3);
    CHECK_EQ(o3, std::string("x\xEF\xBF\xBDy"));
}

MAAVO_TEST(srv_stop_matcher) {
    StopMatcher m({"STOP", "\n\n"});
    std::string out;
    CHECK(!m.push("hello ST", out));
    CHECK_EQ(out, std::string("hello "));   // "ST" may start "STOP": held back
    CHECK(!m.push("art", out));
    CHECK_EQ(out, std::string("hello STart"));
    CHECK(m.push(" wor STOP and more", out));
    CHECK_EQ(out, std::string("hello STart wor "));
    CHECK_EQ(m.matched(), std::string("STOP"));
    std::string more;
    CHECK(m.push("ignored", more));
    CHECK(more.empty());
    // a partial match that never completes is released at the end
    StopMatcher n({"abc"});
    std::string o2;
    n.push("xxab", o2);
    n.finish(o2);
    CHECK_EQ(o2, std::string("xxab"));
}

namespace {
std::string join(const std::vector<ParseEvent>& evs, ParseEvent::Kind k) {
    std::string s;
    for (const auto& e : evs)
        if (e.kind == k) s += e.text;
    return s;
}
}

MAAVO_TEST(srv_parser_reasoning_and_content) {
    OutputParser p(true, {});
    std::vector<ParseEvent> evs;
    p.feed("\n  Let me think.\nStep 2 </th", evs);
    p.feed("ink>\n\nThe answer is 4.\n\n", evs);
    p.finish(evs);
    CHECK_EQ(join(evs, ParseEvent::Kind::Reasoning), std::string("Let me think.\nStep 2"));
    CHECK_EQ(join(evs, ParseEvent::Kind::Content), std::string("The answer is 4."));
    // thinking off: the output is content from the start
    OutputParser q(false, {});
    std::vector<ParseEvent> e2;
    q.feed("Hello <b>world</b>", e2);
    q.finish(e2);
    CHECK_EQ(join(e2, ParseEvent::Kind::Content), std::string("Hello <b>world</b>"));
    CHECK(join(e2, ParseEvent::Kind::Reasoning).empty());
    // unfinished reasoning (max_tokens inside <think>) stays reasoning
    OutputParser r(true, {});
    std::vector<ParseEvent> e3;
    r.feed("still thinking", e3);
    r.finish(e3);
    CHECK_EQ(join(e3, ParseEvent::Kind::Reasoning), std::string("still thinking"));
    CHECK(join(e3, ParseEvent::Kind::Content).empty());
}

MAAVO_TEST(srv_parser_tool_call_split_anywhere) {
    ToolSchemas ts;
    ts["get_weather"] = {{"city", "string"}, {"days", "integer"}, {"metric", "boolean"}};
    const std::string text = std::string("Checking.\n\n") + kToolCallText + "\n" + kToolCallText;
    std::string reference;
    for (std::size_t step : {text.size(), std::size_t(1), std::size_t(3), std::size_t(7)}) {
        OutputParser p(false, ts);
        std::vector<ParseEvent> evs;
        for (std::size_t i = 0; i < text.size(); i += step) p.feed(text.substr(i, step), evs);
        p.finish(evs);
        std::string sig;
        for (const auto& e : evs) {
            if (e.kind == ParseEvent::Kind::ToolCall) sig += "[call " + e.call.name + " " + e.call.arguments.dump(0) + "]";
            else sig += e.text;
        }
        if (reference.empty()) reference = sig;
        CHECK_EQ(sig, reference);   // chunking never changes the result
        CHECK_EQ(p.tool_calls(), 2);
        CHECK_EQ(p.malformed(), 0);
    }
    CHECK_EQ(reference, std::string("Checking.[call get_weather {\"city\":\"Paris\",\"days\":3,\"metric\":true}][call get_weather {\"city\":\"Paris\",\"days\":3,\"metric\":true}]"));
}

MAAVO_TEST(srv_parser_parameter_types) {
    CHECK_EQ(convert_parameter("42", "integer").dump(0), std::string("42"));
    CHECK_EQ(convert_parameter("42", "string").dump(0), std::string("\"42\""));
    CHECK_EQ(convert_parameter("42", "").dump(0), std::string("\"42\""));
    CHECK_EQ(convert_parameter("4.5", "number").dump(0), std::string("4.5"));
    CHECK_EQ(convert_parameter("4.5", "integer").dump(0), std::string("\"4.5\""));   // not an integer: the text is kept
    CHECK_EQ(convert_parameter("{\"a\": [1, 2]}", "object").dump(0), std::string("{\"a\":[1,2]}"));
    CHECK_EQ(convert_parameter("not json", "object").dump(0), std::string("\"not json\""));
    CHECK_EQ(convert_parameter("false", "boolean").dump(0), std::string("false"));
    CHECK_EQ(str(convert_parameter("multi\nline", "string")), std::string("multi\nline"));
}

MAAVO_TEST(srv_parser_malformed_tool_call_is_not_dropped) {
    OutputParser p(false, {});
    std::vector<ParseEvent> evs;
    p.feed("<tool_call>\nthis is not a call\n</tool_call>after", evs);
    p.finish(evs);
    CHECK_EQ(p.malformed(), 1);
    CHECK_EQ(p.tool_calls(), 0);
    const std::string content = join(evs, ParseEvent::Kind::Content);
    CHECK(content.find("this is not a call") != std::string::npos);
    // cut off by max_tokens
    OutputParser q(false, {});
    std::vector<ParseEvent> e2;
    q.feed("<tool_call>\n<function=foo>\n<parameter=a>\nhal", e2);
    q.finish(e2);
    CHECK_EQ(q.malformed(), 1);
    CHECK(join(e2, ParseEvent::Kind::Content).find("<function=foo>") != std::string::npos);
}

MAAVO_TEST(srv_prefix_plan) {
    const std::vector<std::int32_t> fed = {1, 2, 3, 4, 5, 6};
    // pure extension: continue
    auto p = plan_prefix(fed, 4, {1, 2, 3, 4, 5, 6, 7, 8});
    CHECK(p.action == PrefixPlan::Action::Continue);
    CHECK_EQ(p.keep, 6);
    // diverges inside the last window: rollback
    p = plan_prefix(fed, 4, {1, 2, 3, 4, 9, 9});
    CHECK(p.action == PrefixPlan::Action::Rollback);
    CHECK_EQ(p.keep, 4);
    // diverges before the rollback floor: reset
    p = plan_prefix(fed, 4, {1, 2, 9, 9});
    CHECK(p.action == PrefixPlan::Action::Reset);
    // no rollback available: reset
    p = plan_prefix(fed, -1, {1, 2, 3, 4, 9, 9});
    CHECK(p.action == PrefixPlan::Action::Reset);
    // the new prompt is a prefix of the state: at least one token stays to be evaluated
    p = plan_prefix(fed, 4, {1, 2, 3, 4, 5});
    CHECK(p.action == PrefixPlan::Action::Rollback);
    CHECK_EQ(p.keep, 4);
    // identical prompt: the last token is re-evaluated
    p = plan_prefix(fed, 5, {1, 2, 3, 4, 5, 6});
    CHECK(p.action == PrefixPlan::Action::Rollback);
    CHECK_EQ(p.keep, 5);
    p = plan_prefix({}, 0, {1, 2});
    CHECK(p.action == PrefixPlan::Action::Reset);
}

// ---- HTTP + API ---------------------------------------------------------------------------------------------------------

MAAVO_TEST(srv_models_health_cors) {
    TestServer s(nullptr);
    Response r = s.call("GET", "/v1/models");
    CHECK_EQ(r.status, 200);
    mj::Value v = parse_json(r.body);
    CHECK_EQ(at(v, "object").as_string(), std::string("list"));
    CHECK_EQ(at(at(v, "data").items()[0], "id").as_string(), std::string("maavo-fake"));
    CHECK_EQ(s.call("GET", "/health").status, 200);
    CHECK_EQ(s.call("GET", "/nope").status, 404);
    r = s.call("OPTIONS", "/v1/chat/completions");
    CHECK_EQ(r.status, 204);
    CHECK(r.headers.count("access-control-allow-methods"));
    CHECK(r.headers.count("access-control-allow-origin"));
}

MAAVO_TEST(srv_http_keepalive_chunked_expect) {
    TestServer s([](const std::string&) { return std::string("hi"); });
    Client c(s.port);
    const std::string body = R"({"messages":[{"role":"user","content":"x"}]})";
    c.send(make_request("POST", "/v1/chat/completions", body));
    Response a = c.read_response();
    CHECK_EQ(a.status, 200);
    c.send(make_request("GET", "/v1/models", ""));   // second request on the same connection
    Response b = c.read_response();
    CHECK_EQ(b.status, 200);
    // chunked request body, split over two chunks
    Client d(s.port);
    const std::string h = "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n";
    const std::size_t half = body.size() / 2;
    char sz[32];
    std::string req = h;
    std::snprintf(sz, sizeof sz, "%zx\r\n", half);
    req += sz + body.substr(0, half) + "\r\n";
    std::snprintf(sz, sizeof sz, "%zx\r\n", body.size() - half);
    req += sz + body.substr(half) + "\r\n0\r\n\r\n";
    d.send(req);
    CHECK_EQ(d.read_response().status, 200);
    // Expect: 100-continue gets an interim response, then the real one
    Client e(s.port);
    e.send("POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nExpect: 100-continue\r\nContent-Length: " + std::to_string(body.size()) +
           "\r\nConnection: close\r\n\r\n");
    std::string l;
    CHECK(e.line(l));
    CHECK(l.find("100") != std::string::npos);
    CHECK(e.line(l));   // blank line after the interim response
    e.send(body);
    CHECK_EQ(e.read_response().status, 200);
    // garbage and oversize
    Client g(s.port);
    g.send("this is not http\r\n\r\n");
    CHECK_EQ(g.read_response().status, 400);
}

MAAVO_TEST(srv_chat_nonstream_reasoning_split_and_usage) {
    TestServer s([](const std::string&) { return std::string("Let me see.</think>\n\nThe answer is 4."); });
    Response r = s.post("/v1/chat/completions", R"({"model":"m","messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"2+2?"}],"max_tokens":200})");
    CHECK_EQ(r.status, 200);
    mj::Value v = parse_json(r.body);
    const mj::Value& msg = at(at(v, "choices").items()[0], "message");
    CHECK_EQ(at(msg, "content").as_string(), std::string("The answer is 4."));
    CHECK_EQ(at(msg, "reasoning_content").as_string(), std::string("Let me see."));
    CHECK_EQ(at(at(v, "choices").items()[0], "finish_reason").as_string(), std::string("stop"));
    CHECK_EQ(at(at(v, "usage"), "completion_tokens").as_integer(), 37);   // the script has 37 bytes = 37 fake tokens
    CHECK_EQ(at(at(v, "usage"), "prompt_tokens").as_integer(), static_cast<long long>(s.backend.last_prompt_text().size()));
    // the template put the generation prompt at the end, thinking on by default
    const std::string pr = s.backend.last_prompt_text();
    CHECK(pr.find("<|im_start|>system\nReasoning effort is set to high.") == 0 || pr.find("<|im_start|>system") == 0);
    CHECK(pr.size() >= 29 && pr.substr(pr.size() - 29) == "<|im_start|>assistant\n<think>");
    CHECK_EQ(at(v, "model").as_string(), std::string("m"));
}

MAAVO_TEST(srv_thinking_control) {
    TestServer s([](const std::string&) { return std::string("plain answer"); });
    auto tail = [&](const std::string& body_extra) {
        Response r = s.post("/v1/chat/completions", R"({"messages":[{"role":"user","content":"hi"}])" + body_extra + "}");
        CHECK_EQ(r.status, 200);
        const std::string p = s.backend.last_prompt_text();
        return p.substr(p.rfind("<|im_start|>assistant"));
    };
    CHECK_EQ(tail(""), std::string("<|im_start|>assistant\n<think>"));
    CHECK_EQ(tail(R"(,"enable_thinking":false)"), std::string("<|im_start|>assistant\n<think></think>"));
    CHECK_EQ(tail(R"(,"chat_template_kwargs":{"enable_thinking":false})"), std::string("<|im_start|>assistant\n<think></think>"));
    CHECK_EQ(tail(R"(,"reasoning_effort":"none")"), std::string("<|im_start|>assistant\n<think></think>"));
    CHECK_EQ(tail(R"(,"thinking":{"type":"disabled"})"), std::string("<|im_start|>assistant\n<think></think>"));
    CHECK_EQ(tail(R"(,"reasoning_effort":"low")"), std::string("<|im_start|>assistant\n<think>"));
    CHECK(s.backend.last_prompt_text().find("Reasoning effort is set to low.") != std::string::npos);
    // thinking off: the output is content, not reasoning
    Response r = s.post("/v1/chat/completions", R"({"messages":[{"role":"user","content":"hi"}],"enable_thinking":false})");
    mj::Value v = parse_json(r.body);
    const mj::Value& msg = at(at(v, "choices").items()[0], "message");
    CHECK_EQ(at(msg, "content").as_string(), std::string("plain answer"));
    CHECK(!msg.find("reasoning_content"));
    // conflicting settings come back as the template's error, 400
    r = s.post("/v1/chat/completions", R"({"messages":[{"role":"user","content":"hi"}],"enable_thinking":false,"reasoning_effort":"high"})");
    CHECK_EQ(r.status, 400);
    // server default off
    ServerOptions o;
    o.default_thinking = false;
    TestServer s2([](const std::string&) { return std::string("x"); }, o);
    s2.post("/v1/chat/completions", R"({"messages":[{"role":"user","content":"hi"}]})");
    CHECK(s2.backend.last_prompt_text().find("<think></think>") != std::string::npos);
}

MAAVO_TEST(srv_chat_stream_format) {
    TestServer s([](const std::string&) { return std::string("Hmm.</think>Hello \xE2\x9C\x93 there"); });
    Response r = s.post("/v1/chat/completions",
                        R"({"messages":[{"role":"user","content":"hi"}],"stream":true,"stream_options":{"include_usage":true}})");
    CHECK_EQ(r.status, 200);
    CHECK(r.headers["content-type"].find("text/event-stream") == 0);
    auto evs = parse_sse(r.body);
    CHECK(evs.size() >= 5);
    CHECK_EQ(evs.back().data, std::string("[DONE]"));
    // first chunk announces the role
    mj::Value first = parse_json(evs[0].data);
    CHECK_EQ(at(first, "object").as_string(), std::string("chat.completion.chunk"));
    CHECK_EQ(at(at(at(first, "choices").items()[0], "delta"), "role").as_string(), std::string("assistant"));
    std::string reasoning, content, finish;
    bool usage_seen = false;
    std::string id = at(first, "id").as_string();
    for (std::size_t i = 0; i + 1 < evs.size(); ++i) {
        mj::Value c = parse_json(evs[i].data);
        CHECK_EQ(at(c, "id").as_string(), id);
        const mj::Value& choices = at(c, "choices");
        if (choices.items().empty()) {
            usage_seen = true;
            CHECK(at(at(c, "usage"), "completion_tokens").as_integer() > 0);
            continue;
        }
        const mj::Value& d = at(choices.items()[0], "delta");
        if (const mj::Value* x = d.find("reasoning_content")) { CHECK(valid_utf8(x->as_string())); reasoning += x->as_string(); }
        if (const mj::Value* x = d.find("content")) { CHECK(valid_utf8(x->as_string())); content += x->as_string(); }
        const mj::Value& fr = at(choices.items()[0], "finish_reason");
        if (fr.is_string()) finish = fr.as_string();
    }
    CHECK_EQ(reasoning, std::string("Hmm."));
    CHECK_EQ(content, std::string("Hello \xE2\x9C\x93 there"));
    CHECK_EQ(finish, std::string("stop"));
    CHECK(usage_seen);
    // without include_usage there is no usage chunk
    r = s.post("/v1/chat/completions", R"({"messages":[{"role":"user","content":"hi"}],"stream":true})");
    for (const auto& e : parse_sse(r.body))
        if (e.data != "[DONE]") CHECK(!parse_json(e.data).find("usage"));
}

MAAVO_TEST(srv_tool_call_roundtrip_openai) {
    std::string reply = std::string("I will check.\n\n") + kToolCallText;
    TestServer s([&](const std::string&) { return reply; });
    const std::string req1 = std::string(R"({"messages":[{"role":"user","content":"Weather in Paris?"}],"enable_thinking":false,)") + kToolsJson + "}";
    Response r = s.post("/v1/chat/completions", req1);
    CHECK_EQ(r.status, 200);
    // the tool definitions reached the template
    const std::string p1 = s.backend.last_prompt_text();
    CHECK(p1.find("# Tools") != std::string::npos);
    CHECK(p1.find("\"name\": \"get_weather\"") != std::string::npos);
    mj::Value v = parse_json(r.body);
    const mj::Value& ch = at(v, "choices").items()[0];
    CHECK_EQ(at(ch, "finish_reason").as_string(), std::string("tool_calls"));
    const mj::Value& msg = at(ch, "message");
    CHECK_EQ(at(msg, "content").as_string(), std::string("I will check."));
    const mj::Value& tc = at(msg, "tool_calls").items()[0];
    const std::string call_id = at(tc, "id").as_string();
    CHECK(call_id.rfind("call_", 0) == 0);
    CHECK_EQ(at(tc, "type").as_string(), std::string("function"));
    CHECK_EQ(at(at(tc, "function"), "name").as_string(), std::string("get_weather"));
    // arguments is a JSON string with typed values (integer and boolean, not strings)
    mj::Value args = parse_json(at(at(tc, "function"), "arguments").as_string());
    CHECK_EQ(at(args, "city").as_string(), std::string("Paris"));
    CHECK_EQ(at(args, "days").as_integer(), 3);
    CHECK(at(args, "metric").as_bool());
    // second turn: send the call back with its result; the template must render both
    reply = "It is sunny.";
    const std::string req2 =
        std::string(R"({"messages":[{"role":"user","content":"Weather in Paris?"},{"role":"assistant","content":null,"tool_calls":[{"id":")") + call_id +
        R"(","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\",\"days\":3,\"metric\":true}"}}]},)" +
        R"({"role":"tool","tool_call_id":")" + call_id + R"(","content":"22C, sunny"}],"enable_thinking":false,)" + kToolsJson + "}";
    r = s.post("/v1/chat/completions", req2);
    CHECK_EQ(r.status, 200);
    const std::string p2 = s.backend.last_prompt_text();
    CHECK(p2.find("<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>") != std::string::npos);
    CHECK(p2.find("<|im_start|>tool\n22C, sunny\n<|im_end|>") != std::string::npos);
    CHECK_EQ(str(at(at(at(parse_json(r.body), "choices").items()[0], "message"), "content")), std::string("It is sunny."));
    // streaming variant: the call arrives as one tool_calls delta with index, id and name
    reply = std::string("ok\n") + kToolCallText;
    r = s.post("/v1/chat/completions", std::string(R"({"stream":true,"enable_thinking":false,"messages":[{"role":"user","content":"w"}],)") + kToolsJson + "}");
    bool saw_call = false;
    std::string finish;
    for (const auto& e : parse_sse(r.body)) {
        if (e.data == "[DONE]") continue;
        mj::Value c = parse_json(e.data);
        const mj::Value& chs = at(c, "choices");
        if (chs.items().empty()) continue;
        if (const mj::Value* t = at(chs.items()[0], "delta").find("tool_calls")) {
            saw_call = true;
            CHECK_EQ(at(t->items()[0], "index").as_integer(), 0);
            CHECK_EQ(at(at(t->items()[0], "function"), "name").as_string(), std::string("get_weather"));
        }
        if (at(chs.items()[0], "finish_reason").is_string()) finish = at(chs.items()[0], "finish_reason").as_string();
    }
    CHECK(saw_call);
    CHECK_EQ(finish, std::string("tool_calls"));
    // tool_choice none removes the tools from the prompt
    s.post("/v1/chat/completions", std::string(R"({"messages":[{"role":"user","content":"w"}],"tool_choice":"none",)") + kToolsJson + "}");
    CHECK(s.backend.last_prompt_text().find("# Tools") == std::string::npos);
}

MAAVO_TEST(srv_anthropic_nonstream) {
    std::string reply = std::string("Need a tool.</think>Let me look.\n") + kToolCallText;
    TestServer s([&](const std::string&) { return reply; });
    const std::string body =
        std::string(R"({"model":"claude-x","max_tokens":500,"system":[{"type":"text","text":"Sys."}],"thinking":{"type":"enabled","budget_tokens":1000},)") +
        R"("messages":[{"role":"user","content":[{"type":"text","text":"Weather in Paris?"}]}],)" +
        R"("tools":[{"name":"get_weather","description":"Weather","input_schema":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"},"metric":{"type":"boolean"}}}}]})";
    Response r = s.post("/v1/messages", body);
    CHECK_EQ(r.status, 200);
    mj::Value v = parse_json(r.body);
    CHECK_EQ(at(v, "type").as_string(), std::string("message"));
    CHECK_EQ(at(v, "role").as_string(), std::string("assistant"));
    CHECK_EQ(at(v, "stop_reason").as_string(), std::string("tool_use"));
    const auto& blocks = at(v, "content").items();
    CHECK_EQ(blocks.size(), std::size_t(3));
    CHECK_EQ(at(blocks[0], "type").as_string(), std::string("thinking"));
    CHECK_EQ(at(blocks[0], "thinking").as_string(), std::string("Need a tool."));
    CHECK_EQ(at(blocks[1], "type").as_string(), std::string("text"));
    CHECK_EQ(at(blocks[1], "text").as_string(), std::string("Let me look."));
    CHECK_EQ(at(blocks[2], "type").as_string(), std::string("tool_use"));
    CHECK_EQ(at(at(blocks[2], "input"), "days").as_integer(), 3);   // input is an object, typed from the schema
    CHECK(at(blocks[2], "id").as_string().rfind("toolu_", 0) == 0);
    CHECK(at(at(v, "usage"), "input_tokens").as_integer() > 0);
    CHECK(at(at(v, "usage"), "output_tokens").as_integer() > 0);
    CHECK(r.headers.count("x-maavo-notes"));                        // budget_tokens is accepted but not enforced, and says so
    CHECK(s.backend.last_prompt_text().find("Sys.") != std::string::npos);
    // thinking is off unless asked for
    s.post("/v1/messages", R"({"max_tokens":50,"messages":[{"role":"user","content":"hi"}]})");
    CHECK(s.backend.last_prompt_text().find("<think></think>") != std::string::npos);
    // tool_result round trip in Anthropic form
    reply = "Sunny.";
    const std::string t2 =
        R"({"max_tokens":50,"messages":[{"role":"user","content":"w?"},{"role":"assistant","content":[{"type":"thinking","thinking":"hmm","signature":"x"},{"type":"tool_use","id":"toolu_1","name":"get_weather","input":{"city":"Paris"}}]},)"
        R"({"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_1","content":[{"type":"text","text":"22C"}]}]}]})";
    r = s.post("/v1/messages", t2);
    CHECK_EQ(r.status, 200);
    const std::string p = s.backend.last_prompt_text();
    CHECK(p.find("<think>hmm</think>") != std::string::npos);
    CHECK(p.find("<function=get_weather>\n<parameter=city>\nParis\n</parameter>") != std::string::npos);
    CHECK(p.find("<|im_start|>tool\n22C\n<|im_end|>") != std::string::npos);
    CHECK_EQ(str(at(parse_json(r.body), "stop_reason")), std::string("end_turn"));
    // max_tokens is required; count_tokens works without it
    CHECK_EQ(s.post("/v1/messages", R"({"messages":[{"role":"user","content":"hi"}]})").status, 400);
    r = s.post("/v1/messages/count_tokens", R"({"messages":[{"role":"user","content":"hi"}]})");
    CHECK_EQ(r.status, 200);
    CHECK(at(parse_json(r.body), "input_tokens").as_integer() > 0);
    // errors use the Anthropic shape
    r = s.post("/v1/messages", "{}");
    CHECK_EQ(r.status, 400);
    CHECK_EQ(str(at(parse_json(r.body), "type")), std::string("error"));
}

MAAVO_TEST(srv_anthropic_stream_event_sequence) {
    TestServer s([](const std::string&) { return std::string("Think.</think>Answer.\n") + kToolCallText; });
    Response r = s.post("/v1/messages",
                        std::string(R"({"max_tokens":300,"stream":true,"thinking":{"type":"enabled","budget_tokens":100},"messages":[{"role":"user","content":"hi"}],)") +
                            R"("tools":[{"name":"get_weather","input_schema":{"type":"object","properties":{"days":{"type":"integer"}}}}]})");
    CHECK_EQ(r.status, 200);
    auto evs = parse_sse(r.body);
    std::vector<std::string> names;
    for (const auto& e : evs) names.push_back(e.event);
    CHECK_EQ(names.front(), std::string("message_start"));
    CHECK_EQ(names.back(), std::string("message_stop"));
    CHECK_EQ(names[names.size() - 2], std::string("message_delta"));
    // every event's data carries its own type; blocks open, delta and close in order with growing indexes
    std::vector<std::string> blocks;   // type of each opened block
    int open_idx = -1, next_idx = 0;
    std::string thinking, text, json;
    for (const auto& e : evs) {
        mj::Value d = parse_json(e.data);
        CHECK_EQ(at(d, "type").as_string(), e.event);
        if (e.event == "content_block_start") {
            CHECK_EQ(open_idx, -1);
            CHECK_EQ(at(d, "index").as_integer(), next_idx);
            open_idx = next_idx++;
            blocks.push_back(at(at(d, "content_block"), "type").as_string());
        } else if (e.event == "content_block_delta") {
            CHECK_EQ(at(d, "index").as_integer(), open_idx);
            const mj::Value& dd = at(d, "delta");
            const std::string t = at(dd, "type").as_string();
            if (t == "thinking_delta") thinking += at(dd, "thinking").as_string();
            else if (t == "text_delta") text += at(dd, "text").as_string();
            else if (t == "input_json_delta") json += at(dd, "partial_json").as_string();
            else CHECK(t == "signature_delta");
        } else if (e.event == "content_block_stop") {
            CHECK_EQ(at(d, "index").as_integer(), open_idx);
            open_idx = -1;
        } else if (e.event == "message_delta") {
            CHECK_EQ(at(at(d, "delta"), "stop_reason").as_string(), std::string("tool_use"));
            CHECK(at(at(d, "usage"), "output_tokens").as_integer() > 0);
        } else if (e.event == "message_start") {
            CHECK(at(at(at(d, "message"), "usage"), "input_tokens").as_integer() > 0);
        }
    }
    CHECK_EQ(open_idx, -1);
    CHECK_EQ(blocks.size(), std::size_t(3));
    CHECK_EQ(blocks[0], std::string("thinking"));
    CHECK_EQ(blocks[1], std::string("text"));
    CHECK_EQ(blocks[2], std::string("tool_use"));
    CHECK_EQ(thinking, std::string("Think."));
    CHECK_EQ(text, std::string("Answer."));
    CHECK_EQ(parse_json(json).dump(0), std::string("{\"city\":\"Paris\",\"days\":3,\"metric\":\"true\"}"));   // "metric" has no schema here: stays a string
}

MAAVO_TEST(srv_completions_endpoint) {
    TestServer s([](const std::string& prompt) { return "echo:" + prompt; });
    Response r = s.post("/v1/completions", R"({"prompt":"abc","max_tokens":50})");
    CHECK_EQ(r.status, 200);
    mj::Value v = parse_json(r.body);
    CHECK_EQ(at(v, "object").as_string(), std::string("text_completion"));
    CHECK_EQ(at(at(v, "choices").items()[0], "text").as_string(), std::string("echo:abc"));   // raw prompt, no chat template, no interpretation
    CHECK_EQ(at(at(v, "usage"), "prompt_tokens").as_integer(), 3);
    // output that looks like tags is left alone
    TestServer t([](const std::string&) { return std::string("<think>x</think><tool_call>y</tool_call>"); });
    v = parse_json(t.post("/v1/completions", R"({"prompt":"p"})").body);
    CHECK_EQ(at(at(v, "choices").items()[0], "text").as_string(), std::string("<think>x</think><tool_call>y</tool_call>"));
    // stream
    r = s.post("/v1/completions", R"({"prompt":"abc","stream":true})");
    std::string text;
    for (const auto& e : parse_sse(r.body))
        if (e.data != "[DONE]")
        {
            const mj::Value chunk = parse_json(e.data);
            for (const auto& c : at(chunk, "choices").items()) text += at(c, "text").as_string();
        }
    CHECK_EQ(text, std::string("echo:abc"));
    // token-id prompt
    r = s.post("/v1/completions", R"({"prompt":[104,105]})");
    CHECK_EQ(str(at(at(parse_json(r.body), "choices").items()[0], "text")), std::string("echo:hi"));
}

MAAVO_TEST(srv_stop_sequences_and_max_tokens) {
    TestServer s([](const std::string&) { return std::string("alpha beta END gamma delta"); });
    Response r = s.post("/v1/chat/completions", R"({"messages":[{"role":"user","content":"x"}],"enable_thinking":false,"stop":["END"]})");
    mj::Value v = parse_json(r.body);
    CHECK_EQ(at(at(at(v, "choices").items()[0], "message"), "content").as_string(), std::string("alpha beta "));   // the space before the stop sequence is text
    CHECK_EQ(at(at(v, "choices").items()[0], "finish_reason").as_string(), std::string("stop"));
    // stop sequence split across tokens in a stream: nothing of it leaks
    r = s.post("/v1/chat/completions", R"({"messages":[{"role":"user","content":"x"}],"enable_thinking":false,"stop":"EN","stream":true})");
    std::string content;
    for (const auto& e : parse_sse(r.body))
        if (e.data != "[DONE]") {
            const mj::Value chunk = parse_json(e.data);
            for (const auto& c : at(chunk, "choices").items())
                if (const mj::Value* x = at(c, "delta").find("content")) content += x->as_string();
        }
    CHECK_EQ(content, std::string("alpha beta "));
    // max_tokens
    r = s.post("/v1/chat/completions", R"({"messages":[{"role":"user","content":"x"}],"enable_thinking":false,"max_tokens":5})");
    v = parse_json(r.body);
    CHECK_EQ(at(at(v, "choices").items()[0], "finish_reason").as_string(), std::string("length"));
    CHECK_EQ(at(at(v, "usage"), "completion_tokens").as_integer(), 5);
    CHECK_EQ(at(at(at(v, "choices").items()[0], "message"), "content").as_string(), std::string("alpha"));
    // Anthropic stop_sequences
    r = s.post("/v1/messages", R"({"max_tokens":100,"stop_sequences":["beta"],"messages":[{"role":"user","content":"x"}]})");
    v = parse_json(r.body);
    CHECK_EQ(at(v, "stop_reason").as_string(), std::string("stop_sequence"));
    CHECK_EQ(at(v, "stop_sequence").as_string(), std::string("beta"));
    r = s.post("/v1/messages", R"({"max_tokens":3,"messages":[{"role":"user","content":"x"}]})");
    CHECK_EQ(str(at(parse_json(r.body), "stop_reason")), std::string("max_tokens"));
}

MAAVO_TEST(srv_sampling_policy_is_explicit) {
    TestServer s([](const std::string&) { return std::string("ok"); });
    const std::string msgs = R"("messages":[{"role":"user","content":"x"}])";
    // greedy requests, with the filters that cannot change the argmax
    CHECK_EQ(s.post("/v1/chat/completions", "{" + msgs + R"(,"temperature":0,"top_p":0.9,"top_k":20,"min_p":0.1,"seed":3})").status, 200);
    CHECK(!s.backend.last_options().sampling.needs_sampler());
    CHECK_EQ(s.post("/v1/chat/completions", "{" + msgs + "}").status, 200);
    CHECK(!s.backend.last_options().sampling.needs_sampler());
    // sampled requests are passed to the backend (M5.3) with every parameter
    Response r = s.post("/v1/chat/completions", "{" + msgs + R"(,"temperature":0.7,"top_p":0.95,"top_k":20,"min_p":0.05,"presence_penalty":1.5,"frequency_penalty":0.25,"repeat_penalty":1.1,"repeat_last_n":128,"seed":12345})");
    CHECK_EQ(r.status, 200);
    GenOptions go = s.backend.last_options();
    CHECK(go.sampling.needs_sampler());
    CHECK(go.sampling.temperature == 0.7f && go.sampling.top_p == 0.95f && go.sampling.top_k == 20 && go.sampling.min_p == 0.05f);
    CHECK(go.sampling.presence_penalty == 1.5f && go.sampling.frequency_penalty == 0.25f && go.sampling.repeat_penalty == 1.1f && go.sampling.penalty_last_n == 128);
    CHECK_EQ(static_cast<long long>(go.seed), 12345LL);
    mj::Value v = parse_json(r.body);
    CHECK_EQ(at(at(v, "maavo"), "sampling").as_string(), std::string("sampled"));
    CHECK_EQ(at(at(v, "maavo"), "seed").as_integer(), 12345);
    // no seed in the request: a random one is chosen and reported, and differs between requests
    r = s.post("/v1/chat/completions", "{" + msgs + R"(,"temperature":0.7})");
    CHECK_EQ(r.status, 200);
    const long long seed1 = at(at(parse_json(r.body), "maavo"), "seed").as_integer();
    CHECK_EQ(static_cast<long long>(s.backend.last_options().seed), seed1);
    r = s.post("/v1/chat/completions", "{" + msgs + R"(,"temperature":0.7})");
    CHECK(at(at(parse_json(r.body), "maavo"), "seed").as_integer() != seed1);
    // Anthropic and legacy completions take the same parameters
    CHECK_EQ(s.post("/v1/messages", R"({"max_tokens":9,"temperature":1.0,"top_k":40,"messages":[{"role":"user","content":"x"}]})").status, 200);
    CHECK(s.backend.last_options().sampling.top_k == 40 && s.backend.last_options().sampling.temperature == 1.0f);
    CHECK_EQ(s.post("/v1/completions", R"({"prompt":"x","temperature":0.2,"repetition_penalty":1.3})").status, 200);
    CHECK(s.backend.last_options().sampling.repeat_penalty == 1.3f);
    // a penalty alone needs the sampler too, while temperature stays greedy
    CHECK_EQ(s.post("/v1/chat/completions", "{" + msgs + R"(,"presence_penalty":1.5})").status, 200);
    CHECK(s.backend.last_options().sampling.greedy() && s.backend.last_options().sampling.needs_sampler());
    // invalid values are refused, not clamped
    for (const char* bad : {R"("temperature":-1)", R"("top_p":1.5)", R"("min_p":-0.1)", R"("repeat_penalty":-2)", R"("seed":-1)", R"("seed":1.5)", R"("temperature":"hot")", R"("repeat_last_n":-5)"}) {
        r = s.post("/v1/chat/completions", "{" + msgs + "," + bad + "}");
        CHECK_EQ(r.status, 400);
    }
    // other unsupported parameters are still refused
    CHECK_EQ(s.post("/v1/chat/completions", "{" + msgs + R"(,"n":2})").status, 400);
    CHECK_EQ(s.post("/v1/chat/completions", "{" + msgs + R"(,"logprobs":true})").status, 400);
    CHECK_EQ(s.post("/v1/chat/completions", "{" + msgs + R"(,"logit_bias":{"5":1}})").status, 400);
    CHECK_EQ(s.post("/v1/chat/completions", "{" + msgs + R"(,"response_format":{"type":"json_object"}})").status, 400);
    CHECK_EQ(s.post("/v1/chat/completions", "{" + msgs + R"(,"tool_choice":"required"})").status, 400);
    CHECK_EQ(s.post("/v1/messages", R"({"max_tokens":9,"tool_choice":{"type":"any"},"messages":[{"role":"user","content":"x"}]})").status, 400);
    // images are refused, not turned into a placeholder the model cannot see
    r = s.post("/v1/chat/completions", R"({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}}]}]})");
    CHECK_EQ(r.status, 400);
    CHECK(r.body.find("vision") != std::string::npos);
    // a backend that cannot sample: a clear error, never a silent greedy run
    s.backend.set_supports_sampling(false);
    r = s.post("/v1/chat/completions", "{" + msgs + R"(,"temperature":0.7})");
    CHECK_EQ(r.status, 400);
    v = parse_json(r.body);
    CHECK_EQ(at(at(v, "error"), "code").as_string(), std::string("unsupported_sampling"));
    CHECK(at(at(v, "error"), "message").as_string().find("temperature=0.7") != std::string::npos);
    CHECK_EQ(s.post("/v1/chat/completions", "{" + msgs + R"(,"presence_penalty":1.5})").status, 400);
    CHECK_EQ(s.post("/v1/chat/completions", "{" + msgs + R"(,"temperature":0})").status, 200);   // greedy still works
    // explicit fallback mode: runs greedy and says so
    ServerOptions o;
    o.allow_greedy_fallback = true;
    TestServer f([](const std::string&) { return std::string("ok"); }, o);
    f.backend.set_supports_sampling(false);
    r = f.post("/v1/chat/completions", "{" + msgs + R"(,"temperature":0.7})");
    CHECK_EQ(r.status, 200);
    CHECK(r.headers["x-maavo-notes"].find("applied greedy") != std::string::npos);
    CHECK(!f.backend.last_options().sampling.needs_sampler());
    v = parse_json(r.body);
    CHECK_EQ(at(at(v, "maavo"), "sampling").as_string(), std::string("greedy"));
    CHECK(at(at(v, "maavo"), "notes").items().size() == 1);
    // a backend that can sample never gets the note
    f.backend.set_supports_sampling(true);
    r = f.post("/v1/chat/completions", "{" + msgs + R"(,"temperature":0.7})");
    CHECK(r.headers.count("x-maavo-notes") == 0);
    CHECK(f.backend.last_options().sampling.needs_sampler());
}

MAAVO_TEST(srv_default_sampling_fills_omitted_parameters) {
    ServerOptions o;
    o.use_default_sampling = true;
    o.default_sampling.temperature = 0.6f;
    o.default_sampling.top_k = 20;
    o.default_sampling.top_p = 0.95f;
    o.default_sampling_source = "test source";
    TestServer s([](const std::string&) { return std::string("ok"); }, o);
    const std::string msgs = R"("messages":[{"role":"user","content":"x"}])";
    Response r = s.post("/v1/chat/completions", "{" + msgs + "}");
    CHECK_EQ(r.status, 200);
    CHECK(s.backend.last_options().sampling.temperature == 0.6f && s.backend.last_options().sampling.top_k == 20 && s.backend.last_options().sampling.top_p == 0.95f);
    CHECK(r.headers["x-maavo-notes"].find("test source") != std::string::npos);
    // explicit temperature 0 stays greedy; an explicit parameter overrides, the others keep the defaults
    CHECK_EQ(s.post("/v1/chat/completions", "{" + msgs + R"(,"temperature":0})").status, 200);
    CHECK(!s.backend.last_options().sampling.needs_sampler());
    CHECK_EQ(s.post("/v1/chat/completions", "{" + msgs + R"(,"temperature":0.3,"top_k":5})").status, 200);
    CHECK(s.backend.last_options().sampling.temperature == 0.3f && s.backend.last_options().sampling.top_k == 5 && s.backend.last_options().sampling.top_p == 0.95f);
}

MAAVO_TEST(srv_errors_and_auth) {
    ServerOptions o;
    o.api_key = "secret";
    TestServer s([](const std::string&) { return std::string("ok"); }, o, 600);
    CHECK_EQ(s.post("/v1/chat/completions", R"({"messages":[{"role":"user","content":"x"}]})").status, 401);
    const std::string auth = "Authorization: Bearer secret\r\n";
    CHECK_EQ(s.post("/v1/chat/completions", R"({"messages":[{"role":"user","content":"x"}]})", auth).status, 200);
    CHECK_EQ(s.post("/v1/messages", R"({"max_tokens":5,"messages":[{"role":"user","content":"x"}]})", "x-api-key: secret\r\n").status, 200);
    CHECK_EQ(s.call("GET", "/health").status, 200);   // health needs no key
    Response r = s.post("/v1/chat/completions", "{not json", auth);
    CHECK_EQ(r.status, 400);
    CHECK_EQ(str(at(at(parse_json(r.body), "error"), "code")), std::string("invalid_json"));
    CHECK_EQ(s.post("/v1/chat/completions", R"({"messages":[]})", auth).status, 400);
    CHECK_EQ(s.call("GET", "/v1/chat/completions", "", auth).status, 405);
    // prompt longer than the (600 token) context
    r = s.post("/v1/chat/completions", std::string(R"({"messages":[{"role":"user","content":")") + std::string(700, 'a') + R"("}]})", auth);
    CHECK_EQ(r.status, 400);
    CHECK_EQ(str(at(at(parse_json(r.body), "error"), "code")), std::string("context_length_exceeded"));
    // backend failure: 500 as JSON in both modes (nothing was streamed yet)
    s.backend.fail_next("engine exploded");
    r = s.post("/v1/chat/completions", R"({"messages":[{"role":"user","content":"x"}]})", auth);
    CHECK_EQ(r.status, 500);
    CHECK(r.body.find("engine exploded") != std::string::npos);
    s.backend.fail_next("engine exploded again");
    r = s.post("/v1/chat/completions", R"({"stream":true,"messages":[{"role":"user","content":"x"}]})", auth);
    CHECK_EQ(r.status, 500);
    // the server survives and keeps serving
    CHECK_EQ(s.post("/v1/chat/completions", R"({"messages":[{"role":"user","content":"x"}]})", auth).status, 200);
}

MAAVO_TEST(srv_client_disconnect_cancels_generation) {
    TestServer s([](const std::string&) { return std::string(2000, 'z'); });
    s.backend.set_token_delay_ms(2);
    {
        Client c(s.port);
        c.send(make_request("POST", "/v1/chat/completions", R"({"stream":true,"enable_thinking":false,"messages":[{"role":"user","content":"x"}]})"));
        // read a little, then hang up
        CHECK(c.fill());
    }
    for (int i = 0; i < 400 && s.backend.generate_calls() == 0; ++i) platform::sleep_ms(5);
    // wait until the generation has ended (it must stop long before 2000 tokens x 2 ms)
    const auto t0 = std::chrono::steady_clock::now();
    for (;;) {
        Response h = s.call("GET", "/health");   // not queued behind the generation: health bypasses the slot
        if (s.backend.last_stop() == StopReason::Cancelled || s.backend.last_stop() == StopReason::Callback) break;
        CHECK(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(3));
        platform::sleep_ms(10);
    }
    CHECK(s.backend.last_stop() == StopReason::Cancelled || s.backend.last_stop() == StopReason::Callback);
    // a non-streaming client that hangs up is noticed too
    {
        Client c(s.port);
        c.send(make_request("POST", "/v1/chat/completions", R"({"enable_thinking":false,"messages":[{"role":"user","content":"x"}]})"));
        platform::sleep_ms(30);
    }
    const auto t1 = std::chrono::steady_clock::now();
    while (s.backend.last_stop() != StopReason::Cancelled) {
        CHECK(std::chrono::steady_clock::now() - t1 < std::chrono::seconds(3));
        platform::sleep_ms(10);
    }
}

MAAVO_TEST(srv_requests_are_serialised_in_a_queue) {
    TestServer s([](const std::string&) { return std::string("0123456789"); });
    s.backend.set_token_delay_ms(3);
    std::vector<std::thread> ts;
    std::atomic<int> ok{0};
    for (int i = 0; i < 4; ++i)
        ts.emplace_back([&] {
            Response r = s.post("/v1/chat/completions", R"({"enable_thinking":false,"messages":[{"role":"user","content":"x"}]})");
            if (r.status == 200) ++ok;
        });
    for (auto& t : ts) t.join();
    CHECK_EQ(ok.load(), 4);
    CHECK_EQ(s.backend.generate_calls(), 4);
    CHECK_EQ(s.backend.max_concurrent(), 1);   // never two generations at once
}

// ---- M9.3: platform calls used by the request accounting and the engram mapping -----------------------------------------------------------------
MAAVO_TEST(srv_m93_platform_faults_and_mapping) {
    const maavo::platform::FaultCounts a = maavo::platform::process_faults();
    const maavo::platform::FaultCounts ta = maavo::platform::thread_faults();
    CHECK(a.ok);
    CHECK(ta.ok);
    // fresh anonymous pages fault on first touch (minor faults of this thread and of the process)
    std::vector<char> v(64u << 20);
    for (std::size_t i = 0; i < v.size(); i += 4096) v[i] = static_cast<char>(i);
    const maavo::platform::FaultCounts b = maavo::platform::process_faults();
    const maavo::platform::FaultCounts tb = maavo::platform::thread_faults();
    CHECK(b.ok && tb.ok);
    CHECK(b.minor + b.major > a.minor + a.major);
    CHECK(tb.minor + tb.major > ta.minor + ta.major);
    CHECK(b.minor + b.major >= tb.minor + tb.major - (ta.minor + ta.major));
    const maavo::platform::CpuTime ct = maavo::platform::cpu_time();
    CHECK(ct.ok && ct.process_ns >= ct.thread_ns);

    // a file mapping: range advice, prefetch hint and residency
    const std::string path = maavo::platform::temp_dir() + "/maavo_m93_map_" + std::to_string(maavo::platform::now_ns()) + ".bin";
    {
        FILE* f = std::fopen(path.c_str(), "wb");
        CHECK(f != nullptr);
        std::vector<unsigned char> d(1u << 20);
        for (std::size_t i = 0; i < d.size(); ++i) d[i] = static_cast<unsigned char>(i * 7);
        CHECK(std::fwrite(d.data(), 1, d.size(), f) == d.size());
        std::fclose(f);
    }
    maavo::platform::MapResult mr = maavo::platform::map_file_readonly(path);
    CHECK(mr.ok);
    const auto* base = static_cast<const unsigned char*>(mr.file.data);
    std::string err;
    CHECK(maavo::platform::advise_mapped_range(mr.file, base + 100, 5000, maavo::platform::MapAdvice::Random, err));
    CHECK(!maavo::platform::advise_mapped_range(mr.file, base + mr.file.size - 10, 5000, maavo::platform::MapAdvice::Random, err));   // outside the mapping: refused
    CHECK(err.rfind("unavailable:", 0) == 0);
    const void* ptrs[3] = {base + 4096 * 3 + 5, base + 4096 * 100, base + 999999};
    maavo::platform::prefetch_mapped(mr.file, ptrs, 3, 72);
    unsigned acc = 0;
    for (const void* p : ptrs) acc += *static_cast<const unsigned char*>(p);   // the data is unchanged by the hints
    CHECK_EQ(acc, static_cast<unsigned>(static_cast<unsigned char>((4096 * 3 + 5) * 7)) + static_cast<unsigned char>(4096 * 100 * 7) + static_cast<unsigned char>(999999u * 7));
    bool known = false;
    const bool res = maavo::platform::mapped_resident(base + 4096 * 100, 72, known);
    CHECK(known);
    CHECK(res);   // just read
    maavo::platform::unmap_file(mr.file);
    std::string derr;
    maavo::platform::delete_file(path, derr);
}

MAAVO_TEST(srv_scheduler_completion_and_catchup_failure) {
    struct Job { Job* next_done = nullptr; bool done = false; };
    scheduler_detail::Completions<Job> pending;
    Job first, second;
    pending.retire(first);
    const std::vector<std::vector<float>> log{{1}, {2}};
    const auto rows = scheduler_detail::catchup_rows(log, 5, 6, 7);
    CHECK(rows.size() == 1 && rows[0] == log[1].data());
    bool failed = false;
    try {
        (void)scheduler_detail::catchup_rows(log, 5, 5, 8);
    } catch (const std::runtime_error&) {
        failed = true;
        pending.retire(second);
    }
    CHECK(failed && !first.done && !second.done);
    pending.publish();
    CHECK(first.done && second.done);
    pending.publish();
}

MAAVO_TEST(srv_scheduler_shared_page_budget) {
    int available = 11;
    CHECK(scheduler_detail::reserve_pages(available, 10));
    CHECK(!scheduler_detail::reserve_pages(available, 10));
    CHECK(available == 1);
    CHECK(scheduler_detail::reserve_pages(available, 0));
    CHECK(scheduler_detail::reserve_pages(available, 1));
    CHECK(available == 0);
}
