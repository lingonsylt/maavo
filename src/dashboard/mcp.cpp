#include "dashboard/mcp.h"

#include <chrono>
#include <cstdio>
#include <vector>

#include "platform/platform.h"

namespace maavo::dashboard {

using mj::Value;

namespace {

// The revisions with an `initialize` handshake. 2026-07-28 has none; clients that know it still try `initialize` first.
const char* const kVersions[] = {"2025-11-25", "2025-06-18", "2025-03-26"};

const char* const kInstructions =
    "Controls maavo, the local LLM engine of this PC (one graphics card, one model at a time, shared by all agents and programs here). "
    "Call engine_status first. Starting, switching and restarting take from a few seconds to a minute. "
    "If you yourself run on maavo: engine_stop ends your own session, and after a switch another model continues it.";

const char* const kInterrupt =
    "Do it although the engine is in use or was used in the last 10 minutes. It ends running requests and drops every agent's session. Only when the user asked for exactly that.";

std::string text(const Value& o, const char* k) { const Value* f = o.find(k); return f && f->is_string() ? f->as_string() : std::string(); }
bool flag(const Value& o, const char* k) { const Value* f = o.find(k); return f && f->is_bool() && f->as_bool(); }
Value str(std::string s) { return Value::string(std::move(s)); }

Value property(const char* type, const std::string& description) {
    Value p = Value::object();
    p.set("type", str(type));
    p.set("description", str(description));
    return p;
}

Value tool(const char* name, const char* title, const char* description, bool changes, bool choice) {
    Value t = Value::object(), schema = Value::object(), props = Value::object(), hints = Value::object();
    if (choice) {
        props.set("model", property("string", "Name of a model from engine_status, e.g. \"regular\". Omitted: keep the running one, or the default when the engine is off."));
        Value p = property("string", "auto: by the monitors plugged into the graphics card. monitors: leaves room for a desktop. headless: fastest, refused while a monitor is connected. "
                                     "Omitted: keep the running one, or auto when the engine is off.");
        Value e = Value::array();
        for (const char* m : {"auto", "monitors", "headless"}) e.push_back(str(m));
        p.set("enum", e);
        props.set("profile", p);
    }
    if (changes) props.set("interrupt", property("boolean", kInterrupt));
    schema.set("type", str("object"));
    schema.set("properties", props);
    schema.set("additionalProperties", Value::boolean(false));
    hints.set("readOnlyHint", Value::boolean(!changes));
    hints.set("destructiveHint", Value::boolean(changes));
    hints.set("openWorldHint", Value::boolean(false));
    t.set("name", str(name));
    t.set("title", str(title));
    t.set("description", str(description));
    t.set("inputSchema", schema);
    t.set("annotations", hints);
    return t;
}

const Value& tools() {
    static const Value list = [] {
        Value a = Value::array();
        a.push_back(tool("engine_status", "Engine status", "What the maavo engine is doing: state, loaded model and profile, the models it can load, requests, when it was last used, and its speed.", false, false));
        a.push_back(tool("engine_start", "Start the engine or switch it",
                         "Starts the maavo engine, or switches the running one to another model or profile. Does nothing when it already runs as asked. Waits until it is ready, at most 45 s; "
                         "if it says the engine is still starting, call engine_status until the state is ready. Switching drops every agent's session, so it is refused while the engine is in use.",
                         true, true));
        a.push_back(tool("engine_restart", "Restart the engine",
                         "Restarts the maavo engine with the same model and profile, or the given ones; starts it when it is off. Drops every agent's session, so it is refused while the engine is in use. "
                         "Waits like engine_start.",
                         true, true));
        a.push_back(tool("engine_stop", "Stop the engine", "Stops the maavo engine and frees the graphics card. Every agent that runs on it stops working, so it is refused while the engine is in use.", true, false));
        return a;
    }();
    return list;
}

// Unknown names and wrong types are refused: a misspelt "model" would otherwise restart the engine with the wrong one.
std::string bad_argument(const std::string& name, const Value& args) {
    if (!args.is_object()) return "the arguments must be an object";
    for (const Value& t : tools().items()) {
        if (text(t, "name") != name) continue;
        const Value& props = *t.find("inputSchema")->find("properties");
        for (const auto& kv : args.members()) {
            const Value* p = props.find(kv.first);
            if (!p) return "unknown argument '" + kv.first + "'";
            const bool want_bool = text(*p, "type") == "boolean";
            if (want_bool ? !kv.second.is_bool() : !kv.second.is_string()) return "'" + kv.first + "' must be a " + text(*p, "type");
            if (const Value* e = p->find("enum")) {
                bool found = false;
                for (const Value& x : e->items()) found = found || x.as_string() == kv.second.as_string();
                if (!found) return "'" + kv.first + "' must be auto, monitors or headless";
            }
        }
    }
    return "";
}

std::string seconds_ago(double s) { return s < 90 ? std::to_string(static_cast<long>(s)) + " s ago" : std::to_string(static_cast<long>(s / 60)) + " min ago"; }

// Why the engine should be left alone; "": nobody uses it.
std::string in_use(const EngineUse& u) {
    if (!u.answers) return "";
    if (!u.known) return "it does not say whether it is in use";
    if (u.running + u.queued > 0) return std::to_string(u.running) + " request(s) running, " + std::to_string(u.queued) + " waiting";
    if (u.last_s && *u.last_s < Mcp::kInUseS)
        return "its last request ended " + seconds_ago(*u.last_s) + (u.last_session.empty() ? "" : " (session " + u.last_session + ")") + ", so an agent may be between two steps. That agent may be you";
    return "";
}

} // namespace

Value Mcp::status(const EngineUse& use) {
    const Value c = control_->json();
    const Value* job = c.find("job");
    const bool starting = job && job->is_object() && flag(*job, "running");
    const std::string unit = text(c, "unit"), note = text(c, "note");
    Value v = Value::object();
    std::string state;
    if (!note.empty()) state = note;
    else if (unit == "stopping" || unit == "waiting") state = unit;
    else if (starting) state = "starting";   // in a switch the old engine may still answer
    else if (use.answers) state = !use.known ? "running, but it does not say what it is doing" : use.running + use.queued > 0 ? "working" : "ready";
    else state = unit == "running" ? "starting" : "off";
    v.set("state", str(state));
    if (unit == "waiting") v.set("waiting_for", str("another job holds the GPU lock; the engine starts when that job ends"));
    if (unit != "stopped") {
        v.set("model", str(text(c, "model")));
        v.set("profile", str(text(c, "mode")));
    } else if (use.answers) v.set("warning", str("this engine was not started by the launcher, so these tools cannot control it"));
    if (use.known) {
        v.set("context_tokens", Value::integer(use.context));
        v.set("requests_running", Value::integer(use.running));
        v.set("requests_waiting", Value::integer(use.queued));
        v.set("last_request_ended", use.last_s ? str(seconds_ago(*use.last_s)) : Value::null());
        const std::string why = in_use(use);
        v.set("in_use", Value::boolean(!why.empty()));
        if (!why.empty()) v.set("in_use_because", str(why));
    }
    const std::string monitors = text(c, "monitors");
    v.set("monitors_on_the_graphics_card", str(monitors.empty() ? "none" : monitors));
    Value models = Value::array();
    if (const Value* l = c.find("models"))
        for (const Value& m : l->items()) {
            Value x = Value::object();
            for (const char* k : {"name", "label", "id"}) x.set(k, str(text(m, k)));
            x.set("default", Value::boolean(models.items().empty()));   // the launcher takes the first one
            models.push_back(std::move(x));
        }
    v.set("models", models);
    Value speed = Value::array();   // never averaged over models or profiles
    const double now = static_cast<double>(std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count());
    for (const Group& g : store_.summary(now - 86400)) {
        if (!g.decode_tps) continue;
        Value x = Value::object();
        x.set("model", str(g.model));
        x.set("profile", str(g.profile));
        x.set("replies", Value::integer(g.counted));
        x.set("tokens_per_second", Value::number(*g.decode_tps));
        speed.push_back(std::move(x));
    }
    v.set("writing_speed_last_24_hours", speed);
    if (job && job->is_object() && !starting) {
        Value x = Value::object();
        for (const char* k : {"action", "message"}) x.set(k, str(text(*job, k)));
        x.set("ok", Value::boolean(flag(*job, "ok")));
        v.set("last_action", x);
    }
    v.set("api", str("OpenAI: http://127.0.0.1:" + std::to_string(port_) + "/v1, Anthropic: http://127.0.0.1:" + std::to_string(port_) + ", model name: auto"));
    return v;
}

Mcp::Result Mcp::with_status(bool ok, const std::string& message) {
    control_->refresh();
    Value v = Value::object();
    v.set("result", str(message));
    v.set("engine", status(engine_use(port_)));
    return {ok, v.dump(2)};
}

Mcp::Result Mcp::wait_ready(bool ours, const server::ResponseWriter* caller) {
    const std::uint64_t end = platform::now_ns() + static_cast<std::uint64_t>(wait_ms_) * 1000000;
    for (int i = 1;; ++i) {
        const Value c = control_->json();
        const Value* job = c.find("job");
        if (!(job && job->is_object() && flag(*job, "running"))) {
            if (ours && job && job->is_object() && text(*job, "action") != "stop" && !flag(*job, "ok")) return with_status(false, "The engine did not start: " + text(*job, "message"));
            if (engine_use(port_).answers) return with_status(true, "Ready");
            if (i % 8 == 0) control_->refresh();   // a few short processes
            if (text(c, "unit") == "stopped") return with_status(false, "The engine was stopped before it was ready");
        }
        if (platform::now_ns() >= end || c_.stopping() || (caller && caller->peer_closed())) break;
        platform::sleep_ms(250);
    }
    return with_status(true, "Not ready yet. The start goes on by itself: call engine_status until the state is ready. If the state is waiting, another job uses the graphics card.");
}

Mcp::Result Mcp::call(const std::string& name, const Value& args, const server::ResponseWriter* caller) {
    if (const std::string bad = bad_argument(name, args); !bad.empty()) return {false, "Nothing was done: " + bad};
    if (!control_) return {false, "unavailable: maavo-dashboard was started without --control"};
    control_->refresh();   // nobody does it while no page is open, and Control::run() accepts only models of the last list
    const EngineUse use = engine_use(port_);
    if (name == "engine_status") return {true, status(use).dump(2)};

    const Value c = control_->json();
    const std::string unit = text(c, "unit"), note = text(c, "note"), monitors = text(c, "monitors");
    if (!note.empty()) return {false, note};
    const Value* job = c.find("job");
    const bool starting = job && job->is_object() && flag(*job, "running"), off = unit == "stopped" && !starting;
    if (off && use.answers) return with_status(false, "Nothing was done: the running engine was not started by the launcher, so it must be stopped where it was started");
    std::string mode = text(args, "profile");
    const std::string model = text(args, "model");
    std::string message;

    if (name == "engine_stop" && off) return with_status(true, "The engine is already off");
    if (name == "engine_start" && !off && !starting && unit != "stopping") {
        // What is not given stays as it is. The launcher alone would go back to the default model.
        if (mode == "auto") mode = monitors.empty() ? "headless" : "monitors";
        if ((mode.empty() || mode == text(c, "mode")) && (model.empty() || model == text(c, "model")))
            return use.answers ? with_status(true, "The engine already runs like this") : wait_ready(false, caller);
    }
    if (!flag(args, "interrupt"))
        if (const std::string why = in_use(use); !why.empty())
            return with_status(false, "Nothing was done: " + why + ". Ask the user before you use interrupt: true, it ends the work of every agent on the engine");

    if (name == "engine_stop") {
        const bool ok = control_->run("stop", "", "", message);
        c_.wake();
        return with_status(ok, message);
    }
    std::string keep_mode = mode, keep_model = model;
    if (name == "engine_start" && !off && unit != "stopping") {
        if (keep_mode.empty() && (text(c, "mode") == "monitors" || text(c, "mode") == "headless")) keep_mode = text(c, "mode");
        if (keep_model.empty() && text(c, "model") != "custom") keep_model = text(c, "model");
    }
    if (!control_->run(name == "engine_start" ? "start" : "restart", keep_mode, keep_model, message)) return with_status(false, "Nothing was done: " + message);
    c_.wake();
    return wait_ready(true, caller);
}

void Mcp::handle(const server::HttpRequest& req, server::ResponseWriter& w) {
    Value reply = Value::object(), id;
    reply.set("jsonrpc", str("2.0"));
    auto error = [&](int http, int code, const std::string& message) {
        Value e = Value::object();
        e.set("code", Value::integer(code));
        e.set("message", str(message));
        reply.set("id", id);
        reply.set("error", e);
        w.send(http, "application/json", reply.dump(0));
    };
    auto result = [&](Value r) {
        reply.set("id", id);
        reply.set("result", std::move(r));
        w.send(200, "application/json", reply.dump(0));
    };
    // Browsers send Origin with a POST, and a site whose name was pointed at this PC shows in Host. Tailscale passes on its own name as Host and adds X-Forwarded-For.
    std::string host = req.header("host");
    host = host.substr(0, host.rfind(':'));
    if (req.peer.rfind("127.", 0) != 0 || (host != "127.0.0.1" && host != "localhost") || !req.header("origin").empty() || !req.header("x-forwarded-for").empty())
        return error(403, -32600, "only for programs on this PC, at http://127.0.0.1");
    if (req.method != "POST") { w.send(405, "text/plain", "use POST", {{"Allow", "POST"}}); return; }   // GET would open a stream, DELETE end a session: there are none
    if (const std::string v = req.header("mcp-protocol-version"); !v.empty()) {
        bool known = false;
        for (const char* k : kVersions) known = known || v == k;
        if (!known) return error(400, -32600, "unsupported protocol version " + v + "; this server speaks 2025-11-25, 2025-06-18 and 2025-03-26");
    }
    Value m;
    std::string err;
    if (!mj::parse(req.body, m, err)) return error(400, -32700, "unreadable JSON: " + err);
    const std::string method = m.is_object() ? text(m, "method") : "";
    const Value* rid = m.is_object() ? m.find("id") : nullptr;
    if (!m.is_object() || (method.empty() && !rid)) return error(400, -32600, "not a single JSON-RPC message");
    if (method.empty() || !rid) { w.send(202, "", ""); return; }   // an answer or a notification: nothing to say
    id = *rid;
    const Value* p = m.find("params");
    const Value none = Value::object();
    const Value& params = p && p->is_object() ? *p : none;

    if (method == "initialize") {
        std::string version = kVersions[0];
        for (const char* k : kVersions)
            if (text(params, "protocolVersion") == k) version = k;
        Value r = Value::object(), caps = Value::object(), info = Value::object();
        caps.set("tools", Value::object());
        info.set("name", str("maavo"));
        info.set("title", str("maavo engine"));
        info.set("version", str("1"));
        r.set("protocolVersion", str(version));
        r.set("capabilities", caps);
        r.set("serverInfo", info);
        r.set("instructions", str(kInstructions));
        return result(std::move(r));
    }
    if (method == "ping") return result(Value::object());
    if (method == "tools/list") {
        Value r = Value::object();
        r.set("tools", tools());
        return result(std::move(r));
    }
    if (method != "tools/call") return error(200, -32601, "unknown method " + method);

    const std::string name = text(params, "name");
    bool found = false;
    for (const Value& t : tools().items()) found = found || text(t, "name") == name;
    if (!found) return error(200, -32602, "unknown tool " + name);
    const Value* args = params.find("arguments");
    const Result r = call(name, args && !args->is_null() ? *args : none, &w);
    // Control action audit log: journalctl --user -u maavo-dashboard
    if (name != "engine_status") std::fprintf(stderr, "mcp: %s %s by %s: %s\n", name.c_str(), args ? args->dump(0).substr(0, 200).c_str() : "{}", req.header("user-agent").substr(0, 80).c_str(), r.ok ? "ok" : "refused or failed");
    Value content = Value::array(), block = Value::object(), out = Value::object();
    block.set("type", str("text"));
    block.set("text", str(r.text));
    content.push_back(std::move(block));
    out.set("content", content);
    out.set("isError", Value::boolean(!r.ok));
    result(std::move(out));
}

} // namespace maavo::dashboard
