#include "dashboard/app.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>

#include "dashboard/http_client.h"
#include "platform/platform.h"

namespace maavo::dashboard {

namespace {

constexpr int kMaxViewers = 32;   // each open page holds a thread

std::string query_text(const std::string& query, const std::string& key) {
    std::size_t p = 0;
    while (p < query.size()) {
        std::size_t e = query.find('&', p);
        if (e == std::string::npos) e = query.size();
        if (query.compare(p, key.size() + 1, key + "=") == 0) return query.substr(p + key.size() + 1, e - p - key.size() - 1);
        p = e + 1;
    }
    return "";
}
long long query_int(const std::string& query, const std::string& key, long long none) {
    const std::string s = query_text(query, key);
    return s.empty() ? none : std::strtoll(s.c_str(), nullptr, 10);
}

const std::vector<std::pair<std::string, std::string>> kHeaders = {
    {"Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"},
    {"X-Content-Type-Options", "nosniff"},
    {"Referrer-Policy", "no-referrer"},
};

// A page of another site can make the visitor's browser send a POST here, but not with a JSON content type (the browser asks first, with OPTIONS, and gets 405) and not
// without its own name in Origin.
bool from_this_page(const server::HttpRequest& req) {
    const std::string origin = req.header("origin"), type = req.header("content-type");
    const std::size_t p = origin.find("://");
    return p != std::string::npos && origin.substr(p + 3) == req.header("host") && type.rfind("application/json", 0) == 0;
}

// Requests running or waiting right now; -1: something answers but does not say.
int engine_busy(int port) {
    const HttpReply r = http_get("127.0.0.1", port, "/metrics?since=9000000000000000000", 2000);
    if (!r.connected) return 0;
    mj::Value v;
    std::string err;
    if (r.status != 200 || !mj::parse(r.body, v, err)) return -1;
    const mj::Value *a = v.find("active"), *q = v.find("queued");
    if (!a || !a->is_array() || !q || !q->is_number()) return -1;
    return static_cast<int>(a->items().size()) + static_cast<int>(q->as_number());
}

void answer(server::ResponseWriter& w, int status, const std::string& message) {
    mj::Value v = mj::Value::object();
    v.set("message", mj::Value::string(message));
    w.send(status, "application/json", v.dump(0));
}

} // namespace

bool App::host_ok(const std::string& header) const {
    const std::string h = header.substr(0, header.rfind(':'));
    return h == "localhost" || h == "127.0.0.1" || std::find(hosts_.begin(), hosts_.end(), h) != hosts_.end();
}

void App::stream(server::ResponseWriter& w) {
    if (c_.viewers() >= kMaxViewers) { w.send(503, "text/plain", "too many open pages"); return; }
    Collector::Viewer v(c_);
    if (!w.begin_stream(200, "text/event-stream")) return;
    std::string s;
    while (!c_.stopping() && !w.peer_closed()) {
        const bool fresh = v.wait(s, 5000);
        if (c_.stopping()) break;
        if (!w.write_chunk(fresh ? "data: " + s + "\n\n" : "event: ping\ndata:\n\n")) return;
    }
    w.end_stream();
}

void App::control(const server::HttpRequest& req, server::ResponseWriter& w) {
    if (!from_this_page(req)) return answer(w, 403, "only the dashboard's own page may do this");
    mj::Value v;
    std::string err;
    if (!mj::parse(req.body, v, err) || !v.is_object()) return answer(w, 400, "unreadable request");
    auto text = [&](const char* k) { const mj::Value* f = v.find(k); return f && f->is_string() ? f->as_string() : std::string(); };
    const std::string action = text("action");
    if (action == "cancel") {
        const mj::Value* id = v.find("id");
        if (!id || !id->is_number()) return answer(w, 400, "which request?");
        const HttpReply r = http_post("127.0.0.1", engine_port_, "/cancel?id=" + std::to_string(static_cast<long long>(id->as_number())), 3000);
        c_.wake();
        if (r.status == 200) return answer(w, 200, "Cancelled");
        if (r.status == 404) return answer(w, 404, "That request is no longer running, or this engine is too old to cancel");
        return answer(w, 502, r.connected ? "The engine answered " + std::to_string(r.status) + " " + r.error : "The engine does not answer: " + r.error);
    }
    if (!control_) return answer(w, 501, "unavailable: started without --control");
    const mj::Value* yes = v.find("confirm");
    if (!(yes && yes->is_bool() && yes->as_bool()))
        if (const int busy = engine_busy(engine_port_); busy != 0) return answer(w, 409, busy > 0 ? "busy" : "unknown");
    std::string message;
    const bool ok = control_->run(action, text("mode"), text("model"), message);
    control_->refresh();
    c_.wake();
    answer(w, ok ? 200 : 400, message);
}

void App::handle(const server::HttpRequest& req, server::ResponseWriter& w) {
    w.set_extra_headers(kHeaders);
    if (!host_ok(req.header("host"))) { w.send(403, "text/plain", "this name is not allowed (see --allow-host)"); return; }
    if (req.path == "/api/control" && req.method == "POST") { control(req, w); return; }
    if (req.method != "GET") { w.send(405, "text/plain", "use GET"); return; }
    if (req.path == "/api/state") { w.send(200, "application/json", c_.state()); return; }
    if (req.path == "/api/stream") { stream(w); return; }
    if (req.path == "/api/live") { w.send(200, "application/json", c_.live_history()); return; }
    if (req.path == "/api/graphs") {
        const double now = static_cast<double>(std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count());
        const long long hours = std::clamp<long long>(query_int(req.query, "hours", 0), 0, 24 * 366 * 100);
        w.send(200, "application/json", store_.graphs(hours > 0 ? now - static_cast<double>(hours) * 3600 : 0, now, query_text(req.query, "part")).dump(0));
        return;
    }
    if (req.path == "/api/requests") {
        const int limit = static_cast<int>(std::clamp<long long>(query_int(req.query, "limit", 30), 1, 500));
        mj::Value a = mj::Value::array();
        const std::vector<RequestRow> rows = store_.recent(limit, query_int(req.query, "before", 0));
        const std::vector<Run> runs = rows.empty() ? std::vector<Run>() : store_.runs(rows.back().t);
        std::size_t k = 0;   // both are newest first
        for (const RequestRow& r : rows) {
            mj::Value v = to_json(r), of = mj::Value::object();
            while (k + 1 < runs.size() && runs[k + 1].end >= r.t) ++k;
            if (k < runs.size()) {
                of.set("start", mj::Value::number(runs[k].start));
                of.set("end", mj::Value::number(runs[k].end));
                of.set("requests", mj::Value::integer(runs[k].requests));
                of.set("median", runs[k].median ? mj::Value::number(*runs[k].median) : mj::Value::null());
            }
            v.set("run", of);
            a.push_back(std::move(v));
        }
        w.send(200, "application/json", a.dump(0));
        return;
    }
    const std::string path = req.path == "/" ? "/index.html" : req.path;
    for (std::size_t i = 0; i < kAssetCount; ++i) {
        const Asset& a = kAssets[i];
        if (path != a.path) continue;
        std::string body(reinterpret_cast<const char*>(a.data), a.size);
        if (!web_dir_.empty()) {
            const platform::TextRead t = platform::read_file_text(web_dir_ + a.path);
            if (!t.ok) { w.send(500, "text/plain", t.error); return; }
            body = t.text;
        }
        w.send(200, a.type, body, {{"Cache-Control", "no-cache"}});
        return;
    }
    w.send(404, "text/plain", "not found");
}

} // namespace maavo::dashboard
