#pragma once
// Client, server and JSON helpers of the server tests (fake backend, real loopback sockets).
#include <cctype>
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <string>
#include <thread>

#include "core/json.h"
#include "models/qwen4/chat_format.h"
#include "platform/platform_net.h"
#include "server/api.h"
#include "server/fake_backend.h"
#include "server/http.h"

namespace {

using namespace maavo;
using namespace maavo::server;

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
        : backend(qwen4::chat_format(), std::move(script), ctx),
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

[[maybe_unused]] mj::Value parse_json(const std::string& text) {
    mj::Value v;
    std::string err;
    if (!mj::parse(text, v, err)) throw std::runtime_error("bad JSON from the server: " + err + "\n" + text);
    return v;
}

[[maybe_unused]] std::string str(const mj::Value& v) { return v.as_string(); }   // by value: safe to use on temporaries inside CHECK_EQ

[[maybe_unused]] const mj::Value& at(const mj::Value& v, const char* key) {
    const mj::Value* f = v.find(key);
    if (!f) throw std::runtime_error(std::string("missing key ") + key + " in " + v.dump(0));
    return *f;
}

} // namespace
