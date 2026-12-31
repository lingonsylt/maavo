#include "server/http.h"

#include "platform/platform.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <system_error>
#include <thread>

namespace maavo::server {

std::string http_reason(int status) {
    switch (status) {
        case 100: return "Continue";
        case 200: return "OK";
        case 202: return "Accepted";
        case 204: return "No Content";
        case 400: return "Bad Request";
        case 401: return "Unauthorized";
        case 403: return "Forbidden";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 408: return "Request Timeout";
        case 411: return "Length Required";
        case 413: return "Payload Too Large";
        case 422: return "Unprocessable Entity";
        case 429: return "Too Many Requests";
        case 431: return "Request Header Fields Too Large";
        case 500: return "Internal Server Error";
        case 501: return "Not Implemented";
        case 503: return "Service Unavailable";
        default: return "Status";
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// ResponseWriter
// ---------------------------------------------------------------------------------------------------------------------

bool ResponseWriter::raw(std::string_view data) {
    if (failed_) return false;
    std::string err;
    if (!platform::net_send_all(sock_, data.data(), data.size(), err)) { failed_ = true; return false; }
    return true;
}

std::string ResponseWriter::head(int status, const std::string& content_type, const std::vector<std::pair<std::string, std::string>>& extra,
                                 bool chunked, std::size_t length) const {
    std::string h = "HTTP/1.1 " + std::to_string(status) + " " + http_reason(status) + "\r\n";
    h += "Server: maavo\r\n";
    if (!content_type.empty()) h += "Content-Type: " + content_type + "\r\n";
    if (chunked) h += "Transfer-Encoding: chunked\r\nCache-Control: no-cache\r\nX-Accel-Buffering: no\r\n";
    else h += "Content-Length: " + std::to_string(length) + "\r\n";
    if (cors_) h += "Access-Control-Allow-Origin: *\r\n";
    h += keep_alive_ ? "Connection: keep-alive\r\n" : "Connection: close\r\n";
    for (const auto& kv : default_extra_) h += kv.first + ": " + kv.second + "\r\n";
    for (const auto& kv : extra) h += kv.first + ": " + kv.second + "\r\n";
    h += "\r\n";
    return h;
}

bool ResponseWriter::send(int status, const std::string& content_type, const std::string& body,
                          const std::vector<std::pair<std::string, std::string>>& extra) {
    if (started_) return false;
    started_ = true;
    std::string out = head(status, content_type, extra, false, body.size());
    out += body;
    return raw(out);
}

bool ResponseWriter::begin_stream(int status, const std::string& content_type, const std::vector<std::pair<std::string, std::string>>& extra) {
    if (started_) return false;
    started_ = true;
    streaming_ = true;
    return raw(head(status, content_type, extra, true, 0));
}

bool ResponseWriter::write_chunk(std::string_view data) {
    if (!streaming_ || failed_) return false;
    if (data.empty()) return true;
    char hex[32];
    std::snprintf(hex, sizeof hex, "%zx\r\n", data.size());
    std::string out = hex;
    out.append(data);
    out += "\r\n";
    return raw(out);
}

bool ResponseWriter::end_stream() {
    if (!streaming_) return false;
    streaming_ = false;
    return raw("0\r\n\r\n");
}

bool ResponseWriter::peer_closed() const { return failed_ || platform::net_peer_closed(sock_); }

// ---------------------------------------------------------------------------------------------------------------------
// Request parsing
// ---------------------------------------------------------------------------------------------------------------------

namespace {

std::string lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::string trim(const std::string& s) {
    std::size_t b = 0, e = s.size();
    while (b < e && (s[b] == ' ' || s[b] == '\t')) ++b;
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r')) --e;
    return s.substr(b, e - b);
}

enum class ReadStatus { Ok, Closed, Timeout, Error, TooLarge, BadRequest, HeaderTooLarge };

// Reads at least one more chunk into buf.
ReadStatus fill(const platform::NetSocket& s, std::string& buf, int timeout_ms) {
    char tmp[16384];
    std::string err;
    const long n = platform::net_recv(s, tmp, sizeof tmp, timeout_ms, err);
    if (n > 0) { buf.append(tmp, static_cast<std::size_t>(n)); return ReadStatus::Ok; }
    if (n == platform::kNetClosed) return ReadStatus::Closed;
    if (n == platform::kNetTimeout) return ReadStatus::Timeout;
    return ReadStatus::Error;
}

// Reads one request from the connection. `buf` carries bytes already received (pipelining) and keeps what follows the request.
ReadStatus read_request(const platform::NetSocket& s, std::string& buf, const HttpOptions& opt, const std::atomic<bool>& stop, HttpRequest& req,
                        bool& expect_continue_sent) {
    std::size_t head_end;
    int idle_left = opt.idle_timeout_ms;
    while ((head_end = buf.find("\r\n\r\n")) == std::string::npos) {
        if (buf.size() > opt.max_header) return ReadStatus::HeaderTooLarge;
        if (buf.empty()) {
            // idle between requests: poll in slices so that stop() is honoured, then give up quietly (no 408 for an idle connection)
            if (stop || idle_left <= 0) return ReadStatus::Closed;
            const ReadStatus st = fill(s, buf, 250);
            if (st == ReadStatus::Timeout) { idle_left -= 250; continue; }
            if (st != ReadStatus::Ok) return st == ReadStatus::Closed ? ReadStatus::Closed : st;
            continue;
        }
        const ReadStatus st = fill(s, buf, opt.read_timeout_ms);
        if (st != ReadStatus::Ok) return st;
    }
    const std::uint64_t t_head = platform::now_ns();
    const std::string head = buf.substr(0, head_end);
    buf.erase(0, head_end + 4);
    std::size_t line_end = head.find("\r\n");
    const std::string request_line = head.substr(0, line_end);
    const std::size_t sp1 = request_line.find(' '), sp2 = request_line.rfind(' ');
    if (sp1 == std::string::npos || sp2 == sp1) return ReadStatus::BadRequest;
    req = HttpRequest();
    req.t_head_ns = t_head;
    req.method = request_line.substr(0, sp1);
    for (char& c : req.method) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    req.target = request_line.substr(sp1 + 1, sp2 - sp1 - 1);
    const std::string version = request_line.substr(sp2 + 1);
    if (version != "HTTP/1.1" && version != "HTTP/1.0") return ReadStatus::BadRequest;
    req.headers["x-http-version"] = version;
    const std::size_t q = req.target.find('?');
    req.path = req.target.substr(0, q);
    if (q != std::string::npos) req.query = req.target.substr(q + 1);
    std::size_t pos = line_end == std::string::npos ? head.size() : line_end + 2;
    while (pos < head.size()) {
        std::size_t e = head.find("\r\n", pos);
        if (e == std::string::npos) e = head.size();
        const std::string line = head.substr(pos, e - pos);
        pos = e + 2;
        const std::size_t colon = line.find(':');
        if (colon == std::string::npos) return ReadStatus::BadRequest;
        const std::string name = lower(trim(line.substr(0, colon)));
        const std::string value = trim(line.substr(colon + 1));
        auto it = req.headers.find(name);
        if (it == req.headers.end()) req.headers[name] = value;
        else it->second += ", " + value;
    }
    // body
    const std::string te = lower(req.header("transfer-encoding"));
    const std::string cl = req.header("content-length");
    if (lower(req.header("expect")) == "100-continue" && (!cl.empty() || !te.empty())) {
        std::string err;
        const char* c = "HTTP/1.1 100 Continue\r\n\r\n";
        if (!platform::net_send_all(s, c, std::strlen(c), err)) return ReadStatus::Error;
        expect_continue_sent = true;
    }
    if (te.find("chunked") != std::string::npos) {
        for (;;) {   // chunk-size line, data, CRLF; trailers ignored
            std::size_t le;
            while ((le = buf.find("\r\n")) == std::string::npos) {
                const ReadStatus st = fill(s, buf, opt.read_timeout_ms);
                if (st != ReadStatus::Ok) return st;
            }
            const std::size_t size = std::strtoull(buf.substr(0, le).c_str(), nullptr, 16);
            buf.erase(0, le + 2);
            if (size == 0) {
                for (;;) {   // trailers until an empty line
                    while ((le = buf.find("\r\n")) == std::string::npos) {
                        const ReadStatus st = fill(s, buf, opt.read_timeout_ms);
                        if (st != ReadStatus::Ok) return st;
                    }
                    const bool empty = le == 0;
                    buf.erase(0, le + 2);
                    if (empty) break;
                }
                break;
            }
            if (req.body.size() + size > opt.max_body) return ReadStatus::TooLarge;
            while (buf.size() < size + 2) {
                const ReadStatus st = fill(s, buf, opt.read_timeout_ms);
                if (st != ReadStatus::Ok) return st;
            }
            req.body.append(buf, 0, size);
            buf.erase(0, size + 2);
        }
    } else if (!cl.empty()) {
        char* end = nullptr;
        const unsigned long long n = std::strtoull(cl.c_str(), &end, 10);
        if (end == cl.c_str() || *end != '\0') return ReadStatus::BadRequest;
        if (n > opt.max_body) return ReadStatus::TooLarge;
        while (buf.size() < n) {
            const ReadStatus st = fill(s, buf, opt.read_timeout_ms);
            if (st != ReadStatus::Ok) return st;
        }
        req.body.assign(buf, 0, static_cast<std::size_t>(n));
        buf.erase(0, static_cast<std::size_t>(n));
    }
    req.t_body_ns = platform::now_ns();
    return ReadStatus::Ok;
}

} // namespace

// ---------------------------------------------------------------------------------------------------------------------
// HttpServer
// ---------------------------------------------------------------------------------------------------------------------

HttpServer::~HttpServer() {
    stop_ = true;
    platform::net_close(listener_);
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] { return active_ == 0; });
}

bool HttpServer::listen(const std::string& host, int port, std::string& error) {
    return platform::net_listen(host, port, 64, listener_, port_, error);
}

void HttpServer::run(std::string& error) {
    std::uint64_t told_ns = 0;
    while (!stop_) {
        platform::NetSocket conn;
        std::string peer, err;
        const int r = platform::net_accept(listener_, 200, conn, peer, err);
        if (r < 0) { error = err; break; }
        if (r == 1) {
            {
                std::lock_guard<std::mutex> lk(mu_);
                ++active_;
            }
            try {
                std::thread([this, conn, peer]() mutable { serve(conn, peer); }).detach();
                continue;
            } catch (const std::system_error& e) {
                err = std::string("no thread for a connection: ") + e.what();
                platform::net_close(conn);
                std::lock_guard<std::mutex> lk(mu_);
                --active_;
            }
        }
        if (err.empty()) continue;
        // There is no room for another connection. The open ones go on, and what waits in the queue gets its turn when one of them ends.
        if (const std::uint64_t now = platform::now_ns(); told_ns == 0 || now - told_ns > 60'000'000'000ull) {
            std::fprintf(stderr, "http: %s\n", err.c_str());
            told_ns = now;
        }
        platform::sleep_ms(100);
    }
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] { return active_ == 0; });
}

void HttpServer::serve(platform::NetSocket conn, std::string peer) {
    std::string buf;
    for (;;) {
        HttpRequest req;
        bool continue_sent = false;
        const ReadStatus st = read_request(conn, buf, opt_, stop_, req, continue_sent);
        if (st != ReadStatus::Ok) {
            int code = 0;
            const char* msg = "";
            switch (st) {
                case ReadStatus::BadRequest: code = 400; msg = "malformed HTTP request"; break;
                case ReadStatus::TooLarge: code = 413; msg = "request body too large"; break;
                case ReadStatus::HeaderTooLarge: code = 431; msg = "request header too large"; break;
                case ReadStatus::Timeout: code = 408; msg = "timed out reading the request"; break;
                default: break;   // Closed, Error: nothing to answer
            }
            if (code) {
                ResponseWriter w(conn, false, opt_.cors);
                w.send(code, "application/json", std::string("{\"error\":{\"message\":\"") + msg + "\",\"type\":\"invalid_request_error\"}}");
            }
            break;
        }
        req.peer = peer;
        const bool http10 = req.header("x-http-version") == "HTTP/1.0";
        const std::string conn_hdr = lower(req.header("connection"));
        const bool keep = !stop_ && (http10 ? conn_hdr == "keep-alive" : conn_hdr.find("close") == std::string::npos);
        ResponseWriter w(conn, keep, opt_.cors);
        try {
            handler_(req, w);
        } catch (const std::exception& e) {
            if (!w.started())
                w.send(500, "application/json", std::string("{\"error\":{\"message\":\"internal error: ") + e.what() + "\",\"type\":\"server_error\"}}");
        } catch (...) {
            if (!w.started()) w.send(500, "application/json", "{\"error\":{\"message\":\"internal error\",\"type\":\"server_error\"}}");
        }
        if (!w.started()) w.send(500, "application/json", "{\"error\":{\"message\":\"handler produced no response\",\"type\":\"server_error\"}}");
        if (!w.keep_alive()) break;
    }
    platform::net_close(conn);
    {
        // notify while holding the lock: the waiter in run() / ~HttpServer may destroy the condition variable as soon as it sees active_ == 0
        std::lock_guard<std::mutex> lk(mu_);
        --active_;
        cv_.notify_all();
    }
}

} // namespace maavo::server
