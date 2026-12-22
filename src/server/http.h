#pragma once
// Minimal HTTP/1.1 server (task M9.1): thread per connection, keep-alive, Content-Length and chunked request bodies,
// "Expect: 100-continue", chunked responses for SSE. No TLS, no HTTP/2, no compression: the server is meant for
// localhost or a trusted LAN (bind address and optional API key are in the server options). Sockets come from the
// platform layer (platform/platform_net.h); this file has no OS code.
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "platform/platform_net.h"

namespace maavo::server {

struct HttpRequest {
    std::string method;                           // upper case
    std::string target;                           // as sent: path and query
    std::string path;                             // target without the query
    std::string query;                            // after '?', undecoded
    std::map<std::string, std::string> headers;   // keys lower case
    std::string body;
    std::string peer;
    // M9.3: platform::now_ns() when the request head was complete and when the body was complete (request timing in the log line)
    std::uint64_t t_head_ns = 0, t_body_ns = 0;
    std::string header(const std::string& lower_name) const {
        auto it = headers.find(lower_name);
        return it == headers.end() ? std::string() : it->second;
    }
};

class ResponseWriter {
public:
    ResponseWriter(platform::NetSocket sock, bool keep_alive, bool cors = true) : sock_(sock), keep_alive_(keep_alive), cors_(cors) {}

    // Complete response with a Content-Length body.
    bool send(int status, const std::string& content_type, const std::string& body,
              const std::vector<std::pair<std::string, std::string>>& extra = {});
    // Chunked response: begin_stream, write_chunk*, end_stream. write_chunk returns false once the peer is gone.
    bool begin_stream(int status, const std::string& content_type, const std::vector<std::pair<std::string, std::string>>& extra = {});
    bool write_chunk(std::string_view data);
    bool end_stream();

    bool started() const { return started_; }            // status line already sent
    bool failed() const { return failed_; }              // a send failed: the connection is dead
    bool keep_alive() const { return keep_alive_ && !failed_; }
    bool peer_closed() const;                            // the client has hung up (checked without blocking)
    void set_extra_headers(std::vector<std::pair<std::string, std::string>> h) { default_extra_ = std::move(h); }

private:
    bool raw(std::string_view data);
    std::string head(int status, const std::string& content_type, const std::vector<std::pair<std::string, std::string>>& extra, bool chunked,
                     std::size_t length) const;

    platform::NetSocket sock_;
    bool keep_alive_;
    bool cors_;
    bool started_ = false, failed_ = false, streaming_ = false;
    std::vector<std::pair<std::string, std::string>> default_extra_;
};

using HttpHandler = std::function<void(const HttpRequest&, ResponseWriter&)>;

struct HttpOptions {
    std::size_t max_body = 256u << 20;     // bytes; larger requests get 413
    std::size_t max_header = 64u << 10;
    int read_timeout_ms = 30000;           // while a request is being received
    int idle_timeout_ms = 120000;          // between requests on a kept-alive connection
    bool cors = true;                      // send Access-Control-Allow-Origin: * (the model API); the dashboard turns it off so that other web sites cannot read it
};

class HttpServer {
public:
    HttpServer(HttpHandler handler, HttpOptions opt = {}) : handler_(std::move(handler)), opt_(opt) {}
    ~HttpServer();
    bool listen(const std::string& host, int port, std::string& error);   // port 0: any free port, see port()
    int port() const { return port_; }
    // Accept loop; returns after stop() (or on a listener error, with `error` set). Connections still open are served
    // to completion before it returns.
    void run(std::string& error);
    void stop() { stop_ = true; }

private:
    void serve(platform::NetSocket conn, std::string peer);

    HttpHandler handler_;
    HttpOptions opt_;
    platform::NetSocket listener_;
    int port_ = 0;
    std::atomic<bool> stop_{false};
    std::mutex mu_;
    std::condition_variable cv_;
    int active_ = 0;
};

// Splits "a=b&c=d" style text; no decoding beyond what the callers need (kept out of the server).
std::string http_reason(int status);

} // namespace maavo::server
