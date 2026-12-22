#include "dashboard/http_client.h"

#include <cstdlib>

#include "platform/platform.h"
#include "platform/platform_net.h"

namespace maavo::dashboard {

namespace {

HttpReply request(const std::string& method, const std::string& host, int port, const std::string& target, int timeout_ms) {
    HttpReply r;
    platform::NetSocket s;
    if (!platform::net_connect(host, port, timeout_ms, s, r.error)) return r;
    r.connected = true;
    struct Close { platform::NetSocket& s; ~Close() { platform::net_close(s); } } close{s};
    const std::string req = method + " " + target + " HTTP/1.1\r\nHost: " + host + ":" + std::to_string(port) + "\r\nConnection: close\r\nContent-Length: 0\r\n\r\n";
    if (!platform::net_send_all(s, req.data(), req.size(), r.error)) return r;
    const std::uint64_t deadline = platform::now_ns() + static_cast<std::uint64_t>(timeout_ms) * 1000000ull;
    std::string buf;
    char tmp[16384];
    for (;;) {   // "Connection: close": the answer ends when the server closes
        const std::uint64_t now = platform::now_ns();
        if (now >= deadline) { r.error = "timed out"; return r; }
        const long n = platform::net_recv(s, tmp, sizeof tmp, static_cast<int>((deadline - now) / 1000000ull) + 1, r.error);
        if (n == platform::kNetClosed) break;
        if (n == platform::kNetTimeout) { r.error = "timed out"; return r; }
        if (n < 0) return r;
        buf.append(tmp, static_cast<std::size_t>(n));
        if (buf.size() > (16u << 20)) { r.error = "answer too large"; return r; }
    }
    const std::size_t head = buf.find("\r\n\r\n");
    if (head == std::string::npos || buf.compare(0, 7, "HTTP/1.") != 0 || buf.size() < 12) { r.error = "not an HTTP answer"; return r; }
    r.body = buf.substr(head + 4);
    r.status = std::atoi(buf.c_str() + 9);
    return r;
}

} // namespace

HttpReply http_get(const std::string& host, int port, const std::string& target, int timeout_ms) { return request("GET", host, port, target, timeout_ms); }
HttpReply http_post(const std::string& host, int port, const std::string& target, int timeout_ms) { return request("POST", host, port, target, timeout_ms); }

} // namespace maavo::dashboard
