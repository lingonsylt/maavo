#pragma once
// One small HTTP request over the platform socket layer (task M13.1): how the dashboard asks maavo-server for its numbers. Loopback, no TLS, no redirects.
#include <string>

namespace maavo::dashboard {

struct HttpReply {
    bool connected = false;   // false: nobody listens there (`error` says why)
    int status = 0;           // 0: no complete answer
    std::string body, error;
};
HttpReply http_get(const std::string& host, int port, const std::string& target, int timeout_ms);
HttpReply http_post(const std::string& host, int port, const std::string& target, int timeout_ms);   // without a body

} // namespace maavo::dashboard
