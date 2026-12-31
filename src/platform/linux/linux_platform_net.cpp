// Linux implementation of platform_net.h (POSIX sockets, poll).
#include "platform/platform_net.h"

#include <arpa/inet.h>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

namespace maavo::platform {

namespace {
std::string errno_text(const char* what) { return std::string(what) + ": " + std::strerror(errno); }
int fd_of(const NetSocket& s) { return static_cast<int>(s.handle); }
}

bool net_available(std::string& reason) { reason.clear(); return true; }

bool net_listen(const std::string& host, int port, int backlog, NetSocket& out, int& bound_port, std::string& error) {
    in_addr addr{};
    if (inet_pton(AF_INET, host.c_str(), &addr) != 1) { error = "listen: '" + host + "' is not an IPv4 address"; return false; }
    const int fd = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd < 0) { error = errno_text("socket"); return false; }
    int one = 1;
    ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    sockaddr_in sa{};
    sa.sin_family = AF_INET;
    sa.sin_addr = addr;
    sa.sin_port = htons(static_cast<std::uint16_t>(port));
    if (::bind(fd, reinterpret_cast<sockaddr*>(&sa), sizeof sa) != 0) { error = errno_text("bind"); ::close(fd); return false; }
    if (::listen(fd, backlog) != 0) { error = errno_text("listen"); ::close(fd); return false; }
    socklen_t len = sizeof sa;
    if (::getsockname(fd, reinterpret_cast<sockaddr*>(&sa), &len) != 0) { error = errno_text("getsockname"); ::close(fd); return false; }
    bound_port = ntohs(sa.sin_port);
    out.handle = fd;
    return true;
}

int net_accept(const NetSocket& listener, int timeout_ms, NetSocket& conn, std::string& peer, std::string& error) {
    pollfd p{fd_of(listener), POLLIN, 0};
    int r;
    do { r = ::poll(&p, 1, timeout_ms); } while (r < 0 && errno == EINTR);
    if (r < 0) { error = errno_text("poll"); return -1; }
    if (r == 0) return 0;
    sockaddr_in sa{};
    socklen_t len = sizeof sa;
    const int fd = ::accept4(fd_of(listener), reinterpret_cast<sockaddr*>(&sa), &len, SOCK_CLOEXEC);
    if (fd < 0) {
        const int e = errno;
        if (e == EINTR || e == EAGAIN || e == ECONNABORTED) return 0;
        error = errno_text("accept");
        return e == EBADF || e == EINVAL || e == ENOTSOCK || e == EFAULT ? -1 : 0;   // the rest passes: a failed connection, or no room for another one (EMFILE, ENOBUFS)
    }
    int one = 1;
    ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);   // SSE chunks must not wait for Nagle
    char ip[INET_ADDRSTRLEN] = {};
    inet_ntop(AF_INET, &sa.sin_addr, ip, sizeof ip);
    peer = std::string(ip) + ":" + std::to_string(ntohs(sa.sin_port));
    conn.handle = fd;
    return 1;
}

long net_recv(const NetSocket& s, void* buf, std::size_t n, int timeout_ms, std::string& error) {
    pollfd p{fd_of(s), POLLIN, 0};
    int r;
    do { r = ::poll(&p, 1, timeout_ms); } while (r < 0 && errno == EINTR);
    if (r < 0) { error = errno_text("poll"); return kNetError; }
    if (r == 0) return kNetTimeout;
    ssize_t got;
    do { got = ::recv(fd_of(s), buf, n, 0); } while (got < 0 && errno == EINTR);
    if (got < 0) { error = errno_text("recv"); return kNetError; }
    return static_cast<long>(got);   // 0 = peer closed
}

bool net_send_all(const NetSocket& s, const void* data, std::size_t n, std::string& error) {
    const char* p = static_cast<const char*>(data);
    while (n > 0) {
        const ssize_t w = ::send(fd_of(s), p, n, MSG_NOSIGNAL | MSG_DONTWAIT);   // a peer that stops reading must not hold the thread: the poll below gives up
        if (w < 0) {
            if (errno == EINTR) continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK) {
                pollfd pf{fd_of(s), POLLOUT, 0};
                if (::poll(&pf, 1, 10000) <= 0) { error = "send: timed out waiting for the peer to read"; return false; }
                continue;
            }
            error = errno_text("send");
            return false;
        }
        p += w;
        n -= static_cast<std::size_t>(w);
    }
    return true;
}

bool net_peer_closed(const NetSocket& s) {
    pollfd p{fd_of(s), POLLIN | POLLRDHUP, 0};
    if (::poll(&p, 1, 0) <= 0) return false;
    if (p.revents & (POLLERR | POLLHUP | POLLRDHUP | POLLNVAL)) return true;
    if (p.revents & POLLIN) {
        char c;
        const ssize_t r = ::recv(fd_of(s), &c, 1, MSG_PEEK | MSG_DONTWAIT);
        return r == 0;   // readable with 0 bytes = orderly shutdown; > 0 means pipelined request data, not a close
    }
    return false;
}

void net_close(NetSocket& s) {
    if (s.handle != -1) ::close(fd_of(s));
    s.handle = -1;
}

bool net_connect(const std::string& host, int port, int timeout_ms, NetSocket& out, std::string& error) {
    in_addr addr{};
    if (inet_pton(AF_INET, host.c_str(), &addr) != 1) { error = "connect: '" + host + "' is not an IPv4 address"; return false; }
    const int fd = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd < 0) { error = errno_text("socket"); return false; }
    sockaddr_in sa{};
    sa.sin_family = AF_INET;
    sa.sin_addr = addr;
    sa.sin_port = htons(static_cast<std::uint16_t>(port));
    // Non-blocking connect, so that timeout_ms holds even when the listener's queue is full (a frozen server); then back to blocking.
    const int flags = ::fcntl(fd, F_GETFL);
    ::fcntl(fd, F_SETFL, flags | O_NONBLOCK);
    if (::connect(fd, reinterpret_cast<sockaddr*>(&sa), sizeof sa) != 0) {
        if (errno != EINPROGRESS) { error = errno_text("connect"); ::close(fd); return false; }
        pollfd p{fd, POLLOUT, 0};
        int r;
        do { r = ::poll(&p, 1, timeout_ms); } while (r < 0 && errno == EINTR);
        int failed = 0;
        socklen_t len = sizeof failed;
        if (r > 0 && ::getsockopt(fd, SOL_SOCKET, SO_ERROR, &failed, &len) != 0) failed = errno;
        if (r == 0) failed = ETIMEDOUT;
        if (r < 0) failed = errno;
        if (failed != 0) { errno = failed; error = errno_text("connect"); ::close(fd); return false; }
    }
    ::fcntl(fd, F_SETFL, flags);
    out.handle = fd;
    return true;
}

} // namespace maavo::platform
