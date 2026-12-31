#pragma once
// Platform interface: TCP sockets for the HTTP server (task M9.1, plan D11). Two implementations:
// src/platform/linux/linux_platform_net.cpp (POSIX sockets) and src/platform/windows/windows_platform_net.cpp
// (a stub: every call fails with "unavailable: ..." until the Windows port implements it).
// Shared code includes only this header and never touches socket headers or OS ifdefs.
#include <cstddef>
#include <cstdint>
#include <string>

namespace maavo::platform {

// An open socket (listening or connected). handle is owned by the platform layer; -1 = none.
struct NetSocket {
    std::intptr_t handle = -1;
    bool valid() const { return handle != -1; }
};

// True when this platform build implements sockets. When false, `reason` says why ("unavailable: ...").
bool net_available(std::string& reason);

// IPv4 listener (host "127.0.0.1", "0.0.0.0" or a dotted address). port 0 picks a free port, returned in bound_port.
bool net_listen(const std::string& host, int port, int backlog, NetSocket& out, int& bound_port, std::string& error);

// 1 = accepted, `peer` receives "ip:port". 0 = no connection within the time; when `error` is set, one was there but could not be taken (no file descriptor left, for example), and later ones may be.
// -1 = the listener is broken.
int net_accept(const NetSocket& listener, int timeout_ms, NetSocket& conn, std::string& peer, std::string& error);

enum NetRecv : long { kNetClosed = 0, kNetError = -1, kNetTimeout = -2 };
// Bytes read (> 0), or kNetClosed (orderly shutdown by the peer), kNetError, kNetTimeout. timeout_ms < 0: wait forever.
long net_recv(const NetSocket& s, void* buf, std::size_t n, int timeout_ms, std::string& error);

// Sends every byte (retries partial writes). False on any error (peer gone included); never raises SIGPIPE.
bool net_send_all(const NetSocket& s, const void* data, std::size_t n, std::string& error);

// True if the peer has closed or reset the connection (checked without consuming data). Used to cancel a generation
// whose client went away.
bool net_peer_closed(const NetSocket& s);

void net_close(NetSocket& s);

// Blocking TCP client connect (tests and tools).
bool net_connect(const std::string& host, int port, int timeout_ms, NetSocket& out, std::string& error);

} // namespace maavo::platform
