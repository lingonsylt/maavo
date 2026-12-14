// Windows stub of platform_net.h (task M9.1). The server's socket layer is not implemented on Windows yet: every call
// reports "unavailable: <reason>" (plan rules: no silent fallbacks). The Windows port replaces this file with Winsock code.
#include "platform/platform_net.h"

namespace maavo::platform {

namespace {
const char* kReason = "unavailable: sockets are not implemented in the Windows platform layer yet (task M9.1 stub)";
}

bool net_available(std::string& reason) { reason = kReason; return false; }
bool net_listen(const std::string&, int, int, NetSocket&, int&, std::string& error) { error = kReason; return false; }
int net_accept(const NetSocket&, int, NetSocket&, std::string&, std::string& error) { error = kReason; return -1; }
long net_recv(const NetSocket&, void*, std::size_t, int, std::string& error) { error = kReason; return kNetError; }
bool net_send_all(const NetSocket&, const void*, std::size_t, std::string& error) { error = kReason; return false; }
bool net_peer_closed(const NetSocket&) { return true; }
void net_close(NetSocket& s) { s.handle = -1; }
bool net_connect(const std::string&, int, int, NetSocket&, std::string& error) { error = kReason; return false; }

} // namespace maavo::platform
