#pragma once
// Reads finished requests out of old maavo-server logs: lines of `journalctl -o short-unix`, i.e.
//   <unix seconds> <host> <program>[<pid>]: [req N] POST <path> stream=.. prompt=.. (reused ..) gen=.. finish=.. ...
//   <unix seconds> <host> <program>[<pid>]: [req N] timing ...
// The second line refines the first one (more digits, the detailed numbers); older logs do not have it. Everything else is skipped.
#include <functional>
#include <istream>

#include "dashboard/store.h"

namespace maavo::dashboard {

struct ImportCounts { long lines = 0, requests = 0; };
ImportCounts read_log(std::istream& in, const std::function<void(const RequestRow&)>& on_request);

} // namespace maavo::dashboard
