#pragma once
// The engine's controls for agents (task M13.4): an MCP server at POST /mcp of maavo-dashboard, "Streamable HTTP" without sessions or streams: one JSON-RPC message in, one JSON
// answer out. Tools: engine_status, engine_start, engine_restart, engine_stop. The rules are those of the page (dashboard/control.h, scripts/maavo.sh), plus one: an engine that
// was used in the last kInUseS seconds is not stopped, restarted or switched without "interrupt", because an agent between two replies has no running request.
// Only for programs on this PC: no web page, no other machine of the tailnet.
#include <string>

#include "core/json.h"
#include "dashboard/collector.h"
#include "dashboard/control.h"
#include "dashboard/store.h"
#include "server/http.h"

namespace maavo::dashboard {

class Mcp {
public:
    static constexpr double kInUseS = 600;

    // wait_ms: how long a start may keep its caller waiting; clients give up on a tool after a minute or so.
    Mcp(Collector& c, Store& s, Control* control, int engine_port, int wait_ms = 45000) : c_(c), store_(s), control_(control), port_(engine_port), wait_ms_(wait_ms) {}
    void handle(const server::HttpRequest& req, server::ResponseWriter& w);

    struct Result { bool ok = true; std::string text; };
    // Runs one tool. `caller`: a start stops waiting when it has hung up; may be null.
    Result call(const std::string& tool, const mj::Value& args, const server::ResponseWriter* caller = nullptr);

private:
    mj::Value status(const EngineUse& use);
    Result with_status(bool ok, const std::string& message);
    // ours: this call began the start, so its failure is the answer; otherwise the last job may be an older one.
    Result wait_ready(bool ours, const server::ResponseWriter* caller);

    Collector& c_;
    Store& store_;
    Control* control_;
    int port_, wait_ms_;
};

} // namespace maavo::dashboard
