#pragma once
// The web side of maavo-dashboard (task M13): the page, its event stream, the history as JSON, and the engine's controls.
//   GET /  /app.js  /style.css     the page (built into the program)
//   GET /api/state                 the current state; /api/stream sends it as server-sent events
//   GET /api/requests?limit=&before=   finished requests, newest first
//   GET /api/live                  the live speed of the last 10 minutes
//   GET /api/graphs?hours=         the graphs' data (Store::graphs); 0 or none: everything
//   POST /api/control              {"action":"start|restart|stop|cancel","mode":"auto|monitors|headless","id":N,"confirm":true}; 409 "busy" (requests are running) or "unknown" (the engine
//                                  does not say) when confirm is missing. Only from the page itself (see from_this_page).
//   POST /mcp                      the engine's controls for agents (dashboard/mcp.h)
#include <string>
#include <vector>

#include "dashboard/collector.h"
#include "dashboard/mcp.h"
#include "server/http.h"

namespace maavo::dashboard {

struct Asset { const char* path; const char* type; const unsigned char* data; std::size_t size; };
extern const Asset kAssets[];        // generated from dashboard/web by cmake/embed_web.cmake
extern const std::size_t kAssetCount;

class App {
public:
    // hosts: names the page may be opened under besides localhost (the tailnet name). Any other Host header is refused, so that a web site whose name is
    // pointed at this machine cannot read the dashboard through the visitor's browser. web_dir: read the page from there instead (development).
    App(Collector& c, Store& s, std::vector<std::string> hosts, std::string web_dir, Control* control = nullptr, int engine_port = 0)
        : c_(c), store_(s), hosts_(std::move(hosts)), web_dir_(std::move(web_dir)), control_(control), engine_port_(engine_port), mcp_(c, s, control, engine_port) {}
    void handle(const server::HttpRequest& req, server::ResponseWriter& w);

private:
    bool host_ok(const std::string& host) const;
    void stream(server::ResponseWriter& w);
    void control(const server::HttpRequest& req, server::ResponseWriter& w);
    Collector& c_;
    Store& store_;
    std::vector<std::string> hosts_;
    std::string web_dir_;
    Control* control_;
    int engine_port_;
    Mcp mcp_;
};

} // namespace maavo::dashboard
