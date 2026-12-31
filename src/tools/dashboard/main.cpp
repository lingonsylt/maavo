// maavo-dashboard: a small web page with the numbers of the running maavo-server, and their history. No GPU code, no model.
//   maavo-dashboard --db <file> [--port 8090]              serve the page (docs/RUNBOOK_dashboard.md; scripts/dashboard.sh installs it)
//   journalctl ... -o short-unix | maavo-dashboard --db <file> --import-log     add the requests of old server logs to the history
#include <atomic>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "dashboard/app.h"
#include "dashboard/collector.h"
#include "dashboard/control.h"
#include "dashboard/log_import.h"
#include "dashboard/store.h"
#include "platform/platform.h"
#include "core/args.h"
#include "platform/platform_ext.h"
#include "server/http.h"

using namespace maavo;

namespace {
std::atomic<bool> g_stop{false};
extern "C" void on_signal(int) { g_stop = true; }

int usage() {
    std::fprintf(stderr,
                 "usage: maavo-dashboard --db FILE [options]\n"
                 "  --host ADDR (127.0.0.1)   --port N (8090)\n"
                 "  --engine-port N (8081)    the maavo-server on this machine to watch\n"
                 "  --allow-host NAME         another name the page is opened under, e.g. this machine's tailnet name (may be repeated)\n"
                 "  --control SCRIPT          scripts/maavo.sh: gives the page its start and stop buttons\n"
                 "  --web DIR                 read the page from DIR instead of the built-in copy (development)\n"
                 "  --import-log              read `journalctl -o short-unix` lines of maavo-server from standard input, add their requests to the history and exit\n");
    return 2;
}

int import_log(dashboard::Store& store) {
    std::string err;
    long added = 0, known = 0, filled = 0, failed = 0;
    std::vector<dashboard::RequestRow> rows;   // read everything first: the running dashboard must not wait for a slow pipe
    const dashboard::ImportCounts n = dashboard::read_log(std::cin, [&](const dashboard::RequestRow& r) { rows.push_back(r); });
    if (!store.begin(err)) { std::fprintf(stderr, "history: %s\n", err.c_str()); return 1; }
    for (const dashboard::RequestRow& r : rows) {
        std::string e;
        if (store.add(r, e)) ++added;
        else if (e.empty() && store.set_profile(r, e)) { ++known; ++filled; }
        else if (e.empty()) ++known;
        else { ++failed; std::fprintf(stderr, "history: %s\n", e.c_str()); }
    }
    if (!store.commit(err)) { std::fprintf(stderr, "history: %s\n", err.c_str()); return 1; }
    std::printf("%ld log lines, %ld finished requests: %ld added, %ld already there (%ld of them got their profile), %ld failed\n", n.lines, n.requests, added, known, filled, failed);
    return failed ? 1 : 0;
}
} // namespace

int main(int argc, char** argv) {
    std::string host = "127.0.0.1", db, web, script, err;
    std::vector<std::string> hosts;
    int port = 8090, engine_port = 8081;
    bool import = false;
    ArgReader r(argc, argv);
    while (r.next()) {
        const std::string& a = r.option;
        if (a == "--import-log") import = true;
        else if (a == "--db") r.text(db);
        else if (a == "--host") r.text(host);
        else if (a == "--port") r.number(port, 0, 65535);
        else if (a == "--engine-port") r.number(engine_port, 1, 65535);
        else if (a == "--allow-host") r.text(hosts.emplace_back());
        else if (a == "--control") r.text(script);
        else if (a == "--web") r.text(web);
        else r.unknown();
    }
    if (r.error.empty() && db.empty()) r.fail("--db is missing");
    if (!r.error.empty()) { std::fprintf(stderr, "maavo-dashboard: %s\n", r.error.c_str()); return usage(); }
    const std::size_t slash = db.rfind('/');
    if (slash != std::string::npos && slash > 0 && !platform::make_directories(db.substr(0, slash))) { std::fprintf(stderr, "cannot create the directory of %s\n", db.c_str()); return 1; }
    auto store = dashboard::Store::open(db, err);
    if (!store) { std::fprintf(stderr, "history: %s\n", err.c_str()); return 1; }
    if (import) return import_log(*store);

    if (!script.empty() && !platform::path_exists(script)) { std::fprintf(stderr, "--control: no such file: %s\n", script.c_str()); return 1; }
    std::unique_ptr<dashboard::Control> control;
    if (!script.empty()) control = std::make_unique<dashboard::Control>(script);
    dashboard::Collector collector(*store, platform::system_fs(), "127.0.0.1", engine_port, control.get());
    dashboard::App app(collector, *store, hosts, web, control.get(), engine_port);
    server::HttpOptions ho;
    ho.max_body = 64u << 10;
    ho.cors = false;
    server::HttpServer http([&app](const server::HttpRequest& req, server::ResponseWriter& w) { app.handle(req, w); }, ho);
    if (!http.listen(host, port, err)) { std::fprintf(stderr, "listen %s:%d: %s\n", host.c_str(), port, err.c_str()); return 1; }
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);
    collector.start();
    std::fprintf(stderr, "maavo-dashboard: http://%s:%d, watching maavo-server on port %d, history in %s\n", host.c_str(), http.port(), engine_port, db.c_str());
    std::thread watcher([&] {
        while (!g_stop) platform::sleep_ms(100);
        collector.stop();
        http.stop();
    });
    http.run(err);
    g_stop = true;
    watcher.join();
    if (!err.empty()) { std::fprintf(stderr, "server error: %s\n", err.c_str()); return 1; }
    return 0;
}
