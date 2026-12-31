// maavo-dashboard (task M13.1): CPU only, fake engine, loopback sockets, history in a temp file.
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <thread>

#include "core/json.h"
#include "dashboard/app.h"
#include "dashboard/collector.h"
#include "dashboard/control.h"
#include "dashboard/http_client.h"
#include "dashboard/log_import.h"
#include "dashboard/mcp.h"
#include "dashboard/sensors.h"
#include "dashboard/store.h"
#include "models/qwen4/chat_format.h"
#include "platform/platform.h"
#include "platform/platform_net.h"
#include "platform/platform_spill.h"
#include "server/api.h"
#include "server/fake_backend.h"
#include "server/http.h"
#include "test_framework.h"

#include <sqlite3.h>

using namespace maavo;
using namespace maavo::dashboard;

namespace {

struct FakeFs : SysFs {
    std::map<std::string, std::string> files;
    bool read(const std::string& p, std::string& t, std::string& e) const override {
        auto it = files.find(p);
        if (it == files.end()) { e = "no " + p; return false; }
        t = it->second;
        return true;
    }
    bool list(const std::string& p, std::vector<std::string>& names, std::string& e) const override {
        names.clear();
        for (const auto& kv : files)
            if (kv.first.rfind(p + "/", 0) == 0) {
                const std::string n = kv.first.substr(p.size() + 1, kv.first.find('/', p.size() + 1) - p.size() - 1);
                if (names.empty() || names.back() != n) names.push_back(n);
            }
        if (names.empty()) e = "no " + p;
        return !names.empty();
    }
    bool real_path(const std::string& p, std::string& r, std::string&) const override { r = p; return true; }
};

FakeFs gpu_fs() {
    FakeFs f;
    const std::string a = "/sys/class/drm/card0/device", b = "/sys/class/drm/card1/device", h = b + "/hwmon/hwmon1";
    f.files = {{a + "/mem_info_vram_total", "536870912\n"}, {a + "/mem_info_vram_used", "1048576\n"}, {"/sys/class/drm/card1-DP-1/status", "connected\n"},
               {b + "/mem_info_vram_total", "17163091968\n"}, {b + "/mem_info_vram_used", "1073741824\n"}, {b + "/gpu_busy_percent", "97\n"}, {b + "/power/runtime_status", "active\n"},
               {h + "/power1_average", "31000000\n"}, {h + "/power1_cap", "212000000\n"}, {h + "/freq1_input", "2124000000\n"}, {h + "/freq2_input", "456000000\n"},
               {h + "/temp1_label", "edge\n"}, {h + "/temp1_input", "44000\n"}, {h + "/temp2_label", "junction\n"}, {h + "/temp2_input", "52000\n"}, {h + "/temp3_label", "mem\n"}, {h + "/temp3_input", "70000\n"}};
    return f;
}

struct TempStore {
    std::string path;
    std::unique_ptr<Store> s;
    TempStore() {
        static int n = 0;
        path = platform::temp_dir() + "/maavo_dash_test_" + std::to_string(platform::spill_process_id()) + "_" + std::to_string(++n) + ".db";
        reopen();
    }
    void reopen() {
        s.reset();
        std::string e;
        s = Store::open(path, e);
        if (!s) throw std::runtime_error(e);
    }
    ~TempStore() {
        s.reset();
        std::string e;
        for (const char* x : {"", "-wal", "-shm"}) platform::delete_file(path + x, e);
    }
};

struct Web {   // an HttpServer on a free port
    server::HttpServer http;
    std::thread th;
    Web(server::HttpHandler h, bool cors) : http(std::move(h), [&] { server::HttpOptions o; o.cors = cors; return o; }()) {
        std::string e;
        if (!http.listen("127.0.0.1", 0, e)) throw std::runtime_error(e);
        th = std::thread([this] { std::string x; http.run(x); });
    }
    ~Web() { http.stop(); th.join(); }
};

struct Engine {   // maavo-server with the fake backend
    server::FakeBackend be;
    server::ApiServer api;
    Web web;
    explicit Engine(std::string reply, std::string profile = "") : be(qwen4::chat_format(), [reply](const std::string&) { return reply; }), api(be, [&] { server::ServerOptions o; o.log_requests = false; o.profile = profile; return o; }()),
                                         web([this](const server::HttpRequest& q, server::ResponseWriter& w) { api.handle(q, w); }, true) {}
    ~Engine() { api.shutdown(); }
};

std::string raw(int port, const std::string& request) {
    platform::NetSocket s;
    std::string e, out;
    if (!platform::net_connect("127.0.0.1", port, 2000, s, e)) throw std::runtime_error(e);
    platform::net_send_all(s, request.data(), request.size(), e);
    char b[4096];
    for (long n; (n = platform::net_recv(s, b, sizeof b, 5000, e)) > 0;) out.append(b, static_cast<std::size_t>(n));
    platform::net_close(s);
    return out;
}
std::string chat(int port) {
    const std::string body = R"({"enable_thinking":false,"messages":[{"role":"user","content":"a secret question"}]})";
    return raw(port, "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nConnection: close\r\nContent-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body);
}
mj::Value parsed(const std::string& s) {
    mj::Value v;
    std::string e;
    if (!mj::parse(s, v, e)) throw std::runtime_error(e + ": " + s);
    return v;
}
const mj::Value& at(const mj::Value& v, const char* k) {
    const mj::Value* f = v.find(k);
    if (!f) throw std::runtime_error(std::string("missing ") + k);
    return *f;
}
std::string engine_status(Collector& c) { const mj::Value s = parsed(c.state()); return at(at(s, "engine"), "status").as_string(); }
bool near(double a, double b) { return a - b < 1e-6 && b - a < 1e-6; }

RequestRow row(double t, long long req, int gen, double ms) {
    RequestRow r;
    r.t = t; r.pid = 7; r.req = req; r.api = "chat"; r.finish = "stop"; r.prompt = 100; r.reused = 40; r.generated = gen; r.prefill_ms = 30; r.decode_ms = ms;
    return r;
}

struct FakeLauncher {   // stands in for scripts/maavo.sh: keeps its state in files, logs what it was asked, starts nothing
    std::string path;
    FakeLauncher() {
        static int n = 0;
        path = platform::temp_dir() + "/maavo_dash_launcher_" + std::to_string(platform::spill_process_id()) + "_" + std::to_string(++n);
        set("unit", "stopped");
        set("mode", "");
        set("model", "");
        set("monitors", "");
        set("log", "");
        std::ofstream(path) << R"SH(#!/bin/sh
g() { cat "$0.$1"; }
p() { printf %s "$2" >"$0.$1"; }
case $1 in
state) printf '{"unit":"%s","mode":"%s","monitors":"%s","model":"%s","models":[{"name":"regular","label":"Regular","id":"r","file":"r.gguf"},{"name":"other","label":"Other","id":"o","file":"o.gguf"}]}' "$(g unit)" "$(g mode)" "$(g monitors)" "$(g model)"; exit ;;
esac
echo "$*" >>"$0.log"
[ ! -e "$0.slow" ] || sleep 1
[ ! -e "$0.fail" ] || { echo "no luck"; exit 1; }
if [ "$1" = stop ]; then p unit stopped; echo Stopped.; exit; fi
shift
while [ $# -gt 0 ]; do case $1 in --model) p model "$2"; shift ;; *) p mode "$1" ;; esac; shift; done
p unit running
echo Ready
)SH";
        std::filesystem::permissions(path, std::filesystem::perms::owner_all);
    }
    ~FakeLauncher() { for (const char* x : {"", ".unit", ".mode", ".model", ".monitors", ".log", ".slow", ".fail"}) std::filesystem::remove(path + x); }
    void set(const std::string& what, const std::string& v) { std::ofstream(path + "." + what) << v; }
    void clear(const std::string& what) { std::filesystem::remove(path + "." + what); }
    std::string asked() {   // since the last call
        std::string t = platform::read_file_text(path + ".log").text;
        set("log", "");
        return t;
    }
};

} // namespace

MAAVO_TEST(dash_live_rate) {
    LiveRate r;
    r.add(0, 0);
    r.add(500, 0);   // prefill readings do not count
    CHECK(!r.tps());
    r.add(1000, 10);
    CHECK(!r.tps());
    r.add(1500, 60);
    CHECK(near(*r.tps(), 100));
    for (int i = 1; i <= 10; ++i) r.add(1500 + 500 * i, 60 + 25 * i);   // slows down to 50: the old speed leaves the window
    CHECK(near(*r.tps(), 50));
    LiveRate slow;   // read every 5 s: still two readings
    slow.add(0, 1);
    slow.add(5000, 501);
    slow.add(10000, 1001);
    CHECK(near(*slow.tps(), 100));
}

MAAVO_TEST(dash_sensors) {
    FakeFs f = gpu_fs();
    Sensors s(f);
    Readings r = s.read();
    CHECK_EQ(r.note, std::string());
    CHECK(near(*r.vram_used_mib, 1024));   // the card with the most VRAM, not the iGPU
    CHECK(near(*r.gpu_busy, 97));
    CHECK(near(*r.power_w, 31));
    CHECK(near(*r.temp_edge, 44) && near(*r.temp_junction, 52) && near(*r.temp_mem, 70));
    CHECK(near(*r.sclk_mhz, 2124));
    f.files["/sys/class/drm/card1/device/power/runtime_status"] = "suspended\n";
    r = s.read();
    CHECK(!r.vram_used_mib && r.note.rfind("unavailable:", 0) == 0);
    FakeFs none;
    Sensors s2(none);
    CHECK(s2.read().note.rfind("unavailable:", 0) == 0);
}

MAAVO_TEST(dash_store) {
    TempStore t;
    std::string e;
    CHECK(t.s->add(row(1000, 1, 101, 1000), e));
    CHECK(!t.s->add(row(1000.4, 1, 101, 1000), e));   // the same request from the log
    CHECK_EQ(e, std::string());
    CHECK(t.s->add(row(5000, 1, 201, 4000), e));      // a later process with the same id
    CHECK(t.s->add(row(5001, 2, 3, 100), e));         // short: listed, not averaged
    CHECK(t.s->add(row(500, 9, 40, 1000), e));        // an import adds an old one last
    t.reopen();
    auto all = t.s->recent(10, 0);
    CHECK_EQ(all.size(), std::size_t(4));
    CHECK_EQ(all[0].req, 2LL);
    CHECK(near(all[3].t, 500));
    auto page = t.s->recent(2, all[1].rowid);
    CHECK_EQ(page.size(), std::size_t(2));
    CHECK(near(page[0].t, 1000) && near(page[1].t, 500));
    const auto s = t.s->summary(900);
    CHECK_EQ(s.size(), std::size_t(1));
    CHECK_EQ(s[0].requests, 3LL);
    CHECK_EQ(s[0].counted, 2LL);
    CHECK(near(*s[0].decode_tps, 300 * 1000.0 / 5000));
    CHECK(t.s->summary(9000).empty());
    const mj::Value v = to_json(all[1]);
    CHECK(near(at(v, "decode_tps").as_number(), 50));
    CHECK(near(at(v, "prefill_tps").as_number(), 2000));   // 60 processed tokens, the 40 reused ones do not count
    std::vector<SampleRow> rows(2);
    rows[0].t = 10; rows[1].t = 20; rows[1].live_tps = 99.5;
    CHECK(t.s->add_samples(rows, e));
    CHECK(t.s->purge_samples(15, e));
}

MAAVO_TEST(dash_profiles_are_kept_apart) {
    TempStore t;
    std::string e;
    RequestRow a = row(1000, 1, 101, 1000), b = row(1100, 2, 101, 500), c = row(1200, 3, 101, 2000), d = row(1300, 4, 5, 10);
    for (RequestRow* r : {&a, &b, &c, &d}) { r->model = "one"; r->build = "aaa"; r->total_ms = 100; }
    a.profile = c.profile = "monitors";
    b.profile = d.profile = "headless";
    for (const RequestRow* r : {&a, &b, &c, &d}) CHECK(t.s->add(*r, e));
    const auto g = t.s->summary(0);   // the newest first
    CHECK_EQ(g.size(), std::size_t(2));
    CHECK(g[0].profile == "headless" && g[0].requests == 2 && g[0].counted == 1 && near(*g[0].decode_tps, 200));
    CHECK(g[1].profile == "monitors" && g[1].requests == 2 && near(*g[1].decode_tps, 200 * 1000.0 / 3000));
    const auto runs = t.s->runs(0);   // same model and build, no pause: only the profile divides them
    CHECK_EQ(runs.size(), std::size_t(4));
    CHECK(!runs[0].median && near(*runs[2].median, 200));
    const mj::Value points = t.s->graphs(0, 2000), newest = to_json(t.s->recent(1, 0)[0]);
    CHECK_EQ(at(at(points, "requests"), "profile").items()[1].as_string(), std::string("headless"));
    CHECK_EQ(at(newest, "profile").as_string(), std::string("headless"));

    // the engine runs twice with a pause, then with another profile; memory while it is off does not count
    std::vector<SampleRow> rows;
    auto sample = [&](long long at, const char* profile, double mib) { SampleRow s; s.t = at; s.engine_up = mib > 0; s.profile = profile; s.r.vram_used_mib = mib > 0 ? mib : 50; rows.push_back(s); };
    for (int i = 0; i < 3; ++i) sample(2000 + i * 10, "monitors", 1000);
    for (int i = 0; i < 10; ++i) sample(2030 + i * 10, "", 0);
    sample(2130, "monitors", 2200);
    sample(2140, "headless", 5000);
    CHECK(t.s->add_samples(rows, e));
    const mj::Value graph = t.s->graphs(0, 3000, "samples"), &p = at(at(graph, "samples"), "periods"), &m = at(at(graph, "samples"), "memory");
    CHECK_EQ(at(p, "start").items().size(), std::size_t(3));
    CHECK(at(p, "end").items()[0].as_integer() == 2020 && at(p, "start").items()[1].as_integer() == 2130 && at(p, "profile").items()[2].as_string() == "headless");
    CHECK_EQ(at(m, "profile").items().size(), std::size_t(2));
    CHECK(near(at(m, "average").items()[0].as_number(), 5000) && near(at(m, "average").items()[1].as_number(), 1300) && near(at(m, "highest").items()[1].as_number(), 2200));

    // a profile that is known only later, from the log
    RequestRow old = row(500, 9, 101, 1000);
    CHECK(t.s->add(old, e));
    CHECK(!t.s->set_profile(old, e) && e.empty());   // nothing to say
    old.t = 501;
    old.profile = "monitors";
    CHECK(t.s->set_profile(old, e));
    old.profile = "headless";
    CHECK(!t.s->set_profile(old, e) && e.empty());   // what is known stays
    CHECK_EQ(t.s->recent(10, 0).back().profile, std::string("monitors"));
}

MAAVO_TEST(dash_store_from_schema_1) {
    TempStore t;
    std::string e;
    CHECK(t.s->add(row(1000, 1, 101, 1000), e));
    std::vector<SampleRow> rows(1);
    rows[0].t = 10;
    CHECK(t.s->add_samples(rows, e));
    t.s.reset();
    sqlite3* db = nullptr;   // back to how schema 1 looked
    CHECK_EQ(sqlite3_open(t.path.c_str(), &db), SQLITE_OK);
    CHECK_EQ(sqlite3_exec(db, "ALTER TABLE requests DROP COLUMN profile; ALTER TABLE samples DROP COLUMN profile; PRAGMA user_version=1", nullptr, nullptr, nullptr), SQLITE_OK);
    sqlite3_close(db);
    t.reopen();
    t.reopen();   // done once
    CHECK_EQ(t.s->recent(10, 0).size(), std::size_t(1));
    CHECK_EQ(t.s->recent(10, 0)[0].profile, std::string());
    RequestRow b = row(2000, 2, 101, 1000);
    b.profile = "headless";
    CHECK(t.s->add(b, e));
    CHECK_EQ(t.s->recent(10, 0)[0].profile, std::string("headless"));
    rows[0].t = 20;
    rows[0].profile = "headless";
    CHECK(t.s->add_samples(rows, e));
}

MAAVO_TEST(dash_log_import) {
    std::istringstream in(
        "1000.5 pc serve.sh[42]: maavo-server: listening on http://127.0.0.1:8081\n"
        "1001.25 pc serve.sh[42]: [req 4] POST /v1/chat/completions stream=1 prompt=25132 (reused 100) gen=7934 finish=stop setup=21ms prefill=15058ms decode=79806ms (99.40 tok/s) total=94892ms\n"
        "1001.25 pc serve.sh[42]: [req 4] note: sampling: defaults applied for temperature, top_p\n"
        "1001.26 pc serve.sh[42]: [req 4] timing req_total=94897.1 recv=0.1 queue=3.5 gen=94892.2 (setup=21.1 prefill=15058.3 decode=79806.1 end=6.8 gen_other=0.0) flush=0.0 respond=0.2 other=0.0 "
        "restore=reset session=s2 route=new prompt_hash=u165 sessions=2 dec_rounds=3098 dec_draft_ms=8325.374 note=\"x=1\"\n"
        "1002 pc serve.sh[42]: [req 5] POST /v1/messages -> 400 max_tokens is required\n"
        "1003 pc serve.sh[42]: [req 6] POST /v1/messages stream=0 prompt=32 (reused 0) gen=3 finish=stop (client gone) prefill=397ms decode=70ms (28.52 tok/s) total=468ms\n");
    std::vector<RequestRow> got;
    const ImportCounts n = read_log(in, [&](const RequestRow& r) { got.push_back(r); });
    CHECK_EQ(n.requests, 2L);
    CHECK_EQ(got.size(), std::size_t(2));
    const RequestRow& a = got[0];
    CHECK(near(a.t, 1001.25) && a.pid == 42 && a.req == 4 && a.stream);
    CHECK(a.prompt == 25132 && a.reused == 100 && a.generated == 7934);
    CHECK(near(a.decode_ms, 79806.1) && near(a.prefill_ms, 15058.3) && near(a.total_ms, 94897.1) && near(a.queue_ms, 3.5));
    CHECK_EQ(a.session, std::string("s2"));
    CHECK_EQ(a.source, std::string("import"));
    const mj::Value timing = parsed(a.timing);
    CHECK(near(at(timing, "dec_draft_ms").as_number(), 8325.374));
    CHECK(!timing.find("x") && !timing.find("prompt_hash") && !timing.find("gen"));
    CHECK_EQ(got[1].finish, std::string("cancelled"));
    CHECK_EQ(got[1].api, std::string("anthropic"));
    CHECK(near(got[1].decode_ms, 70));
    CHECK_EQ(a.profile, std::string());   // this log does not say
}

MAAVO_TEST(dash_log_import_profile) {
    const std::string wgs = "engine: window decode kernel (1..4 tokens per pass), ", req = "[req 1] POST /v1/messages stream=0 prompt=32 (reused 0) gen=3 finish=stop prefill=397ms decode=70ms (28.52 tok/s) total=468ms\n";
    std::istringstream in("1000 pc serve.sh[1]: " + wgs + "52 workgroups (occupancy 2 per multiprocessor x 30), scratch 14.2 MiB\n1001 pc serve.sh[1]: " + req +
                          "2000 pc serve.sh[2]: " + wgs + "60 workgroups (occupancy 2)\n2001 pc serve.sh[2]: " + req +
                          "3000 pc serve.sh[3]: " + wgs + "40 workgroups (occupancy 2)\n3001 pc serve.sh[3]: " + req +
                          "4000 pc serve.sh[4]: " + wgs + "60 workgroups (occupancy 2)\n4000 pc serve.sh[4]: maavo-server: profile monitors\n4001 pc serve.sh[4]: " + req +
                          "5000 pc serve.sh[1]: " + wgs + "60 workgroups (occupancy 2)\n5001 pc serve.sh[1]: " + req);   // the first process id again
    std::map<int, std::string> got;
    read_log(in, [&](const RequestRow& r) { got[static_cast<int>(r.t)] = r.profile; });
    CHECK_EQ(got.size(), std::size_t(5));
    CHECK(got[1001] == "monitors" && got[2001] == "headless" && got[3001] == "custom" && got[4001] == "monitors" && got[5001] == "headless");
}

MAAVO_TEST(dash_follows_the_engine) {
    TempStore t;
    FakeFs fs = gpu_fs();
    int port = 0;
    {
        Engine e(std::string(150, 'z'), "headless");
        port = e.web.http.port();
        Collector c(*t.s, fs, "127.0.0.1", port);
        c.tick();
        CHECK_EQ(engine_status(c), std::string("on"));
        { const mj::Value s = parsed(c.state()); CHECK(at(s, "last").is_null()); }
        e.be.set_token_delay_ms(5);
        std::thread req([&] { chat(port); });
        bool live = false;
        for (int i = 0; i < 200 && !live; ++i) {
            platform::sleep_ms(20);
            c.tick();
            const mj::Value s = parsed(c.state());
            live = at(s, "live_tps").is_number() && at(s, "live_tps").as_number() > 0;
        }
        req.join();
        CHECK(live);
        c.tick();
        c.tick();   // asking again adds nothing
        const mj::Value s = parsed(c.state());
        CHECK_EQ(at(at(s, "last"), "generated").as_integer(), 150LL);
        CHECK(at(at(s, "last"), "decode_tps").as_number() > 0);
        CHECK(at(s, "active").items().empty());
        CHECK_EQ(at(at(s, "last"), "profile").as_string(), std::string("headless"));
        CHECK_EQ(at(at(s, "day").items()[0], "profile").as_string(), std::string("headless"));
        CHECK_EQ(t.s->recent(10, 0).size(), std::size_t(1));
        CHECK(c.state().find("secret") == std::string::npos);   // numbers only

        Collector again(*t.s, fs, "127.0.0.1", port);   // a restarted dashboard gets the same request once more
        again.tick();
        CHECK_EQ(t.s->recent(10, 0).size(), std::size_t(1));
        chat(port);
        again.tick();
        CHECK_EQ(t.s->recent(10, 0).size(), std::size_t(2));
    }
    Collector c(*t.s, fs, "127.0.0.1", port);
    c.tick();   // the engine is gone, the history stays
    CHECK_EQ(engine_status(c), std::string("off"));
    const mj::Value s = parsed(c.state());
    CHECK(at(s, "last").is_object());
}

MAAVO_TEST(dash_metrics_refuses_web_pages) {
    Engine e("ok");
    const int port = e.web.http.port();
    for (const std::string what : {"GET /metrics", "POST /cancel?id=1"}) {
        auto ask = [&](const std::string& headers) { return raw(port, what + " HTTP/1.1\r\n" + headers + "Connection: close\r\nContent-Length: 0\r\n\r\n"); };
        CHECK(ask("Host: 127.0.0.1:8081\r\n").find(" 403 ") == std::string::npos);
        CHECK(ask("Host: evil.example\r\n").find(" 403 ") != std::string::npos);   // a name pointed at this machine
        CHECK(ask("Host: 127.0.0.1:8081\r\nOrigin: https://example.com\r\n").find(" 403 ") != std::string::npos);
    }
}

MAAVO_TEST(dash_cancel) {
    TempStore t;
    FakeFs fs = gpu_fs();
    Engine e(std::string(3000, 'z'));
    e.be.set_token_delay_ms(5);
    const int port = e.web.http.port();
    Collector c(*t.s, fs, "127.0.0.1", port);
    App app(c, *t.s, {}, "", nullptr, port);
    Web w([&](const server::HttpRequest& q, server::ResponseWriter& r) { app.handle(q, r); }, false);
    std::string reply;
    std::thread req([&] { reply = chat(port); });
    long long id = -1;
    for (int i = 0; i < 200 && id < 0; ++i) {
        platform::sleep_ms(20);
        c.tick();
        const mj::Value s = parsed(c.state());
        const auto& a = at(s, "active").items();
        if (!a.empty() && at(a[0], "generated").as_integer() > 3) id = at(a[0], "id").as_integer();
    }
    auto post = [&](const std::string& body, const std::string& headers) {
        return raw(w.http.port(), "POST /api/control HTTP/1.1\r\nHost: localhost:8090\r\nConnection: close\r\n" + headers + "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body);
    };
    const std::string good = "Origin: http://localhost:8090\r\nContent-Type: application/json\r\n", body = "{\"action\":\"cancel\",\"id\":" + std::to_string(id) + "}";
    CHECK(post(body, "").find(" 403 ") != std::string::npos);
    CHECK(post(body, "Origin: https://evil.example\r\nContent-Type: application/json\r\n").find(" 403 ") != std::string::npos);
    CHECK(post(body, "Origin: http://localhost:8090\r\nContent-Type: text/plain\r\n").find(" 403 ") != std::string::npos);
    CHECK(post("{\"action\":\"stop\"}", good).find("501") != std::string::npos);   // no --control
    CHECK(post(body, good).find("200 OK") != std::string::npos);
    req.join();
    CHECK(reply.find("200 OK") != std::string::npos && reply.find("\"length\"") != std::string::npos);   // the client gets what was written so far
    CHECK(reply.find("zzz") != std::string::npos);
    CHECK(post(body, good).find("404") != std::string::npos);
    c.tick();
    const auto rows = t.s->recent(10, 0);
    CHECK_EQ(rows.size(), std::size_t(1));
    CHECK_EQ(rows[0].finish, std::string("cancelled"));
    CHECK(rows[0].generated > 3 && rows[0].generated < 3000);
}

MAAVO_TEST(dash_control) {   // scripts/maavo.sh replaced by an echo: which arguments it gets, and what happens to its answer
    std::string m;
    Control c("echo");
    CHECK(!c.run("destroy", "", "", m));
    { const mj::Value v0 = c.json(); CHECK(at(v0, "job").is_null()); }
    CHECK(!c.run("start", "headless --force", "", m));
    CHECK(c.run("start", "monitors", "", m));
    c.wait();
    mj::Value v = c.json();
    CHECK(at(at(v, "job"), "ok").as_bool() && !at(at(v, "job"), "running").as_bool());
    CHECK_EQ(at(at(v, "job"), "message").as_string(), std::string("start monitors"));
    CHECK(at(v, "note").as_string().rfind("unavailable:", 0) == 0);   // "state" is not JSON
    CHECK(c.run("stop", "", "", m));
    CHECK_EQ(m, std::string("stop"));
    CHECK(!c.run("start", "", "regular", m));   // only models the script has listed
    CHECK_EQ(m, std::string("unknown model"));
    Control bad("/nonexistent/maavo.sh");
    CHECK(!bad.run("stop", "", "", m));
}

MAAVO_TEST(dash_mcp_protocol) {
    TempStore t;
    FakeFs fs = gpu_fs();
    FakeLauncher l;
    Collector c(*t.s, fs, "127.0.0.1", 1);
    Control control(l.path);
    App app(c, *t.s, {"pc.example.ts.net"}, "", &control, 1);
    Web w([&](const server::HttpRequest& q, server::ResponseWriter& r) { app.handle(q, r); }, false);
    auto post = [&](const std::string& body, const std::string& headers = "Host: 127.0.0.1:8090\r\n", const std::string& method = "POST") {
        return raw(w.http.port(), method + " /mcp HTTP/1.1\r\n" + headers + "Connection: close\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body);
    };
    auto json = [&](const std::string& body) { const std::string r = post(body); return parsed(r.substr(r.find("\r\n\r\n") + 4)); };

    mj::Value r = json(R"({"jsonrpc":"2.0","id":0,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{}}})");
    CHECK_EQ(at(r, "id").as_integer(), 0LL);
    CHECK_EQ(at(at(r, "result"), "protocolVersion").as_string(), std::string("2025-06-18"));
    CHECK(at(at(at(r, "result"), "capabilities"), "tools").is_object());
    r = json(R"({"jsonrpc":"2.0","id":"a","method":"initialize","params":{"protocolVersion":"1999-01-01"}})");
    CHECK_EQ(at(r, "id").as_string(), std::string("a"));
    CHECK_EQ(at(at(r, "result"), "protocolVersion").as_string(), std::string("2025-11-25"));
    const std::string note = post(R"({"jsonrpc":"2.0","method":"notifications/initialized"})");
    CHECK(note.find(" 202 ") != std::string::npos && note.find("Content-Length: 0") != std::string::npos);
    r = json(R"({"jsonrpc":"2.0","id":2,"method":"tools/list"})");
    CHECK_EQ(at(at(r, "result"), "tools").items().size(), std::size_t(4));
    r = json(R"({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"engine_status"}})");
    CHECK(!at(at(r, "result"), "isError").as_bool());
    const mj::Value status = parsed(at(at(at(r, "result"), "content").items()[0], "text").as_string());
    CHECK_EQ(at(status, "state").as_string(), std::string("off"));
    r = json(R"({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"rm"}})");
    CHECK_EQ(at(at(r, "error"), "code").as_integer(), -32602LL);
    CHECK_EQ(at(at(json(R"({"jsonrpc":"2.0","id":5,"method":"server/discover"})"), "error"), "code").as_integer(), -32601LL);
    CHECK(post("{").find(" 400 ") != std::string::npos);
    CHECK(post("[]").find(" 400 ") != std::string::npos);
    const std::string stop = R"({"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"engine_stop"}})", here = "Host: 127.0.0.1:8090\r\n";
    CHECK(post("", here, "GET").find(" 405 ") != std::string::npos);
    CHECK(post(stop, here + "MCP-Protocol-Version: 2025-11-25\r\n").find("200 OK") != std::string::npos);
    CHECK(post(stop, here + "MCP-Protocol-Version: 2099-01-01\r\n").find(" 400 ") != std::string::npos);
    // a web page, a name pointed at this PC, the tailnet address (allowed for the page), a proxy
    for (const std::string& h : {here + "Origin: http://127.0.0.1:8090\r\n", std::string("Host: evil.example\r\n"), std::string("Host: pc.example.ts.net:8444\r\n"), here + "X-Forwarded-For: 100.64.0.9\r\n"})
        CHECK(post(stop, h).find(" 403 ") != std::string::npos);
    CHECK_EQ(l.asked(), std::string());   // the engine was off: nothing to stop
}

MAAVO_TEST(dash_mcp_controls) {
    TempStore t;
    FakeFs fs = gpu_fs();
    FakeLauncher l;
    auto args = [](const char* s) { return parsed(s); };
    auto says = [](const Mcp::Result& r, const char* what) { return r.text.find(what) != std::string::npos; };
    {   // nothing answers on the port
        Collector c(*t.s, fs, "127.0.0.1", 1);
        Control control(l.path);
        Mcp m(c, *t.s, &control, 1, 400);
        CHECK(m.call("engine_stop", args("{}")).ok);
        for (const char* bad : {R"({"mode":"headless"})", R"({"profile":"--force"})", R"({"model":1})", R"({"interrupt":"yes"})", R"({"model":"nope"})", "[]"}) {
            const Mcp::Result r = m.call("engine_start", args(bad));
            CHECK(!r.ok && says(r, "Nothing was done"));
        }
        CHECK_EQ(l.asked(), std::string());
        l.set("fail", "");
        Mcp::Result r = m.call("engine_start", args("{}"));
        CHECK(!r.ok && says(r, "no luck"));
        CHECK_EQ(l.asked(), std::string("start\n"));
        l.clear("fail");
        r = m.call("engine_start", args(R"({"model":"other","profile":"monitors"})"));   // launched, but it does not answer in time
        CHECK(r.ok && says(r, "Not ready yet") && says(r, "\"starting\""));
        CHECK_EQ(l.asked(), std::string("start monitors --model other\n"));
        r = m.call("engine_start", args("{}"));   // still the same start
        CHECK(r.ok && says(r, "Not ready yet"));
        CHECK_EQ(l.asked(), std::string());
        l.set("unit", "waiting");
        CHECK(says(m.call("engine_status", args("{}")), "GPU lock"));
        CHECK(m.call("engine_stop", args("{}")).ok);
        CHECK_EQ(l.asked(), std::string("stop\n"));
        // two at once: one start, the other is told so
        l.set("slow", "");
        Mcp::Result a, b;
        std::thread one([&] { a = m.call("engine_start", mj::Value::object()); });
        platform::sleep_ms(300);
        b = m.call("engine_start", args("{}"));
        one.join();
        CHECK(a.ok && !b.ok && says(b, "already being started"));
        CHECK_EQ(l.asked(), std::string("start\n"));
        l.clear("slow");
        control.wait();
        Mcp none(c, *t.s, nullptr, 1);
        CHECK(says(none.call("engine_status", args("{}")), "unavailable"));
        Control broken("/nonexistent/maavo.sh");
        Mcp lost(c, *t.s, &broken, 1);
        CHECK(!lost.call("engine_start", args("{}")).ok);
    }
    l.set("unit", "running");
    l.set("mode", "headless");
    l.set("model", "other");
    Engine e(std::string(3000, 'z'));
    const int port = e.web.http.port();
    Collector c(*t.s, fs, "127.0.0.1", port);
    Control control(l.path);
    Mcp m(c, *t.s, &control, port, 5000);
    // what is not given stays: the launcher alone would go back to the first model
    for (const char* same : {"{}", R"({"model":"other"})", R"({"profile":"auto"})", R"({"profile":"headless","model":"other"})"}) {
        const Mcp::Result r = m.call("engine_start", args(same));
        CHECK(r.ok && says(r, "already runs"));
    }
    CHECK_EQ(l.asked(), std::string());
    CHECK(m.call("engine_start", args(R"({"profile":"monitors"})")).ok);   // never used: no interrupt needed
    CHECK_EQ(l.asked(), std::string("start monitors --model other\n"));
    CHECK(m.call("engine_start", args(R"({"model":"regular"})")).ok);
    CHECK_EQ(l.asked(), std::string("start monitors --model regular\n"));
    CHECK(m.call("engine_restart", args("{}")).ok);   // the launcher keeps both itself
    CHECK_EQ(l.asked(), std::string("restart\n"));
    CHECK(says(m.call("engine_status", args("{}")), "\"in_use\": false"));

    e.be.set_token_delay_ms(1);
    std::thread req([&] { chat(port); });
    for (int i = 0; i < 200 && engine_use(port).running == 0; ++i) platform::sleep_ms(10);
    CHECK_EQ(engine_use(port).running, 1);
    const Mcp::Result busy = m.call("engine_stop", args("{}"));
    CHECK(!busy.ok && says(busy, "1 request(s) running"));
    req.join();
    const EngineUse u = engine_use(port);   // between two steps of an agent
    CHECK(u.known && u.running == 0 && u.last_s && *u.last_s < 60);
    for (const char* tool : {"engine_stop", "engine_restart"}) CHECK(!m.call(tool, args("{}")).ok);
    CHECK(!m.call("engine_start", args(R"({"model":"other"})")).ok);
    CHECK(m.call("engine_start", args("{}")).ok);   // changes nothing, so it is never refused
    CHECK(!m.call("engine_stop", args(R"({"interrupt":false})")).ok);
    CHECK_EQ(l.asked(), std::string());
    CHECK(m.call("engine_stop", args(R"({"interrupt":true})")).ok);
    CHECK_EQ(l.asked(), std::string("stop\n"));
    const Mcp::Result foreign = m.call("engine_stop", args(R"({"interrupt":true})"));   // answers, but the launcher says it is off
    CHECK(!foreign.ok && says(foreign, "not started by the launcher"));
    CHECK_EQ(l.asked(), std::string());
}

MAAVO_TEST(dash_graphs) {
    TempStore t;
    std::string e;
    RequestRow a = row(1000, 1, 101, 1000), b = row(2000, 2, 201, 4000), s = row(2100, 3, 5, 100), dead = row(2200, 4, 0, 0);
    a.build = "aaa";
    b.build = "bbb";
    b.model = "other";
    b.timing = R"({"dec_drafted":200,"dec_accepted":150,"pf_encode_ms":20})";
    dead.finish = "cancelled";
    for (const RequestRow* r : {&a, &b, &s, &dead}) CHECK(t.s->add(*r, e));
    CHECK(!prefill_tps(dead) && prefill_tps(a));   // cancelled in the prefill: no speed
    std::vector<SampleRow> rows(3);
    for (int i = 0; i < 3; ++i) { rows[i].t = 2000 + i * 10; rows[i].r.power_w = 100.0 * (i + 1); }
    CHECK(t.s->add_samples(rows, e));
    const mj::Value g = t.s->graphs(0, 3000), &q = at(g, "requests"), &p = at(g, "samples"), &d = at(g, "days");
    CHECK_EQ(at(q, "t").items().size(), std::size_t(2));   // the short and the cancelled one are left out
    CHECK(near(at(q, "decode_tps").items()[0].as_number(), 100) && near(at(q, "decode_tps").items()[1].as_number(), 50));
    CHECK(at(q, "accepted").items()[0].is_null() && near(at(q, "accepted").items()[1].as_number(), 75));
    CHECK(near(at(q, "prefill_tps").items()[0].as_number(), 2000) && near(at(q, "prefill_tps").items()[1].as_number(), 6000));   // 60 tokens in 30 ms, and in 30 - 20 ms: the image encoder does not count
    CHECK(near(*prefill_tps(b), 6000));
    CHECK_EQ(at(q, "build").items()[1].as_string(), std::string("bbb"));
    CHECK_EQ(at(q, "model").items()[1].as_string(), std::string("other"));
    CHECK(at(p, "step").as_integer() >= 10);
    CHECK(at(p, "vram_used").items()[0].is_null());
    double top = 0;
    for (const auto& x : at(p, "power_max").items()) top = std::max(top, x.as_number());
    CHECK(near(top, 300));
    long long written = 0;
    for (const auto& x : at(d, "generated").items()) written += x.as_integer();
    CHECK_EQ(written, 307LL);
    long long processed = 0;
    for (const auto& x : at(d, "processed").items()) processed += x.as_integer();
    CHECK_EQ(processed, 180LL);   // not the 60 of the request cancelled in its prefill
    CHECK_EQ(at(q, "total").as_integer(), 2LL);
    CHECK_EQ(at(at(t.s->graphs(1500, 3000), "requests"), "t").items().size(), std::size_t(1));
}

MAAVO_TEST(dash_runs) {
    TempStore t;
    std::string e;
    RequestRow a = row(1000, 1, 101, 1000), b = row(1500, 2, 201, 1000), c = row(1600, 3, 3, 100), d = row(3000, 4, 101, 2000), f = row(3010, 5, 101, 1000), g = row(3020, 6, 101, 1000);
    for (RequestRow* r : {&a, &b, &c, &d, &f, &g}) { r->total_ms = 2000; r->model = "one"; r->build = "aaa"; }
    f.model = "two";
    g.model = "two";
    g.build = "bbb";
    CHECK(t.s->runs(0).empty());
    for (const RequestRow* r : {&a, &b, &c, &d, &f, &g}) CHECK(t.s->add(*r, e));
    const auto all = t.s->runs(0);   // newest first: another build, another model, a pause, the first three
    CHECK_EQ(all.size(), std::size_t(4));
    CHECK(near(all[3].start, 998) && near(all[3].end, 1600));
    CHECK_EQ(all[3].requests, 3LL);
    CHECK(near(*all[3].median, 150));   // of 100 and 200 tok/s: the short reply is counted but has no say
    CHECK_EQ(all[0].requests, 1LL);
    CHECK_EQ(t.s->runs(2000).size(), std::size_t(3));
    const auto part = t.s->runs(1550);   // a run that began earlier is still complete
    CHECK_EQ(part.back().requests, 3LL);
    const mj::Value only = t.s->graphs(1550, 4000, "requests");
    CHECK(!only.find("samples") && !only.find("days"));
    CHECK_EQ(at(at(at(only, "requests"), "runs"), "end").items().size(), std::size_t(4));
}

MAAVO_TEST(dash_web) {
    TempStore t;
    FakeFs fs = gpu_fs();
    std::string e;
    t.s->add(row(1000, 1, 101, 1000), e);
    Collector c(*t.s, fs, "127.0.0.1", 1);
    App app(c, *t.s, {"pc.example.ts.net"}, "");
    Web w([&](const server::HttpRequest& q, server::ResponseWriter& r) { app.handle(q, r); }, false);
    const int port = w.http.port();
    auto get = [&](const std::string& path, const std::string& host = "localhost:8090") { return raw(port, "GET " + path + " HTTP/1.1\r\nHost: " + host + "\r\nConnection: close\r\n\r\n"); };
    const std::string page = get("/");
    CHECK(page.find("200 OK") != std::string::npos && page.find("<title>maavo</title>") != std::string::npos);
    CHECK(page.find("Access-Control-Allow-Origin") == std::string::npos);
    CHECK(get("/app.js").find("text/javascript") != std::string::npos);
    CHECK(get("/archivo.woff2").find("font/woff2") != std::string::npos);
    CHECK(page.find("style=") == std::string::npos);   // the security policy forbids it
    CHECK(get("/api/graphs?hours=24").find("\"samples\"") != std::string::npos);
    CHECK(get("/api/live").find("\"tps\"") != std::string::npos);
    CHECK(get("/", "pc.example.ts.net:8444").find("200 OK") != std::string::npos);
    CHECK(get("/api/state", "evil.example").find(" 403 ") != std::string::npos);
    CHECK(get("/../secret").find("404") != std::string::npos);
    CHECK(raw(port, "POST /api/state HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Length: 0\r\n\r\n").find("405") != std::string::npos);
    const HttpReply list = http_get("127.0.0.1", port, "/api/requests?limit=5", 2000);
    const mj::Value listed = parsed(list.body);
    CHECK_EQ(listed.items().size(), std::size_t(1));
    CHECK_EQ(at(at(listed.items()[0], "run"), "requests").as_integer(), 1LL);
    CHECK(get("/api/graphs?part=days&hours=24").find("\"samples\"") == std::string::npos);
    // the event stream delivers states and ends when the collector stops
    c.start();
    std::string got;
    std::thread reader([&] { got = get("/api/stream"); });
    platform::sleep_ms(400);
    c.stop();
    reader.join();
    CHECK(got.find("text/event-stream") != std::string::npos);
    CHECK(got.find("data: {") != std::string::npos);
    CHECK_EQ(c.viewers(), 0);
}
