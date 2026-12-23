#include "dashboard/store.h"

#include <algorithm>
#include <map>

#include <sqlite3.h>

namespace maavo::dashboard {

namespace {

using mj::Value;

struct Stmt {
    sqlite3_stmt* s = nullptr;
    int i = 0;
    Stmt(sqlite3* db, const char* sql) { if (sqlite3_prepare_v2(db, sql, -1, &s, nullptr) != SQLITE_OK) s = nullptr; }
    ~Stmt() { sqlite3_finalize(s); }
    Stmt(const Stmt&) = delete;
    Stmt& operator=(const Stmt&) = delete;
    Stmt& d(double v) { sqlite3_bind_double(s, ++i, v); return *this; }
    Stmt& n(long long v) { sqlite3_bind_int64(s, ++i, v); return *this; }
    Stmt& t(const std::string& v) { sqlite3_bind_text(s, ++i, v.data(), static_cast<int>(v.size()), SQLITE_TRANSIENT); return *this; }
    Stmt& o(const std::optional<double>& v) { if (v) return d(*v); sqlite3_bind_null(s, ++i); return *this; }
    int step() { return s ? sqlite3_step(s) : SQLITE_ERROR; }
    std::string text(int c) const {
        const auto* p = sqlite3_column_text(s, c);
        return p ? std::string(reinterpret_cast<const char*>(p), static_cast<std::size_t>(sqlite3_column_bytes(s, c))) : std::string();
    }
};

const char* kSchema =
    "CREATE TABLE IF NOT EXISTS requests("
    " id INTEGER PRIMARY KEY, t REAL NOT NULL, pid INTEGER NOT NULL, req INTEGER NOT NULL, build TEXT NOT NULL, model TEXT NOT NULL, source TEXT NOT NULL,"
    " api TEXT NOT NULL, finish TEXT NOT NULL, session TEXT NOT NULL, route TEXT NOT NULL, stream INTEGER NOT NULL,"
    " prompt INTEGER NOT NULL, reused INTEGER NOT NULL, generated INTEGER NOT NULL,"
    " queue_ms REAL NOT NULL, setup_ms REAL NOT NULL, prefill_ms REAL NOT NULL, decode_ms REAL NOT NULL, total_ms REAL NOT NULL, timing TEXT NOT NULL,"
    " profile TEXT NOT NULL DEFAULT '');"
    "CREATE INDEX IF NOT EXISTS requests_t ON requests(t);"
    "CREATE INDEX IF NOT EXISTS requests_key ON requests(pid, req);"
    "CREATE TABLE IF NOT EXISTS samples("
    " t INTEGER PRIMARY KEY, engine_up INTEGER NOT NULL, live_tps REAL, vram_used_mib REAL, gpu_busy REAL, power_w REAL, temp_edge REAL, temp_junction REAL,"
    " temp_mem REAL, sclk_mhz REAL, mclk_mhz REAL, ram_available_mib REAL, profile TEXT NOT NULL DEFAULT '');";
// Schema 1 did not know the profile.
const char* kFrom1 = "ALTER TABLE requests ADD COLUMN profile TEXT NOT NULL DEFAULT ''; ALTER TABLE samples ADD COLUMN profile TEXT NOT NULL DEFAULT '';";
constexpr double kSameRequestS = 10;   // one process, one request number, about one time: the same request

} // namespace

std::optional<double> decode_tps(int generated, double decode_ms) {
    if (generated < 2 || decode_ms <= 0) return std::nullopt;
    return (generated - 1) * 1000.0 / decode_ms;
}

std::optional<double> prefill_tps(int prompt, int reused, double prefill_ms) {
    if (prompt <= reused || prefill_ms <= 0) return std::nullopt;
    return (prompt - reused) * 1000.0 / prefill_ms;
}

std::optional<double> prefill_tps(const RequestRow& r) {
    if (r.generated < 1) return std::nullopt;
    Value timing;
    std::string err;
    const Value* encode = mj::parse(r.timing, timing, err) && timing.is_object() ? timing.find("pf_encode_ms") : nullptr;
    return prefill_tps(r.prompt, r.reused, r.prefill_ms - (encode && encode->is_number() ? encode->as_number() : 0));
}

Value to_json(const RequestRow& r) {
    auto opt = [](const std::optional<double>& v) { return v ? Value::number(*v) : Value::null(); };
    Value v = Value::object();
    v.set("id", Value::integer(r.rowid));
    v.set("t", Value::number(r.t));
    v.set("req", Value::integer(r.req));
    v.set("build", Value::string(r.build));
    v.set("model", Value::string(r.model));
    v.set("profile", Value::string(r.profile));
    v.set("source", Value::string(r.source));
    v.set("api", Value::string(r.api));
    v.set("finish", Value::string(r.finish));
    v.set("session", Value::string(r.session));
    v.set("route", Value::string(r.route));
    v.set("stream", Value::boolean(r.stream));
    v.set("prompt", Value::integer(r.prompt));
    v.set("reused", Value::integer(r.reused));
    v.set("generated", Value::integer(r.generated));
    v.set("queue_ms", Value::number(r.queue_ms));
    v.set("setup_ms", Value::number(r.setup_ms));
    v.set("prefill_ms", Value::number(r.prefill_ms));
    v.set("decode_ms", Value::number(r.decode_ms));
    v.set("total_ms", Value::number(r.total_ms));
    v.set("decode_tps", opt(decode_tps(r.generated, r.decode_ms)));
    v.set("prefill_tps", opt(prefill_tps(r)));
    v.set("in_averages", Value::boolean(r.generated >= kMinTokensForAverages));
    Value timing;
    std::string err;
    v.set("timing", mj::parse(r.timing, timing, err) && timing.is_object() ? timing : Value::object());
    return v;
}

std::unique_ptr<Store> Store::open(const std::string& path, std::string& error) {
    sqlite3* db = nullptr;
    if (sqlite3_open_v2(path.c_str(), &db, SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_FULLMUTEX, nullptr) != SQLITE_OK) {
        error = path + ": " + (db ? sqlite3_errmsg(db) : "out of memory");
        sqlite3_close(db);
        return nullptr;
    }
    std::unique_ptr<Store> s(new Store(db));
    sqlite3_busy_timeout(db, 5000);   // --import-log may write at the same time
    if (!s->exec("PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL; PRAGMA cache_size=-512;", error)) return nullptr;
    if (!s->begin(error)) return nullptr;   // --import-log may open the file at the same time
    int version = 0;
    {
        Stmt q(db, "PRAGMA user_version");
        if (q.step() == SQLITE_ROW) version = sqlite3_column_int(q.s, 0);
    }
    if (version > 2) { error = path + " was written by a newer maavo-dashboard (schema " + std::to_string(version) + ")"; return nullptr; }
    if (!s->exec(kSchema, error) || (version == 1 && !s->exec(kFrom1, error)) || !s->exec("PRAGMA user_version=2", error) || !s->commit(error)) return nullptr;
    return s;
}

Store::~Store() { sqlite3_close(db_); }

bool Store::exec(const char* sql, std::string& error) {
    std::lock_guard<std::recursive_mutex> lk(mu_);
    char* msg = nullptr;
    if (sqlite3_exec(db_, sql, nullptr, nullptr, &msg) == SQLITE_OK) return true;
    error = msg ? msg : "sqlite error";
    sqlite3_free(msg);
    return false;
}

bool Store::begin(std::string& error) { return exec("BEGIN IMMEDIATE", error); }
bool Store::commit(std::string& error) { return exec("COMMIT", error); }

bool Store::add(const RequestRow& r, std::string& error) {
    std::lock_guard<std::recursive_mutex> lk(mu_);
    error.clear();
    // The same request can arrive twice: from the server and from its log, or again after a restart of the dashboard. Process ids are reused, hence the time.
    Stmt q(db_,
           "INSERT INTO requests(t,pid,req,build,model,source,api,finish,session,route,stream,prompt,reused,generated,queue_ms,setup_ms,prefill_ms,decode_ms,total_ms,timing,profile)"
           " SELECT ?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,?17,?18,?19,?20,?21"
           " WHERE NOT EXISTS(SELECT 1 FROM requests WHERE pid=?2 AND req=?3 AND abs(t-?1)<?22)");
    if (!q.s) { error = sqlite3_errmsg(db_); return false; }
    q.d(r.t).n(r.pid).n(r.req).t(r.build).t(r.model).t(r.source).t(r.api).t(r.finish).t(r.session).t(r.route).n(r.stream).n(r.prompt).n(r.reused).n(r.generated);
    q.d(r.queue_ms).d(r.setup_ms).d(r.prefill_ms).d(r.decode_ms).d(r.total_ms).t(r.timing).t(r.profile).d(kSameRequestS);
    if (q.step() != SQLITE_DONE) { error = sqlite3_errmsg(db_); return false; }
    return sqlite3_changes(db_) > 0;
}

bool Store::set_profile(const RequestRow& r, std::string& error) {
    std::lock_guard<std::recursive_mutex> lk(mu_);
    error.clear();
    if (r.profile.empty()) return false;
    Stmt q(db_, "UPDATE requests SET profile=?1 WHERE profile='' AND pid=?2 AND req=?3 AND abs(t-?4)<?5");
    if (q.s) q.t(r.profile).n(r.pid).n(r.req).d(r.t).d(kSameRequestS);
    if (q.step() != SQLITE_DONE) { error = sqlite3_errmsg(db_); return false; }
    return sqlite3_changes(db_) > 0;
}

std::vector<RequestRow> Store::recent(int limit, long long before_rowid) {
    std::lock_guard<std::recursive_mutex> lk(mu_);
    std::vector<RequestRow> out;
    // By time, not by rowid: an import adds old requests late.
    Stmt q(db_,
           "SELECT id,t,pid,req,build,model,source,api,finish,session,route,stream,prompt,reused,generated,queue_ms,setup_ms,prefill_ms,decode_ms,total_ms,timing,profile FROM requests"
           " WHERE ?1=0 OR (t,id)<(SELECT t,id FROM requests WHERE id=?1) ORDER BY t DESC,id DESC LIMIT ?2");
    if (!q.s) return out;
    q.n(before_rowid).n(limit);
    while (q.step() == SQLITE_ROW) {
        RequestRow r;
        int c = 0;
        r.rowid = sqlite3_column_int64(q.s, c++);
        r.t = sqlite3_column_double(q.s, c++);
        r.pid = static_cast<long>(sqlite3_column_int64(q.s, c++));
        r.req = sqlite3_column_int64(q.s, c++);
        for (std::string* s : {&r.build, &r.model, &r.source, &r.api, &r.finish, &r.session, &r.route}) *s = q.text(c++);
        r.stream = sqlite3_column_int(q.s, c++) != 0;
        for (int* n : {&r.prompt, &r.reused, &r.generated}) *n = sqlite3_column_int(q.s, c++);
        for (double* d : {&r.queue_ms, &r.setup_ms, &r.prefill_ms, &r.decode_ms, &r.total_ms}) *d = sqlite3_column_double(q.s, c++);
        r.timing = q.text(c++);
        r.profile = q.text(c++);
        out.push_back(std::move(r));
    }
    return out;
}

std::vector<Group> Store::summary(double since_t) {
    std::lock_guard<std::recursive_mutex> lk(mu_);
    std::vector<Group> out;
    Stmt q(db_,
           "SELECT model, profile, count(*), coalesce(sum(generated>=?2 AND decode_ms>0),0), sum(CASE WHEN generated>=?2 AND decode_ms>0 THEN generated-1 END),"
           " sum(CASE WHEN generated>=?2 AND decode_ms>0 THEN decode_ms END) FROM requests WHERE t>=?1 GROUP BY model, profile ORDER BY max(t) DESC");
    if (!q.s) return out;
    q.d(since_t).n(kMinTokensForAverages);
    while (q.step() == SQLITE_ROW) {
        Group g;
        g.model = q.text(0);
        g.profile = q.text(1);
        g.requests = sqlite3_column_int64(q.s, 2);
        g.counted = sqlite3_column_int64(q.s, 3);
        if (g.counted > 0) g.decode_tps = sqlite3_column_double(q.s, 4) * 1000.0 / sqlite3_column_double(q.s, 5);
        out.push_back(std::move(g));
    }
    return out;
}

std::vector<Run> Store::runs(double from_t) {
    std::lock_guard<std::recursive_mutex> lk(mu_);
    std::vector<Run> out;
    Stmt q(db_, "SELECT t,total_ms,model,build,generated,decode_ms,profile FROM requests ORDER BY t DESC,id DESC");
    if (!q.s) return out;
    std::string model, build, profile;
    std::vector<double> speeds;
    auto close = [&] {
        if (out.empty() || speeds.empty()) return;
        std::sort(speeds.begin(), speeds.end());
        const std::size_t m = speeds.size() / 2;
        out.back().median = speeds.size() % 2 ? speeds[m] : (speeds[m - 1] + speeds[m]) / 2;
        speeds.clear();
    };
    while (q.step() == SQLITE_ROW) {
        const double t = sqlite3_column_double(q.s, 0), start = t - sqlite3_column_double(q.s, 1) * 1e-3;
        const std::string m = q.text(2), b = q.text(3), p = q.text(6);
        if (out.empty() || out.back().start - t > kRunPauseS || m != model || b != build || p != profile) {
            if (t < from_t) break;
            close();
            out.push_back({start, t, 0, std::nullopt});
            model = m;
            build = b;
            profile = p;
        }
        Run& r = out.back();
        r.start = std::min(r.start, start);
        ++r.requests;
        const int generated = sqlite3_column_int(q.s, 4);
        if (const auto v = decode_tps(generated, sqlite3_column_double(q.s, 5)); v && generated >= kMinTokensForAverages) speeds.push_back(*v);
    }
    close();
    return out;
}

namespace {

// Runs the query and returns {name: [column values]}; empty numbers become null. The first column of a "text" name is kept as a string.
Value columns(Stmt& q, const std::vector<const char*>& names) {
    std::vector<Value> cols(names.size(), Value::array());
    while (q.step() == SQLITE_ROW)
        for (std::size_t c = 0; c < names.size(); ++c) {
            const int i = static_cast<int>(c);
            switch (sqlite3_column_type(q.s, i)) {
                case SQLITE_INTEGER: cols[c].push_back(Value::integer(sqlite3_column_int64(q.s, i))); break;
                case SQLITE_FLOAT: cols[c].push_back(Value::number(sqlite3_column_double(q.s, i))); break;
                case SQLITE_TEXT: cols[c].push_back(Value::string(q.text(i))); break;
                default: cols[c].push_back(Value::null());
            }
        }
    Value v = Value::object();
    for (std::size_t c = 0; c < names.size(); ++c) v.set(names[c], cols[c]);
    return v;
}

} // namespace

Value Store::graphs(double since_t, double now, const std::string& part) {
    std::lock_guard<std::recursive_mutex> lk(mu_);
    Value out = Value::object();
    auto wanted = [&](const char* name) { return part.empty() || part == name; };
    if (wanted("requests")) {
        Stmt q(db_,
               "SELECT * FROM (SELECT id, t, prompt, reused, generated, CASE WHEN decode_ms>0 THEN (generated-1)*1000.0/decode_ms END,"
               " CASE WHEN prefill_ms>coalesce(json_extract(timing,'$.pf_encode_ms'),0) AND prompt>reused THEN (prompt-reused)*1000.0/(prefill_ms-coalesce(json_extract(timing,'$.pf_encode_ms'),0)) END,"
               " json_extract(timing,'$.dec_accepted')*100.0/nullif(json_extract(timing,'$.dec_drafted'),0),"
               " json_extract(timing,'$.dec_expert_hits')*100.0/nullif(json_extract(timing,'$.dec_expert_selections'),0), build, model, profile"
               " FROM requests WHERE t>=?1 AND generated>=?2 ORDER BY t DESC, id DESC LIMIT ?3) ORDER BY 2, 1");
        q.d(since_t).n(kMinTokensForAverages).n(kGraphRequests);
        Value r = columns(q, {"id", "t", "prompt", "reused", "generated", "decode_tps", "prefill_tps", "accepted", "cache_hits", "build", "model", "profile"});
        Stmt n(db_, "SELECT count(*) FROM requests WHERE t>=?1 AND generated>=?2");
        if (n.s) n.d(since_t).n(kMinTokensForAverages);
        r.set("total", n.step() == SQLITE_ROW ? Value::integer(sqlite3_column_int64(n.s, 0)) : Value::null());
        Value starts = Value::array(), ends = Value::array(), rs = Value::object();
        const std::vector<Run> all = runs(since_t);
        for (auto it = all.rbegin(); it != all.rend(); ++it) { starts.push_back(Value::number(it->start)); ends.push_back(Value::number(it->end)); }
        rs.set("start", starts);
        rs.set("end", ends);
        r.set("runs", rs);
        out.set("requests", r);
    }
    if (wanted("samples")) {
        const double from = std::max(since_t, now - 7 * 86400);
        const long long step = std::max(10LL, static_cast<long long>((now - from) / 300));
        Stmt q(db_,
               "SELECT t/?2*?2+?2/2, avg(vram_used_mib), max(vram_used_mib), avg(temp_edge), avg(temp_junction), max(temp_junction), avg(temp_mem), max(temp_mem),"
               " avg(power_w), max(power_w), avg(gpu_busy), avg(ram_available_mib) FROM samples WHERE t>=?1 GROUP BY t/?2 ORDER BY 1");
        q.d(from).n(step);
        Value s = columns(q, {"t", "vram_used", "vram_used_max", "edge", "junction", "junction_max", "mem", "mem_max", "power", "power_max", "busy", "ram_free"});
        s.set("step", Value::integer(step));
        Stmt e(db_, "SELECT t, profile FROM samples WHERE t>=?1 AND engine_up ORDER BY t");
        if (e.s) e.d(from);
        Value starts = Value::array(), ends = Value::array(), profiles = Value::array(), periods = Value::object();
        std::string profile;
        long long start = 0, last = 0;   // 0: no period yet
        auto close = [&] {
            if (last == 0) return;
            starts.push_back(Value::integer(start));
            ends.push_back(Value::integer(last));
            profiles.push_back(Value::string(profile));
        };
        while (e.step() == SQLITE_ROW) {
            const long long t = sqlite3_column_int64(e.s, 0);
            const std::string p = e.text(1);
            if (last == 0 || p != profile || t - last > 60) { close(); start = t; profile = p; }
            last = t;
        }
        close();
        periods.set("start", starts);
        periods.set("end", ends);
        periods.set("profile", profiles);
        s.set("periods", periods);
        Stmt m(db_, "SELECT profile, avg(vram_used_mib), max(vram_used_mib) FROM samples WHERE t>=?1 AND engine_up AND vram_used_mib IS NOT NULL GROUP BY profile ORDER BY max(t) DESC");
        if (m.s) m.d(from);
        s.set("memory", columns(m, {"profile", "average", "highest"}));
        out.set("samples", s);
    }
    if (wanted("days")) {
        Stmt q(db_,
               "SELECT date(t,'unixepoch','localtime'), count(*), sum(CASE WHEN generated>0 THEN max(prompt-reused,0) ELSE 0 END), sum(CASE WHEN generated>0 THEN reused ELSE 0 END),"
               " sum(generated), sum(prefill_ms), sum(decode_ms) FROM requests WHERE t>=unixepoch(?1,'unixepoch','localtime','start of day','utc') GROUP BY 1 ORDER BY 1");
        q.d(since_t);
        out.set("days", columns(q, {"day", "requests", "processed", "reused", "generated", "prefill_ms", "decode_ms"}));
    }
    return out;
}

bool Store::add_samples(const std::vector<SampleRow>& rows, std::string& error) {
    std::lock_guard<std::recursive_mutex> lk(mu_);
    if (rows.empty()) return true;
    if (!begin(error)) return false;
    for (const SampleRow& s : rows) {
        Stmt q(db_, "INSERT OR REPLACE INTO samples VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)");
        if (q.s) q.n(s.t).n(s.engine_up).o(s.live_tps).o(s.r.vram_used_mib).o(s.r.gpu_busy).o(s.r.power_w).o(s.r.temp_edge).o(s.r.temp_junction).o(s.r.temp_mem).o(s.r.sclk_mhz).o(s.r.mclk_mhz).o(s.r.ram_available_mib).t(s.profile);
        if (q.step() != SQLITE_DONE) {
            error = sqlite3_errmsg(db_);
            std::string ignored;
            exec("ROLLBACK", ignored);
            return false;
        }
    }
    return commit(error);
}

bool Store::purge_samples(long long before_t, std::string& error) {
    std::lock_guard<std::recursive_mutex> lk(mu_);
    Stmt q(db_, "DELETE FROM samples WHERE t<?");
    if (q.s) q.n(before_t);
    if (q.step() == SQLITE_DONE) return true;
    error = sqlite3_errmsg(db_);
    return false;
}

} // namespace maavo::dashboard
