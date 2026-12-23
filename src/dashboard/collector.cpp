#include "dashboard/collector.h"

#include <chrono>
#include <cstdio>

#include "dashboard/http_client.h"
#include "platform/platform.h"

namespace maavo::dashboard {

using mj::Value;

namespace {

double epoch_s() {
    return static_cast<double>(std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count()) * 1e-3;
}

double num(const Value& o, const char* key, double none = 0) { const Value* v = o.find(key); return v && v->is_number() ? v->as_number() : none; }
std::string text(const Value& o, const char* key) { const Value* v = o.find(key); return v && v->is_string() ? v->as_string() : std::string(); }
Value opt(const std::optional<double>& v) { return v ? Value::number(*v) : Value::null(); }

RequestRow row_of(const Value& f, long pid, const std::string& build, const std::string& model, const std::string& profile) {
    RequestRow r;
    r.t = num(f, "t");
    r.pid = pid;
    r.req = static_cast<long long>(num(f, "id"));
    r.build = build;
    r.model = model;
    r.profile = profile;
    r.api = text(f, "api");
    r.finish = text(f, "finish");
    r.session = text(f, "session");
    r.route = text(f, "route");
    const Value* s = f.find("stream");
    r.stream = s && s->is_bool() && s->as_bool();
    r.prompt = static_cast<int>(num(f, "prompt"));
    r.reused = static_cast<int>(num(f, "reused"));
    r.generated = static_cast<int>(num(f, "generated"));
    r.queue_ms = num(f, "queue_ms");
    r.setup_ms = num(f, "setup_ms");
    r.prefill_ms = num(f, "prefill_ms");
    r.decode_ms = num(f, "decode_ms");
    r.total_ms = num(f, "total_ms");
    if (const Value* t = f.find("timing"); t && t->is_object()) r.timing = t->dump(0);
    return r;
}

} // namespace

void LiveRate::add(double t_ms, int tokens) {
    if (tokens <= 0) return;   // still in the prefill
    if (!p_.empty() && t_ms <= p_.back().first) return;
    p_.emplace_back(t_ms, tokens);
    while (p_.size() > 2 && p_.front().first < t_ms - 2000) p_.pop_front();   // always two readings, however far apart
}

std::optional<double> LiveRate::tps() const {
    if (p_.size() < 2) return std::nullopt;
    return (p_.back().second - p_.front().second) * 1000.0 / (p_.back().first - p_.front().first);
}

void Collector::ask_engine() {
    up_ = false;
    profile_.clear();
    live_tps_.reset();
    active_ = Value::array();
    engine_ = Value::object();
    auto down = [&](const char* status, const std::string& why) {
        engine_.set("status", Value::string(status));
        engine_.set("detail", Value::string(why));
        rates_.clear();
    };
    for (int attempt = 0; attempt < 2; ++attempt) {
        const HttpReply h = http_get(host_, port_, "/metrics?since=" + std::to_string(seq_), 2000);
        if (!h.connected) return down("off", h.error);
        if (h.status == 404) return down("no_metrics", "this maavo-server is older than the dashboard: it has no /metrics");
        Value m;
        std::string err;
        if (h.status != 200 || !mj::parse(h.body, m, err) || !m.is_object())
            return down("error", h.status == 0 ? h.error : h.status != 200 ? "HTTP " + std::to_string(h.status) : "unreadable answer: " + err);
        if (num(m, "schema") != 1) return down("error", "unknown /metrics schema");
        if (text(m, "instance") != instance_) {   // another server process: its sequence starts again
            instance_ = text(m, "instance");
            rates_.clear();
            if (seq_ != 0) { seq_ = 0; continue; }
        }
        up_ = true;
        profile_ = text(m, "profile");
        const std::string build = text(m, "build"), model = text(m, "model");
        engine_.set("status", Value::string("on"));
        engine_.set("model", Value::string(model));
        engine_.set("build", Value::string(build));
        engine_.set("backend", Value::string(text(m, "backend")));
        engine_.set("context", Value::number(num(m, "context")));
        engine_.set("queued", Value::number(num(m, "queued")));
        engine_.set("started", Value::number(num(m, "started")));

        std::map<long long, LiveRate> rates;
        const double now_ms = num(m, "now_ms");
        if (const Value* a = m.find("active"); a && a->is_array())
            for (Value v : a->items()) {
                const long long id = static_cast<long long>(num(v, "id"));
                LiveRate lr = rates_.count(id) ? rates_[id] : LiveRate();
                lr.add(now_ms, static_cast<int>(num(v, "generated")));
                const auto tps = lr.tps();
                if (tps) live_tps_ = live_tps_.value_or(0) + *tps;
                v.set("live_tps", opt(tps));
                rates[id] = std::move(lr);
                active_.push_back(std::move(v));
            }
        rates_ = std::move(rates);

        if (const Value* f = m.find("finished"); f && f->is_array())
            for (const Value& v : f->items()) {
                RequestRow r = row_of(v, static_cast<long>(num(m, "pid")), build, model, profile_);
                std::string e;
                const bool added = store_.add(r, e);
                store_error_ = e;
                if (!e.empty()) { std::fprintf(stderr, "history: %s\n", e.c_str()); break; }   // seq_ stays: asked for again next time
                seq_ = static_cast<std::uint64_t>(num(v, "seq"));
                if (added) summary_t_ = kNever;
            }
        return;
    }
}

void Collector::sample(double now, double mono, bool watched) {
    const bool due = mono - sample_t_ >= 9.5;
    if (due || (watched && mono - read_t_ >= 1.9)) {
        read_t_ = mono;
        readings_ = sensors_.read();
        const platform::MemoryStatus ms = platform::memory_status();
        if (ms.ok) {
            readings_.ram_total_mib = static_cast<double>(ms.total_bytes) / (1 << 20);
            readings_.ram_available_mib = static_cast<double>(ms.available_bytes) / (1 << 20);
        }
    }
    if (!due) return;
    sample_t_ = mono;
    SampleRow s;
    s.t = static_cast<long long>(now);
    s.r = readings_;
    s.engine_up = up_;
    s.profile = profile_;
    s.live_tps = live_tps_;
    pending_.push_back(std::move(s));
    std::string e;
    if (pending_.size() >= 6) {
        if (store_.add_samples(pending_, e)) { pending_.clear(); store_error_.clear(); }
        else {   // kept for the next round, up to 10 minutes of them
            std::fprintf(stderr, "history: %s\n", e.c_str());
            store_error_ = e;
            if (pending_.size() >= 60) pending_.erase(pending_.begin());
        }
    }
    if (mono - purge_t_ >= 3600) {
        purge_t_ = mono;
        if (!store_.purge_samples(static_cast<long long>(now) - 7 * 86400, e)) std::fprintf(stderr, "history: %s\n", e.c_str());
    }
}

void Collector::refresh_history(double now, double mono) {
    if (mono - summary_t_ < 60) return;
    summary_t_ = mono;
    last_ = store_.recent(1, 0);
    day_ = store_.summary(now - 86400);
}

void Collector::tick() {
    bool watched;
    { std::lock_guard<std::mutex> lk(mu_); watched = viewers_ > 0; }
    const double now = epoch_s(), mono = static_cast<double>(platform::now_ns()) * 1e-9;
    ask_engine();
    sample(now, mono, watched);
    refresh_history(now, mono);
    // The service's state costs a few short processes: only for a page, and rarely while the engine answers or works. Once more when it has just come or gone.
    if (control_ && watched && (control_up_ != up_ || mono - control_t_ >= (!active_.items().empty() ? 600 : up_ ? 30 : 2))) { control_t_ = mono; control_up_ = up_; control_->refresh(); }

    Value s = Value::object();
    s.set("t", Value::number(now));
    s.set("engine", engine_);
    s.set("active", active_);
    s.set("live_tps", opt(live_tps_));
    s.set("last", last_.empty() ? Value::null() : to_json(last_[0]));
    Value d = Value::array();   // one entry per model and profile
    for (const Group& q : day_) {
        Value v = Value::object();
        v.set("model", Value::string(q.model));
        v.set("profile", Value::string(q.profile));
        v.set("requests", Value::integer(q.requests));
        v.set("counted", Value::integer(q.counted));
        v.set("decode_tps", opt(q.decode_tps));
        d.push_back(std::move(v));
    }
    s.set("day", d);
    Value g = Value::object();
    g.set("vram_total_mib", opt(readings_.vram_total_mib));
    g.set("vram_used_mib", opt(readings_.vram_used_mib));
    g.set("busy", opt(readings_.gpu_busy));
    g.set("power_w", opt(readings_.power_w));
    g.set("power_cap_w", opt(readings_.power_cap_w));
    g.set("temp_edge", opt(readings_.temp_edge));
    g.set("temp_junction", opt(readings_.temp_junction));
    g.set("temp_mem", opt(readings_.temp_mem));
    g.set("sclk_mhz", opt(readings_.sclk_mhz));
    g.set("mclk_mhz", opt(readings_.mclk_mhz));
    g.set("note", Value::string(readings_.note));
    s.set("gpu", g);
    Value m = Value::object();
    m.set("total_mib", opt(readings_.ram_total_mib));
    m.set("available_mib", opt(readings_.ram_available_mib));
    s.set("ram", m);
    s.set("control", control_ ? control_->json() : Value::null());
    s.set("min_tokens", Value::integer(kMinTokensForAverages));
    s.set("history_error", Value::string(store_error_));
    std::string out = s.dump(0);
    std::lock_guard<std::mutex> lk(mu_);
    state_ = std::move(out);
    ++version_;
    live_.emplace_back(now, live_tps_);
    while (live_.size() > 1 && live_.front().first < now - 600) live_.pop_front();
    cv_.notify_all();
}

void Collector::start() {
    th_ = std::thread([this] {
        for (;;) {
            tick();
            std::unique_lock<std::mutex> lk(mu_);
            const int ms = viewers_ == 0 ? 5000 : active_.items().empty() ? 1000 : 500;
            cv_.wait_for(lk, std::chrono::milliseconds(ms), [&] { return stop_ || wake_; });
            wake_ = false;
            if (stop_) return;
        }
    });
}

void Collector::stop() {
    { std::lock_guard<std::mutex> lk(mu_); stop_ = true; }
    cv_.notify_all();
    if (!th_.joinable()) return;
    th_.join();
    std::string e;
    if (!store_.add_samples(pending_, e)) std::fprintf(stderr, "history: %s\n", e.c_str());
    pending_.clear();
}

std::string Collector::state() { std::lock_guard<std::mutex> lk(mu_); return state_; }
void Collector::wake() {
    { std::lock_guard<std::mutex> lk(mu_); wake_ = true; }
    cv_.notify_all();
}
std::string Collector::live_history() {
    Value t = Value::array(), v = Value::array(), r = Value::object();
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto& p : live_) { t.push_back(Value::number(p.first)); v.push_back(opt(p.second)); }
    r.set("t", t);
    r.set("tps", v);
    return r.dump(0);
}
int Collector::viewers() { std::lock_guard<std::mutex> lk(mu_); return viewers_; }
bool Collector::stopping() { std::lock_guard<std::mutex> lk(mu_); return stop_; }

Collector::Viewer::Viewer(Collector& c) : c_(c) {
    { std::lock_guard<std::mutex> lk(c_.mu_); if (c_.viewers_++ == 0) c_.wake_ = true; }
    c_.cv_.notify_all();
}
Collector::Viewer::~Viewer() { std::lock_guard<std::mutex> lk(c_.mu_); --c_.viewers_; }

bool Collector::Viewer::wait(std::string& out, int timeout_ms) {
    std::unique_lock<std::mutex> lk(c_.mu_);
    c_.cv_.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&] { return c_.stop_ || c_.version_ != seen_; });
    if (c_.stop_ || c_.version_ == seen_) return false;
    seen_ = c_.version_;
    out = c_.state_;
    return true;
}

} // namespace maavo::dashboard
