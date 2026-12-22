#include "server/metrics.h"

#include <chrono>
#include <cmath>

#include "platform/platform.h"
#include "platform/platform_spill.h"

namespace maavo::server {

namespace {

using mj::Value;

double epoch_s() {
    return static_cast<double>(std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count()) * 1e-3;
}

Value known(int v) { return v < 0 ? Value::null() : Value::integer(v); }   // -1: the backend does not report it

} // namespace

Metrics::Metrics() : started_(epoch_s()), pid_(platform::spill_process_id()) {}

Metrics::Request::Request(Metrics& m, std::uint64_t id, const char* api, bool stream, int n_prompt) : m_(m), live_(std::make_shared<Live>()) {
    live_->id = id;
    live_->t0_ns = platform::now_ns();
    live_->api = api;
    live_->stream = stream;
    live_->prompt = n_prompt;
    std::lock_guard<std::mutex> lk(m_.mu_);
    m_.live_[id] = live_;
}

Metrics::Request::~Request() {
    std::lock_guard<std::mutex> lk(m_.mu_);
    m_.live_.erase(live_->id);
}

void Metrics::Request::finish(const GenResult& r, const std::string& how, double queue_ms, double total_ms) {
    Value v = Value::object();
    v.set("id", Value::integer(static_cast<long long>(live_->id)));
    v.set("t", Value::number(epoch_s()));
    v.set("api", Value::string(live_->api));
    v.set("stream", Value::boolean(live_->stream));
    v.set("finish", Value::string(how));
    v.set("prompt", Value::integer(live_->prompt));
    v.set("reused", Value::integer(r.n_prompt_reused));
    v.set("generated", Value::integer(r.n_generated));
    v.set("queue_ms", Value::number(queue_ms));
    v.set("setup_ms", Value::number(r.setup_ms));
    v.set("prefill_ms", Value::number(r.prefill_ms));
    v.set("decode_ms", Value::number(r.decode_ms));
    v.set("total_ms", Value::number(total_ms));
    for (const auto& kv : r.tags)
        if (kv.first == "session" || kv.first == "route") v.set(kv.first, Value::string(kv.second));
    if (!r.restore.empty()) v.set("restore", Value::string(r.restore));
    Value t = Value::object();
    for (const auto& kv : r.timing)
        if (std::isfinite(kv.second)) t.set(kv.first, Value::number(kv.second));
    v.set("timing", t);
    std::lock_guard<std::mutex> lk(m_.mu_);
    const std::uint64_t seq = ++m_.seq_;
    v.set("seq", Value::integer(static_cast<long long>(seq)));
    m_.done_.emplace_back(seq, std::move(v));
    if (m_.done_.size() > kKeep) m_.done_.pop_front();
    m_.live_.erase(live_->id);   // never listed as running and finished at once
}

bool Metrics::cancel(std::uint64_t id) {
    std::lock_guard<std::mutex> lk(mu_);
    const auto it = live_.find(id);
    if (it == live_.end()) return false;
    it->second->cancel = true;
    return true;
}

Value Metrics::json(std::uint64_t since) const {
    Value r = Value::object();
    r.set("schema", Value::integer(1));
    r.set("instance", Value::string(std::to_string(pid_) + "-" + std::to_string(static_cast<long long>(started_ * 1000))));
    r.set("pid", Value::integer(pid_));
    r.set("started", Value::number(started_));
    r.set("build", Value::string(build_id()));
    Value active = Value::array(), done = Value::array();
    std::lock_guard<std::mutex> lk(mu_);
    const std::uint64_t now = platform::now_ns();
    r.set("now_ms", Value::number(static_cast<double>(now) * 1e-6));
    for (const auto& kv : live_) {
        const Live& l = *kv.second;
        const int gen = l.progress.generated.load(std::memory_order_relaxed);
        Value a = Value::object();
        a.set("id", Value::integer(static_cast<long long>(l.id)));
        a.set("api", Value::string(l.api));
        a.set("stream", Value::boolean(l.stream));
        a.set("phase", Value::string(gen > 0 ? "decode" : "prefill"));
        a.set("elapsed_ms", Value::number(static_cast<double>(now - l.t0_ns) * 1e-6));
        a.set("prompt", Value::integer(l.prompt));
        a.set("reused", known(l.progress.reused.load(std::memory_order_relaxed)));
        a.set("prefilled", known(l.progress.prefilled.load(std::memory_order_relaxed)));
        a.set("generated", Value::integer(gen));
        active.push_back(std::move(a));
    }
    for (const auto& d : done_)
        if (d.first > since) done.push_back(d.second);
    r.set("active", active);
    r.set("finished", done);
    r.set("seq", Value::integer(static_cast<long long>(seq_)));
    return r;
}

} // namespace maavo::server
