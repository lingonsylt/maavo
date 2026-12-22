#pragma once
// Live and recent request numbers of the server for GET /metrics (task M13.1), read by maavo-dashboard. Counts and times only: no prompt, reply or tool text ever gets here.
// Cost while nobody asks: one relaxed atomic add per token and one short lock at the start and end of a request.
#include <atomic>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <string>

#include "core/json.h"
#include "server/backend.h"

namespace maavo::server {

const char* build_id();   // the git commit of this build (generated, cmake/build_id.cmake)

class Metrics {
    struct Live {
        std::uint64_t id = 0, t0_ns = 0;
        std::string api;
        bool stream = false;
        int prompt = 0;
        GenProgress progress;
        std::atomic<bool> cancel{false};
    };

public:
    static constexpr std::size_t kKeep = 256;   // finished requests kept for the next reader

    Metrics();

    // One generation, from the moment it gets the engine until this object goes away.
    class Request {
    public:
        Request(Metrics& m, std::uint64_t id, const char* api, bool stream, int n_prompt);
        ~Request();
        Request(const Request&) = delete;
        Request& operator=(const Request&) = delete;
        GenProgress& progress() { return live_->progress; }
        bool cancelled() const { return live_->cancel.load(std::memory_order_relaxed); }
        void finish(const GenResult& r, const std::string& how, double queue_ms, double total_ms);

    private:
        Metrics& m_;
        std::shared_ptr<Live> live_;
    };

    // The running requests and those that finished with a sequence number above `since`.
    mj::Value json(std::uint64_t since) const;
    // POST /cancel (task M13.2): ask running request `id` to stop. false: it is not running.
    bool cancel(std::uint64_t id);

private:
    mutable std::mutex mu_;
    std::map<std::uint64_t, std::shared_ptr<Live>> live_;
    std::deque<std::pair<std::uint64_t, mj::Value>> done_;
    std::uint64_t seq_ = 0;
    double started_ = 0;
    long pid_ = 0;
};

} // namespace maavo::server
