#pragma once
// The one background thread of maavo-dashboard (task M13.1): asks maavo-server for its numbers, reads the sensors, writes the history and keeps the current state as JSON for the pages.
// With no page open it only records: the server is asked every 5 s and a sample is stored every 10 s. With a page open it asks once per second, twice while a request runs.
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "dashboard/control.h"
#include "dashboard/sensors.h"
#include "dashboard/store.h"

namespace maavo::dashboard {

// Tokens per second over the last 2 seconds, from (time, tokens so far) readings of one request.
class LiveRate {
public:
    void add(double t_ms, int tokens);
    std::optional<double> tps() const;   // empty until two readings with tokens exist

private:
    std::deque<std::pair<double, int>> p_;
};

class Collector {
public:
    // control: may be null (then the page has no buttons)
    Collector(Store& store, const SysFs& fs, std::string engine_host, int engine_port, Control* control = nullptr)
        : store_(store), sensors_(fs), host_(std::move(engine_host)), port_(engine_port), control_(control) {}
    ~Collector() { stop(); }
    void start();
    void stop();
    void tick();   // one round; called by the thread (and by tests, without start())
    std::string state();
    std::string live_history();   // the live speed of the last minutes: {"t":[...],"tps":[...]}, null where nothing was generated
    void wake();                  // ask again now

    // An open page. wait() blocks until there is a state newer than `seen` (true, copied to `out`), the timeout, or the end of the program.
    class Viewer {
    public:
        explicit Viewer(Collector& c);
        ~Viewer();
        Viewer(const Viewer&) = delete;
        Viewer& operator=(const Viewer&) = delete;
        bool wait(std::string& out, int timeout_ms);

    private:
        Collector& c_;
        std::uint64_t seen_ = 0;
    };
    int viewers();
    bool stopping();

private:
    void ask_engine();
    void sample(double now, double mono, bool watched);
    void refresh_history(double now, double mono);

    Store& store_;
    Sensors sensors_;
    std::string host_;
    int port_;
    Control* control_;

    // collector thread only
    std::string instance_;
    std::uint64_t seq_ = 0;
    mj::Value engine_ = mj::Value::object(), active_ = mj::Value::array();
    bool up_ = false;
    std::string profile_;   // of the running engine; "": off, or it does not say
    std::map<long long, LiveRate> rates_;
    std::optional<double> live_tps_;
    Readings readings_;
    // on the monotonic clock, in seconds: the wall clock may jump after boot
    static constexpr double kNever = -1e9;
    double read_t_ = kNever, sample_t_ = kNever, purge_t_ = kNever, summary_t_ = kNever, control_t_ = kNever;
    bool control_up_ = false;   // whether the engine answered when control_ was last asked
    std::vector<SampleRow> pending_;   // samples are written in batches of 6 (one minute)
    std::vector<RequestRow> last_;     // the newest request, if any
    std::vector<Group> day_;           // the last 24 hours
    std::string store_error_;

    std::mutex mu_;
    std::condition_variable cv_;
    std::string state_ = "{}";
    std::uint64_t version_ = 0;
    std::deque<std::pair<double, std::optional<double>>> live_;   // (time, live speed) of the last 10 minutes
    int viewers_ = 0;
    bool wake_ = false, stop_ = false;
    std::thread th_;
};

} // namespace maavo::dashboard
