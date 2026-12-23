#pragma once
// Starting and stopping maavo-server from the page (task M13.2). All decisions stay in scripts/maavo.sh (mode, memory reserve, the refusal of headless mode while a monitor
// is connected): this only runs it and keeps its last answer.
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "core/json.h"

namespace maavo::dashboard {

// Who uses the engine right now, from its /metrics. An agent that runs a tool between two replies has no request here, but its session still lives in the engine: that is what
// the last finished request is for.
struct EngineUse {
    bool answers = false;            // something listens on the port
    bool known = false;              // and says what it is doing
    int running = 0, queued = 0;
    std::optional<double> last_s;    // seconds since the last request finished; nothing: none since the engine started
    std::string last_session;
    long long context = 0;
    int busy() const { return !answers ? 0 : known ? running + queued : -1; }   // requests running or waiting; -1: it does not say
};
EngineUse engine_use(int port);

class Control {
public:
    explicit Control(std::string script) : script_(std::move(script)) {}
    ~Control() { if (th_.joinable()) th_.join(); }

    // "start" | "restart" | "stop", with mode "" | "auto" | "monitors" | "headless". Starting takes up to a minute and runs in the background; stop returns when it is done
    // and also ends a start that is under way. `model`: a name of the last refresh()'s list, or "" for the script's choice. false: not done, `message` says why.
    bool run(const std::string& action, const std::string& mode, const std::string& model, std::string& message);
    void refresh();     // asks `maavo.sh state` (a few short processes)
    mj::Value json();   // {"unit","mode","monitors","model","models":[{"name","label","id","file"}],"note","job":{"action","running","ok","message"}|null}
    void wait() { if (th_.joinable()) th_.join(); }   // for tests

private:
    bool call(const std::vector<std::string>& args, std::string& text);
    void finish(bool ok, std::string text);

    std::string script_;
    std::mutex start_mu_;   // one start at a time gets as far as creating the thread
    std::thread th_;
    std::mutex mu_;
    std::string unit_, mode_, monitors_, model_, note_;
    mj::Value models_ = mj::Value::array();
    std::string action_, message_;
    bool running_ = false, ok_ = false, stopping_ = false;
};

} // namespace maavo::dashboard
