#pragma once
// The dashboard's history (task M13.1): one SQLite file with a row per request (kept for good) and GPU / memory samples (kept for 7 days). Numbers only.
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "core/json.h"
#include "dashboard/sensors.h"

struct sqlite3;

namespace maavo::dashboard {

struct RequestRow {
    long long rowid = 0;
    double t = 0;                    // when it finished (Unix seconds)
    long pid = 0;                    // of the server process, with `req` what identifies a request
    long long req = 0;
    std::string build, model;        // "" for rows from the log: not known
    std::string profile;             // the engine's settings: monitors | headless | custom (neither); "": not known
    std::string source = "live";     // live | import
    std::string api, finish, session, route;
    bool stream = false;
    int prompt = 0, reused = 0, generated = 0;
    double queue_ms = 0, setup_ms = 0, prefill_ms = 0, decode_ms = 0, total_ms = 0;
    std::string timing = "{}";       // JSON object: the backend's detailed numbers
};

// Replies shorter than this are listed but left out of averages: a few tokens say little about the speed.
constexpr int kMinTokensForAverages = 32;

// Generation speed without the prompt: the first token comes out of the prefill, so it is not counted (as in the server's log line).
std::optional<double> decode_tps(int generated, double decode_ms);
// Prompt tokens really processed (without the reused ones) per second.
std::optional<double> prefill_tps(int prompt, int reused, double prefill_ms);
// The same for a request, without the time the image encoder took (timing.pf_encode_ms, inside prefill_ms): nothing when it ended before its first token, because then part of the prompt was never processed.
std::optional<double> prefill_tps(const RequestRow& r);
mj::Value to_json(const RequestRow& r);

struct SampleRow {
    long long t = 0;
    Readings r;
    bool engine_up = false;
    std::string profile;             // of the running engine, as in RequestRow
    std::optional<double> live_tps;
};

// The requests of one model with one profile. Speeds of different ones are never averaged together: headless is much faster than monitors.
struct Group {
    std::string model, profile;
    long long requests = 0, counted = 0;   // counted: the replies with at least kMinTokensForAverages tokens
    std::optional<double> decode_tps;      // all tokens of the counted replies over all their decode time
};

// Requests that belong together on the page: of one model, one profile and one build, without a pause of more than kRunPauseS between them.
struct Run {
    double start = 0, end = 0;        // of its first and last request
    long long requests = 0;
    std::optional<double> median;     // decode speed of the replies that count for averages
};
constexpr double kRunPauseS = 600;

class Store {
public:
    static std::unique_ptr<Store> open(const std::string& path, std::string& error);
    ~Store();
    // false + empty error: this request is already there
    bool add(const RequestRow& r, std::string& error);
    std::vector<RequestRow> recent(int limit, long long before_rowid);   // newest first; before_rowid 0: from the end
    std::vector<Group> summary(double since_t);   // the group with the newest request first
    // Fills in the profile of a request that is already there without one (its log knows it). false + empty error: nothing to fill in
    bool set_profile(const RequestRow& r, std::string& error);
    // The runs that end at or after from_t, newest first. Each one is complete, also when it began before from_t.
    std::vector<Run> runs(double from_t);
    // What the graphs need, as columns (task M13.3), from since_t on (0: everything); `part`: only the one of that name, "" for all three:
    //   requests: the newest kGraphRequests replies that count for averages, oldest first; "build", "model" and "profile" are "" when not known; "total" counts all of them;
    //             "runs" has the start and end of the runs they are in, oldest first
    //   samples:  averages (and the highest temperatures, power and memory use) per "step" seconds, about 300 steps; samples only exist for 7 days.
    //             "periods": when the engine ran, and with which profile; "memory": graphics memory in use per profile while it ran
    //   days:     totals per local calendar day, the first day from its midnight on. Requests cancelled before their first token add no prompt tokens: nobody knows how many
    //             were processed.
    mj::Value graphs(double since_t, double now, const std::string& part = "");
    static constexpr int kGraphRequests = 3000;
    bool add_samples(const std::vector<SampleRow>& rows, std::string& error);
    bool purge_samples(long long before_t, std::string& error);
    // Many add() calls as one transaction.
    bool begin(std::string& error);
    bool commit(std::string& error);

private:
    explicit Store(sqlite3* db) : db_(db) {}
    bool exec(const char* sql, std::string& error);
    sqlite3* db_;
    std::recursive_mutex mu_;
};

} // namespace maavo::dashboard
