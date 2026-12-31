#include "server/serve.h"

#include <atomic>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <thread>

#include "core/gguf/gguf.h"
#include "platform/platform.h"
#include "server/http.h"

namespace maavo::server {

namespace {
std::atomic<bool> g_stop{false};
extern "C" void on_signal(int) { g_stop = true; }
}

const char* const kServeUsage =
    "  --host ADDR (127.0.0.1)   --port N (8081)   --api-key KEY   --model-id NAME   --quiet\n"
    "  --profile NAME            name of the settings it was started with (scripts/maavo.sh: monitors, headless); only reported in /metrics and the log, changes nothing\n"
    "  --allow-greedy-fallback   only matters when the engine cannot sample: run requests that ask for temperature > 0 / penalties\n"
    "                            greedily and flag them in X-Maavo-Notes (default: refuse them with 400)\n"
    "  --thinking on|off         thinking default for OpenAI-style requests that do not say (default on)\n"
    "  --max-tokens-cap N        upper limit for max_tokens (0: only the context limits)\n"
    "  --no-default-sampling     requests without sampling parameters decode greedily (default: the GGUF's general.sampling.* values)\n";

OptionResult parse_serve_option(int argc, char** argv, int& i, ServeOptions& o) {
    const std::string s = argv[i];
    auto next = [&](std::string& v) { if (i + 1 >= argc) return OptionResult::Bad; v = argv[++i]; return OptionResult::Ok; };
    auto next_int = [&](int& v) { std::string t; if (next(t) != OptionResult::Ok) return OptionResult::Bad; v = std::atoi(t.c_str()); return OptionResult::Ok; };
    if (s == "--host") return next(o.host);
    if (s == "--port") return next_int(o.port);
    if (s == "--api-key") return next(o.api_key);
    if (s == "--model-id") return next(o.model_id);
    if (s == "--profile") return next(o.profile);
    if (s == "--max-tokens-cap") return next_int(o.max_tokens_cap);
    if (s == "--thinking") {
        std::string t;
        if (next(t) != OptionResult::Ok || (t != "on" && t != "off")) return OptionResult::Bad;
        o.default_thinking = t == "on";
        return OptionResult::Ok;
    }
    if (s == "--quiet") o.quiet = true;
    else if (s == "--allow-greedy-fallback") o.allow_greedy_fallback = true;
    else if (s == "--no-default-sampling") o.no_default_sampling = true;
    else return OptionResult::Unknown;
    return OptionResult::Ok;
}

bool default_sampling_from_gguf(const gguf::GgufFile& file, ServerOptions& so, std::string& error) {
    auto number = [&](const char* k, double& out) { const gguf::Kv* kv = file.kv(k); if (!kv) return false; auto v = kv->as_f64(); if (!v) return false; out = *v; return true; };
    double t = 0, tk = 0, tp = 0;
    if (!number("general.sampling.temp", t) || !number("general.sampling.top_k", tk) || !number("general.sampling.top_p", tp)) {
        error = "the GGUF has no general.sampling.temp/top_k/top_p: default sampling unavailable (use --no-default-sampling for greedy defaults)";
        return false;
    }
    so.use_default_sampling = true;
    so.default_sampling.temperature = static_cast<float>(t);
    so.default_sampling.top_k = static_cast<int>(tk);
    so.default_sampling.top_p = static_cast<float>(tp);
    so.default_sampling_source = "GGUF general.sampling.*: temp " + std::to_string(t) + ", top_k " + std::to_string(static_cast<int>(tk)) + ", top_p " + std::to_string(tp);
    std::fprintf(stderr, "default sampling (requests without parameters): %s\n", so.default_sampling_source.c_str());
    return true;
}

int serve(GenerateBackend& backend, const ServeOptions& o, ServerOptions so) {
    so.api_key = o.api_key;
    so.model_id = o.model_id;
    so.profile = o.profile;
    so.default_thinking = o.default_thinking;
    so.allow_greedy_fallback = o.allow_greedy_fallback;
    so.max_tokens_cap = o.max_tokens_cap;
    so.log_requests = !o.quiet;
    ApiServer api(backend, so);
    HttpServer http([&api](const HttpRequest& req, ResponseWriter& w) { api.handle(req, w); });
    std::string err;
    if (!http.listen(o.host, o.port, err)) { std::fprintf(stderr, "listen %s:%d: %s\n", o.host.c_str(), o.port, err.c_str()); return 1; }
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);
    std::fprintf(stderr, "maavo-server: listening on http://%s:%d  (%s)\n", o.host.c_str(), http.port(), backend.describe().c_str());
    std::fprintf(stderr, "maavo-server: profile %s\n", o.profile.empty() ? "custom" : o.profile.c_str());   // read by maavo-dashboard --import-log
    std::fprintf(stderr, "  OpenAI: /v1/models /v1/chat/completions /v1/completions   Anthropic: /v1/messages   health: /health\n");
    std::fprintf(stderr, "  sampling: %s; thinking default %s%s\n",
                 backend.supports_sampling() ? "temperature / top_p / top_k / min_p / penalties / seed (absent parameters: GGUF defaults unless --no-default-sampling, then greedy)"
                                             : (o.allow_greedy_fallback ? "greedy only (requests for temperature > 0 run greedy, flagged in X-Maavo-Notes)" : "greedy only (requests for temperature > 0 are refused)"),
                 o.default_thinking ? "on" : "off", o.api_key.empty() ? "; no API key" : "; API key required");
    std::thread watcher([&] {
        while (!g_stop)
            if (!api.idle()) platform::sleep_ms(100);
        api.shutdown();
        http.stop();
    });
    http.run(err);
    g_stop = true;
    watcher.join();
    if (!err.empty()) { std::fprintf(stderr, "server error: %s\n", err.c_str()); return 1; }
    std::fprintf(stderr, "maavo-server: stopped\n");
    return 0;
}

} // namespace maavo::server
