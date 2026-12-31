#pragma once
// HTTP API of the maavo server (task M9.1): OpenAI /v1/models, /v1/chat/completions, /v1/completions and Anthropic
// /v1/messages (+ /v1/messages/count_tokens), plus /health. Translates requests to the Qwen4 chat template, drives a
// GenerateBackend, and formats the result (JSON or SSE). One generation runs at a time; other requests wait in FIFO order.
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <mutex>
#include <string>

#include "core/sampling.h"

#include "server/backend.h"
#include "server/http.h"
#include "server/image_input.h"
#include "server/metrics.h"

namespace maavo::server {

struct ServerOptions {
    std::string api_key;                    // non-empty: required as "Authorization: Bearer <key>" or "x-api-key: <key>"
    std::string model_id;                   // name of the loaded model: in replies, /health, /metrics; requests give it or "auto"; empty: the backend's model_name()
    std::string profile;                    // the launcher's settings this server runs with ("monitors", "headless"), for /metrics; empty: "custom"
    bool default_thinking = true;           // OpenAI-style requests that say nothing about thinking (the template's own default is on)
    // Sampling (temperature > 0, penalties) is passed to the backend. When the backend cannot sample (GenerateBackend::supports_sampling() is
    // false, e.g. the engine is not in window mode), such a request is refused with 400 unless this is set; when set, it runs greedy and the
    // response says so (X-Maavo-Notes header, "maavo" object in JSON bodies).
    bool allow_greedy_fallback = false;
    // M9.2: sampling parameters for requests that do not give them (each parameter the request omits takes the value here). Used only when set_default_sampling
    // is true (the server sets it from the GGUF's general.sampling.* keys); `default_sampling_source` is reported in X-Maavo-Notes when the defaults were applied.
    bool use_default_sampling = false;
    sampling::Params default_sampling;
    std::string default_sampling_source;
    int max_tokens_cap = 0;                 // 0: only the context limits generation
    bool log_requests = true;               // one line per request on stderr
    bool image_reuse = image_reuse_from_env();   // experiment: keep preprocessed images for the next request that sends the same bytes (ImageReuse)
};

class ApiServer {
public:
    ApiServer(GenerateBackend& backend, ServerOptions opt) : be_(backend), opt_(std::move(opt)) {
        if (opt_.image_reuse && opt_.log_requests)
            std::fprintf(stderr, "images: preprocessed images are kept for reuse, up to %zu MiB (MAAVO_IMAGE_REUSE=1)\n", kImageReuseBytes >> 20);
    }
    // The HttpHandler: ApiServer::handle bound to this object.
    void handle(const HttpRequest& req, ResponseWriter& w);
    // Shutdown: running generations see cancel() true.
    void shutdown() { shutting_down_ = true; }
    int queued() const { return waiting_.load(); }
    // Lets the backend do a piece of its work for idle times, unless a request runs or waits. True: there is more of it. Never waits for a request.
    bool idle();

private:
    void acquire_slot();
    void release_slot();

    GenerateBackend& be_;
    ServerOptions opt_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::uint64_t next_ticket_ = 0, serving_ = 0;   // FIFO admission: tickets are admitted in order while fewer than max_concurrent() generations run
    int running_ = 0;
    std::atomic<int> waiting_{0};
    std::atomic<bool> shutting_down_{false};
    std::atomic<std::uint64_t> request_counter_{0};
    Metrics metrics_;   // M13.1: GET /metrics
    ImageReuse image_reuse_;   // server-wide when enabled. Accessed under the decode lock in load_images()
};

} // namespace maavo::server
