#pragma once
// Generation backend interface of the maavo server (task M9.1). The HTTP/API layer only talks to this interface:
//   - the backend of each engine, in src/models/<name>/ (needs the GPU build);
//   - FakeBackend (fake_backend.h): scripted output for tests and for `maavo-server --fake`, no GPU.
// One generation at a time: the server serialises calls (queueing), so a backend need not be thread safe. M10.4: a backend whose max_concurrent() is above 1 (the concurrent
// scheduler, models/qwen4/server/scheduler.h) takes that many generate() calls at once from different threads.
#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "core/sampling.h"
#include "server/chat_format.h"

namespace maavo::server {

enum class StopReason {
    Eog,         // the model produced an end-of-generation token (not delivered to the callback)
    MaxTokens,   // max_tokens reached (or the context is full: see GenResult::context_limited)
    Callback,    // the token callback returned false
    Cancelled,   // cancel() returned true
    Error,       // backend failure: GenResult::error is set
};

// M13.1: live progress of one generation, written by the thread that runs it and read by GET /metrics. -1: the backend does not report it.
struct GenProgress {
    std::atomic<int> reused{-1};      // prompt tokens taken from an earlier state
    std::atomic<int> prefilled{-1};   // prompt positions evaluated so far (reused ones included)
    std::atomic<int> generated{0};    // tokens delivered (counted by the API layer, so every backend has it)
};

// M11.3a: one image of the prompt. Its nx * ny tokens (row by row) stand at prompt[first ...] with the ids image_token_id(hash, i) of core/image_ids.h, all below -1.
// Only this list says where images are: the id 248056 (<|image_pad|>) in a prompt is text that a user typed, and a negative id outside the listed ranges is an error.
struct PromptImage {
    std::shared_ptr<const PreprocessedImage> image;
    int first = 0;
    int nx = 0, ny = 0;        // = image->grid_w, grid_h
    std::uint64_t hash = 0;    // image_content_hash of `image`
};

struct GenOptions {
    int max_tokens = 256;
    // Sampling (M5.3): temperature <= 0 is greedy decoding (the default). A backend that cannot honour the parameters must say so through
    // supports_sampling() and fail the request, never ignore them. `seed` makes a run reproducible (same prompt, parameters, seed and decode mode give
    // the same tokens); the API layer always fills it in (random when the client sent none) and reports it.
    sampling::Params sampling;
    std::uint64_t seed = 0;
    // M10.2: the X-Maavo-Session header ("" = route by longest prefix match). Backends without sessions ignore it.
    std::string session;
    GenProgress* progress = nullptr;   // M13.1: optional; valid for the duration of generate() only
    std::vector<PromptImage> images;   // M11.3a: by ascending `first`; always empty for a backend without supports_images()
};

struct GenResult {
    StopReason stop = StopReason::Eog;
    int n_prompt = 0;          // prompt tokens (the whole prompt, reused prefix included)
    int n_prompt_reused = 0;   // of which taken from the previous request's state (prefix reuse), 0 if none
    int n_generated = 0;       // tokens delivered to the callback
    bool context_limited = false;   // MaxTokens because the engine context (not the request limit) ran out
    std::string error;
    double setup_ms = 0;    // generate() entry to the start of the prefill (engine reset, prefix planning)
    double prefill_ms = 0, decode_ms = 0;
    double end_ms = 0;      // M9.3: after the decode until generate() returns (the end-of-turn prefix checkpoint)
    // M9.3: backend-specific accounting (name, value), in order: e.g. the prefix restore, the prefill breakdown, the decode host time, page faults per phase. Printed in the server log
    // line "[req N] timing ..." and returned in the `maavo.timing` object of JSON bodies. `restore` names how the prefix was reused ("" if not applicable).
    std::vector<std::pair<std::string, double>> timing;
    std::string restore;
    std::string timing_note;   // e.g. "page faults unavailable: <reason>"
    // M10.2: text fields of the same log line (session id, routing decision, evictions), in order
    std::vector<std::pair<std::string, std::string>> tags;
};

// Called for every generated token (EOG excluded) in order. Returning false stops the generation (StopReason::Callback).
using TokenCallback = std::function<bool(std::int32_t)>;
using CancelFn = std::function<bool()>;

class GenerateBackend {
public:
    virtual ~GenerateBackend() = default;

    virtual std::string model_name() const = 0;
    // Positions the engine can hold (prompt + generated); 0 if unknown.
    virtual int context_length() const = 0;

    // The prompt and reply syntax of the model. Lives as long as the backend.
    virtual const ChatFormat& chat_format() const = 0;
    // parse_special = true for rendered templates (the template text contains control-token strings), false for user text.
    virtual std::vector<std::int32_t> tokenize(const std::string& text, bool parse_special) const = 0;
    // Raw bytes of one token (control tokens as their text). Pieces of one UTF-8 code point may be split across tokens.
    virtual std::string piece(std::int32_t id) const = 0;
    virtual bool is_eog(std::int32_t id) const = 0;

    // Prefill `prompt` (reusing the state of the previous request where the backend can) and generate up to
    // opt.max_tokens tokens, greedy or sampled (opt.sampling). Never throws: failures come back as StopReason::Error.
    virtual GenResult generate(const std::vector<std::int32_t>& prompt, const GenOptions& opt, const TokenCallback& on_token,
                               const CancelFn& cancel) = 0;

    // true when generate() honours GenOptions::sampling (temperature > 0, penalties). The API refuses such requests with 400 otherwise
    // (or runs them greedily, flagged, with --allow-greedy-fallback).
    virtual bool supports_sampling() const { return true; }

    // M11.3a: true when generate() honours GenOptions::images. The API refuses requests with images with 400 otherwise.
    virtual bool supports_images() const { return false; }

    // Work for the time between two requests: memory that the next one would have to wait for, or that other programs need. The server calls it about ten times a second while no request runs or waits,
    // and again at once when it returns true. A request that arrives meanwhile waits for the call to end, so a call should take well below 100 ms.
    virtual bool idle() { return false; }

    // Backend facts for /health and the startup log (free text, no secrets).
    virtual std::string describe() const { return model_name(); }

    // M10.4: generate() calls the backend serves at the same time (the API layer admits up to this many, FIFO); 1: one at a time (every backend before M10.4).
    virtual int max_concurrent() const { return 1; }
    // M10.4: counters for /health (name, value), e.g. the concurrent scheduler's passes and sessions. Called from any thread.
    virtual void status(std::vector<std::pair<std::string, double>>& out) const { (void)out; }
};

} // namespace maavo::server
