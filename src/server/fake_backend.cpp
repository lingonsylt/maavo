#include "server/fake_backend.h"

#include <algorithm>
#include <chrono>
#include <thread>

namespace maavo::server {

std::vector<std::int32_t> FakeBackend::tokenize(const std::string& text, bool) const {
    std::vector<std::int32_t> ids;
    ids.reserve(text.size());
    for (unsigned char c : text) ids.push_back(c);
    return ids;
}

std::string FakeBackend::piece(std::int32_t id) const {
    if (id >= 0 && id < 256) return std::string(1, static_cast<char>(id));
    if (id == 256) return "<|im_end|>";
    if (id == 257) return "<|endoftext|>";
    return std::string();
}

GenResult FakeBackend::generate(const std::vector<std::int32_t>& prompt, const GenOptions& opt, const TokenCallback& on_token,
                                const CancelFn& cancel) {
    const int now = ++running_;
    int prev = max_concurrent_.load();
    while (now > prev && !max_concurrent_.compare_exchange_weak(prev, now)) {}
    GenResult r = generate_impl(prompt, opt, on_token, cancel);
    last_stop_ = static_cast<int>(r.stop);
    --running_;
    return r;
}

GenResult FakeBackend::generate_impl(const std::vector<std::int32_t>& prompt, const GenOptions& opt, const TokenCallback& on_token,
                                     const CancelFn& cancel) {
    GenResult r;
    ++calls_;
    r.n_prompt = static_cast<int>(prompt.size());
    std::string prompt_text;
    for (std::int32_t t : prompt) prompt_text += piece(t);
    {
        std::lock_guard<std::mutex> lk(mu_);
        last_prompt_ = prompt_text;
        last_opt_ = opt;
    }
    if (!fail_.empty()) {
        r.stop = StopReason::Error;
        r.error = fail_;
        fail_.clear();
        return r;
    }
    if (static_cast<int>(prompt.size()) >= context_) {
        r.stop = StopReason::Error;
        r.error = "prompt (" + std::to_string(prompt.size()) + " tokens) does not fit the context (" + std::to_string(context_) + ")";
        return r;
    }
    const std::string out = script_ ? script_(prompt_text) : std::string("ok");
    const int room = context_ - static_cast<int>(prompt.size());
    const int limit = std::min(opt.max_tokens, room);
    for (std::size_t i = 0; i < out.size(); ++i) {
        if (cancel && cancel()) { r.stop = StopReason::Cancelled; return r; }
        if (r.n_generated >= limit) {
            r.stop = StopReason::MaxTokens;
            r.context_limited = room < opt.max_tokens;
            return r;
        }
        if (delay_ms_ > 0) std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms_));
        ++r.n_generated;
        if (!on_token(static_cast<unsigned char>(out[i]))) { r.stop = StopReason::Callback; return r; }
    }
    if (cancel && cancel()) { r.stop = StopReason::Cancelled; return r; }
    r.stop = StopReason::Eog;   // the script ended: the "model" emits <|im_end|>
    return r;
}

} // namespace maavo::server
