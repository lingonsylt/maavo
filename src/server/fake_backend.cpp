#include "server/fake_backend.h"

#include <algorithm>
#include <chrono>
#include <thread>

#include "core/image_ids.h"
#include "platform/platform.h"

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

namespace {
// What a backend may rely on (GenOptions::images). Returns the first violation, "" if there is none.
std::string check_images(const std::vector<std::int32_t>& prompt, const std::vector<PromptImage>& images) {
    std::size_t pos = 0;
    for (const PromptImage& im : images) {
        const std::size_t first = static_cast<std::size_t>(im.first), n = static_cast<std::size_t>(im.nx) * static_cast<std::size_t>(im.ny);
        if (!im.image || im.nx < 1 || im.ny < 1 || im.image->grid_w != im.nx || im.image->grid_h != im.ny) return "image grid";
        if (im.hash != image_content_hash(im.image->size.w, im.image->size.h, im.image->pixels.data(), im.image->pixels.size())) return "image hash";
        if (im.first < 0 || first < pos || first + n > prompt.size()) return "image range";
        for (; pos < first; ++pos) if (prompt[pos] < 0) return "negative id outside an image";
        for (std::size_t i = 0; i < n; ++i, ++pos) if (prompt[pos] != image_token_id(im.hash, static_cast<int>(i))) return "image token id";
    }
    for (; pos < prompt.size(); ++pos) if (prompt[pos] < 0) return "negative id outside an image";
    return "";
}
} // namespace

bool FakeBackend::prepare() {
    if (idle_left_ <= 0) return false;
    ++idle_calls_;
    std::this_thread::sleep_for(std::chrono::milliseconds(idle_ms_));
    return --idle_left_ > 0;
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
        last_opt_.progress = nullptr;   // only valid during this call
        last_ids_ = prompt;
        last_image_refs_.clear();
        for (PromptImage& im : last_opt_.images) { last_image_refs_.push_back(im.image); im.image.reset(); }
    }
    if (supports_images_)
        if (const std::string why = check_images(prompt, opt.images); !why.empty()) {
            r.stop = StopReason::Error;
            r.error = "broken image contract: " + why;
            return r;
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
    const std::uint64_t t_prefill = platform::now_ns();
    if (opt.progress) opt.progress->reused = 0;
    if (prefill_ms_ > 0 && prefill_chunk_ > 0) {
        for (int p = 0; p < r.n_prompt; p += prefill_chunk_) {
            if (opt.progress) opt.progress->prefilled = p;
            if (cancel && cancel()) { r.stop = StopReason::Cancelled; return r; }
            std::this_thread::sleep_for(std::chrono::milliseconds(prefill_ms_));
        }
    }
    if (opt.progress) opt.progress->prefilled = r.n_prompt;
    const std::uint64_t t_decode = platform::now_ns();
    r.prefill_ms = (t_decode - t_prefill) * 1e-6;
    const std::string out = script_ ? script_(prompt_text) : std::string("ok");
    const int room = context_ - static_cast<int>(prompt.size());
    const int limit = std::min(opt.max_tokens, room);
    auto done = [&](StopReason why) { r.stop = why; r.decode_ms = (platform::now_ns() - t_decode) * 1e-6; return r; };
    for (std::size_t i = 0; i < out.size(); ++i) {
        if (cancel && cancel()) return done(StopReason::Cancelled);
        if (r.n_generated >= limit) {
            r.context_limited = room < opt.max_tokens;
            return done(StopReason::MaxTokens);
        }
        if (delay_ms_ > 0) std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms_));
        ++r.n_generated;
        if (!on_token(static_cast<unsigned char>(out[i]))) return done(StopReason::Callback);
    }
    if (cancel && cancel()) return done(StopReason::Cancelled);
    return done(StopReason::Eog);   // the script ended: the "model" emits <|im_end|>
}

} // namespace maavo::server
