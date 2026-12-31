#pragma once
// Scripted backend for tests and `maavo-server --fake` (no model, no GPU).
// Tokens are bytes: id = byte value (0..255); 256 = <|im_end|> (EOG), 257 = <|endoftext|> (EOG). The prompt is tokenised
// byte-wise (special-token strings are not recognised: the fake has no vocabulary). The reply comes from a script.
#include <atomic>
#include <functional>
#include <mutex>
#include <string>

#include "server/backend.h"

namespace maavo::server {

class FakeBackend final : public GenerateBackend {
public:
    // Script: prompt text (decoded bytes of the prompt tokens) -> the text the "model" answers.
    using Script = std::function<std::string(const std::string& prompt_text)>;
    // `format` must outlive the backend.
    explicit FakeBackend(const ChatFormat& format, Script script = nullptr, int context = 4096) : format_(format), script_(std::move(script)), context_(context) {}

    void set_script(Script s) { script_ = std::move(s); }
    // Text of the last prompt the backend saw (what the ChatFormat rendered), for assertions.
    std::string last_prompt_text() const { std::lock_guard<std::mutex> lk(mu_); return last_prompt_; }
    int generate_calls() const { return calls_; }
    // Sleep per token (ms), so cancellation can be exercised.
    void set_token_delay_ms(int ms) { delay_ms_ = ms; }
    // M13.1: pretend to prefill in chunks of `chunk` tokens that take `ms` each, with progress and cancellation between them (0: instant).
    void set_prefill_delay(int chunk, int ms) { prefill_chunk_ = chunk; prefill_ms_ = ms; }
    StopReason last_stop() const { return static_cast<StopReason>(last_stop_.load()); }
    int max_concurrent() const { return max_concurrent_; }   // highest number of generate() calls seen running at once
    // The options of the last generate() call (the fake ignores the sampling parameters: its output is scripted), and a switch for supports_sampling().
    GenOptions last_options() const { std::lock_guard<std::mutex> lk(mu_); return last_opt_; }
    void set_supports_sampling(bool v) { supports_sampling_ = v; }
    bool supports_sampling() const override { return supports_sampling_; }
    // M11.3a: accept images. generate() then checks the contract of GenOptions::images (server/backend.h) and fails when it is broken. It does not look at the pictures.
    void set_supports_images(bool v) { supports_images_ = v; }
    bool supports_images() const override { return supports_images_; }
    std::vector<std::int32_t> last_prompt_ids() const { std::lock_guard<std::mutex> lk(mu_); return last_ids_; }
    // The images of the last call. Not kept alive here: `image` is null in last_options(), and these pointers expire with the request.
    std::vector<std::weak_ptr<const PreprocessedImage>> last_image_refs() const { std::lock_guard<std::mutex> lk(mu_); return last_image_refs_; }
    // Make the next generate() fail with this message.
    void fail_next(const std::string& msg) { fail_ = msg; }

    std::string model_name() const override { return "maavo-fake"; }
    int context_length() const override { return context_; }
    const ChatFormat& chat_format() const override { return format_; }
    std::vector<std::int32_t> tokenize(const std::string& text, bool parse_special) const override;
    std::string piece(std::int32_t id) const override;
    bool is_eog(std::int32_t id) const override { return id == 256 || id == 257; }
    GenResult generate(const std::vector<std::int32_t>& prompt, const GenOptions& opt, const TokenCallback& on_token,
                       const CancelFn& cancel) override;
    GenResult generate_impl(const std::vector<std::int32_t>& prompt, const GenOptions& opt, const TokenCallback& on_token, const CancelFn& cancel);
    std::string describe() const override { return "fake backend (scripted, no model)"; }
    // prepare() has this many calls of `ms` each to do from now on
    void set_idle_work(int calls, int ms) { idle_ms_ = ms; idle_calls_ = 0; idle_left_ = calls; }
    int idle_calls() const { return idle_calls_; }
    bool prepare() override;

private:
    const ChatFormat& format_;
    Script script_;
    int context_;
    int delay_ms_ = 0;
    int prefill_chunk_ = 0, prefill_ms_ = 0;
    std::atomic<int> calls_{0};
    std::atomic<int> idle_left_{0}, idle_calls_{0}, idle_ms_{0};
    std::atomic<int> last_stop_{static_cast<int>(StopReason::Eog)};
    mutable std::mutex mu_;
    std::atomic<int> running_{0};
    std::atomic<int> max_concurrent_{0};
    std::string last_prompt_;
    std::vector<std::int32_t> last_ids_;
    std::vector<std::weak_ptr<const PreprocessedImage>> last_image_refs_;
    std::atomic<bool> supports_images_{false};
    GenOptions last_opt_;
    std::atomic<bool> supports_sampling_{true};
    std::string fail_;
};

} // namespace maavo::server
