#include "models/gemma4/backend.h"

#include <algorithm>

#include "core/sampling.h"
#include "models/gemma4/chat_format.h"
#include "platform/platform.h"

namespace maavo::gemma4 {

using server::StopReason;

namespace {
double ms_since(std::uint64_t t0) { return static_cast<double>(platform::now_ns() - t0) * 1e-6; }
}

const server::ChatFormat& Backend::chat_format() const { return gemma4::chat_format(); }

std::string Backend::describe() const {
    return name_ + ", Gemma 4 engine (correct, not optimised), context " + std::to_string(e_.context()) + ", experts of " + std::to_string(e_.expert_layers_in_vram()) + "/" +
           std::to_string(e_.config().n_layer) + " layers in VRAM";
}

server::GenResult Backend::generate(const std::vector<std::int32_t>& prompt, const server::GenOptions& opt, const server::TokenCallback& on_token, const server::CancelFn& cancel) {
    server::GenResult r;
    r.n_prompt = static_cast<int>(prompt.size());
    try {
        run(prompt, opt, on_token, cancel, r);
    } catch (const std::exception& e) {
        e_.reset();
        history_.clear();
        r.stop = StopReason::Error;
        r.error = e.what();
    }
    return r;
}

void Backend::run(const std::vector<std::int32_t>& prompt, const server::GenOptions& opt, const server::TokenCallback& on_token, const server::CancelFn& cancel, server::GenResult& r) {
    if (prompt.empty()) throw std::runtime_error("the prompt is empty");
    if (!opt.images.empty()) throw std::runtime_error("this engine takes text only");
    const int n = r.n_prompt;
    std::uint64_t t0 = platform::now_ns();
    int reused = static_cast<int>(std::mismatch(prompt.begin(), prompt.end(), history_.begin(), history_.end()).first - prompt.begin());
    reused = std::min(reused, n - 1);   // the last token is evaluated for its logits
    if (!e_.rewind(reused)) { e_.reset(); reused = 0; }
    history_.resize(static_cast<std::size_t>(reused));
    r.n_prompt_reused = reused;
    if (opt.progress) opt.progress->reused = opt.progress->prefilled = reused;
    r.setup_ms = ms_since(t0);

    auto eval = [&](const std::int32_t* tokens, int count, Logits want) {
        const float* z = e_.eval(tokens, count, want);
        history_.insert(history_.end(), tokens, tokens + count);
        return z;
    };
    t0 = platform::now_ns();
    const float* z = nullptr;
    for (int at = reused; at < n;) {
        if (cancel && cancel()) { r.stop = StopReason::Cancelled; r.prefill_ms = ms_since(t0); return; }
        const int count = std::min(Engine::kBatch, n - at);
        z = eval(prompt.data() + at, count, at + count == n ? Logits::Last : Logits::None);
        at += count;
        if (opt.progress) opt.progress->prefilled = at;
    }
    r.prefill_ms = ms_since(t0);

    t0 = platform::now_ns();
    const int n_vocab = e_.config().n_vocab;
    std::vector<std::int32_t> seen = prompt;   // the penalties count prompt tokens too
    std::vector<sampling::Entry> entries;
    for (;;) {
        if (r.n_generated >= opt.max_tokens) { r.stop = StopReason::MaxTokens; break; }
        if (cancel && cancel()) { r.stop = StopReason::Cancelled; break; }
        std::int32_t id;
        if (!opt.sampling.needs_sampler()) {
            id = static_cast<std::int32_t>(std::max_element(z, z + n_vocab) - z);
        } else {
            entries.clear();
            if (opt.sampling.has_penalties()) sampling::build_entries(seen.data(), static_cast<int>(seen.size()), opt.sampling.penalty_last_n, n_vocab, entries);
            const sampling::Dist dist = sampling::process(z, n_vocab, opt.sampling, entries.data(), static_cast<int>(entries.size()));
            id = dist.sample(sampling::rng64(opt.seed, static_cast<std::uint64_t>(r.n_generated), 0));
        }
        if (tk_.is_eog(id)) { r.stop = StopReason::Eog; break; }
        seen.push_back(id);
        ++r.n_generated;
        if (!on_token(id)) { r.stop = StopReason::Callback; break; }
        if (r.n_generated >= opt.max_tokens) { r.stop = StopReason::MaxTokens; break; }
        if (e_.position() >= e_.context()) { r.stop = StopReason::MaxTokens; r.context_limited = true; break; }
        z = eval(&id, 1, Logits::Last);
    }
    r.decode_ms = ms_since(t0);
}

} // namespace maavo::gemma4
